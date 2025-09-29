import math
from functools import partial
from typing import Callable
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat
from timm.models.layers import DropPath
from lib.pvtv2 import pvt_v2_b2

class Residual(nn.Module):
    def __init__(self, input_dim, output_dim, stride=1, padding=1):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.BatchNorm2d(input_dim),
            nn.ReLU(),
            nn.Conv2d(input_dim, output_dim, kernel_size=3, stride=stride, padding=padding),
            nn.BatchNorm2d(output_dim),
            nn.ReLU(),
            nn.Conv2d(output_dim, output_dim, kernel_size=3, padding=1),
        )
        self.conv_skip = nn.Sequential(
            nn.Conv2d(input_dim, output_dim, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(output_dim),
        )
    def forward(self, x):
        return self.conv_block(x) + self.conv_skip(x)

class Conv(nn.Module):
    def __init__(self, inp_dim, out_dim, kernel_size=3, stride=1, bn=True, padding=1, relu=True, bias=True):
        super().__init__()
        self.inp_dim = inp_dim
        self.conv = nn.Conv2d(inp_dim, out_dim, kernel_size, stride, padding, bias=bias)
        self.relu = nn.ReLU(inplace=True) if relu else None
        self.bn = nn.BatchNorm2d(out_dim) if bn else None
    def forward(self, x):
        assert x.size()[1] == self.inp_dim, f"{x.size()[1]} {self.inp_dim}"
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x

class CBAM(nn.Module):
    def __init__(self, channel, reduction=16, spatial_kernel=7):
        super().__init__()
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, bias=False),
        )
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel, padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        max_out = self.mlp(self.max_pool(x))
        avg_out = self.mlp(self.avg_pool(x))
        channel_out = self.sigmoid(max_out + avg_out)
        x = channel_out * x
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        x = spatial_out * x
        return x

class Boundary_guided_module(nn.Module):
    def __init__(self, in_channel1, in_channel2, out_channel):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.conv1 = nn.Conv2d(in_channel1, out_channel, 1)
        self.conv2 = nn.Conv2d(in_channel2, out_channel, 1)
    def forward(self, edge, semantic):
        x = self.conv1(edge)
        x, _ = torch.max(x, dim=1, keepdim=True)
        x = self.sigmoid(x)
        x = x * self.conv2(semantic)
        x = x + self.conv2(semantic)
        return x

class Long_distance(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.query_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)
    def forward(self, x):
        b, c, h, w = x.size()
        q = self.query_conv(x).view(b, -1, w * h).permute(0, 2, 1)
        k = self.key_conv(x).view(b, -1, w * h)
        attn = self.softmax(torch.bmm(q, k))
        v = self.value_conv(x).view(b, -1, w * h)
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(b, c, h, w)
        return x + self.gamma * out

class near_and_long(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.long = Long_distance(in_channel)
        self.near = Residual(in_channel, out_channel)
        self.conv1 = nn.Conv2d(in_channel + out_channel, out_channel, 1)
    def forward(self, x):
        a = self.long(x)
        b = self.near(x)
        y = torch.cat([a, b], 1)
        return self.conv1(y)

class multi_scale_fuseion(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.c1 = Conv(in_channel, out_channel, kernel_size=1, padding=0)
        self.c2 = Conv(in_channel, out_channel, kernel_size=3, padding=1)
        self.c3 = Conv(in_channel, out_channel, kernel_size=7, padding=3)
        self.c4 = Conv(in_channel, out_channel, kernel_size=11, padding=5)
        self.s1 = Conv(out_channel * 4, out_channel, kernel_size=1, padding=0)
        self.attention = CBAM(out_channel)
    def forward(self, x):
        x1 = self.c1(x)
        x2 = self.c2(x)
        x3 = self.c3(x)
        x4 = self.c4(x)
        x5 = torch.cat([x1, x2, x3, x4], 1)
        x5 = self.s1(x5)
        return self.attention(x5)

class LaplaceConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=bias)
        k = torch.tensor([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=torch.float32)
        k = k.unsqueeze(0).unsqueeze(0).repeat((out_channels, in_channels, 1, 1))
        self.conv.weight = nn.Parameter(k)
        self.conv.bias.data.fill_(0)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        x1 = self.conv(x)
        return self.relu(self.bn(x1))

class SS2D(nn.Module):
    def __init__(self, d_model, dropout=0.0, d_state=16, **_: dict):
        super().__init__()
        self.dw = nn.Conv2d(d_model, d_model, 3, padding=1, groups=d_model)
        self.pw = nn.Conv2d(d_model, d_model, 1)
        self.out = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    def forward(self, x):
        b, h, w, c = x.shape
        y = x.permute(0, 3, 1, 2)
        y = self.pw(self.dw(y))
        y = y.permute(0, 2, 3, 1)
        y = self.norm(y)
        y = self.out(y)
        y = self.drop(y)
        return y

def channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    bs, h, w, c = x.size()
    g = c // groups
    x = x.view(bs, h, w, groups, g)
    x = torch.transpose(x, 3, 4).contiguous()
    return x.view(bs, h, w, -1)

class ImplicitPath(nn.Module):
    def __init__(self, dim, drop_path=0.0, layer_scale_init_value=1e-6, mode="sum"):
        super().__init__()
        self.mode = mode
        self.norm = nn.LayerNorm(dim)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.f = nn.Linear(dim, 6 * dim)
        self.act = nn.GELU()
        self.g = nn.Linear(3 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True) if layer_scale_init_value > 0 else 1.0
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        r = x
        x = self.norm(x)
        x = self.dwconv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        x = self.f(x)
        b, h, w, c = x.size()
        x1, x2 = x.reshape(b, h, w, 2, int(c // 2)).unbind(3)
        x = self.act(x1) + x2 if self.mode == "sum" else self.act(x1) * x2
        x = self.g(x)
        x = r + self.drop_path(self.gamma * x)
        return x.permute(0, 3, 1, 2)

class IGC(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 0,
        out_channels: int = 0,
        drop_path: float = 0.0,
        norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        attn_drop_rate: float = 0.0,
        d_state: int = 16,
        star_mode: str = "sum",
        **kwargs,
    ):
        super().__init__()
        self.norm_gp = norm_layer(hidden_dim // 2)
        self.paths = nn.ModuleDict({
            "ip": ImplicitPath(dim=hidden_dim // 2, drop_path=drop_path, mode=star_mode),
            "gp": SS2D(d_model=hidden_dim // 2, dropout=attn_drop_rate, d_state=d_state, **kwargs),
        })
        self.mix = nn.Conv2d(in_channels=hidden_dim, out_channels=out_channels, kernel_size=1, stride=1)
        self.drop = DropPath(drop_path) if drop_path > 0 else nn.Identity()
    def forward(self, x):
        z = x.permute(0, 2, 3, 1).contiguous()
        a, b = z.chunk(2, dim=-1)
        b = self.drop(self.paths["gp"](self.norm_gp(b)))
        a = a.permute(0, 3, 1, 2).contiguous()
        a = self.paths["ip"](a)
        a = a.permute(0, 2, 3, 1).contiguous()
        y = torch.cat((a, b), dim=-1)
        y = channel_shuffle(y, groups=2)
        y = y + z
        y = y.permute(0, 3, 1, 2).contiguous()
        return self.mix(y)

class Field(nn.Module):
    def __init__(self, channel=32, num_classes=2, drop_rate=0.4):
        super().__init__()
        self.drop = nn.Dropout2d(drop_rate)
        self.backbone = pvt_v2_b2()
        path = r"/home/lyaya/HBGNet-main/pvt_v2_b2.pth"
        save_model = torch.load(path)
        model_dict = self.backbone.state_dict()
        state_dict = {k: v for k, v in save_model.items() if k in model_dict.keys()}
        model_dict.update(state_dict)
        self.backbone.load_state_dict(model_dict)
        self.edge_lap = LaplaceConv2d(in_channels=3, out_channels=1)
        self.conv1 = Residual(1, 32)
        self.conv2 = nn.Conv2d(64, 16, 1)
        self.attention2 = CBAM(64)
        self.IGC1 = IGC(512, 256)
        self.IGC2 = IGC(320, 128)
        self.IGC3 = IGC(128, 64)
        self.IGC4 = IGC(64, 32)
        self.fuse1 = near_and_long(256, 256)
        self.fuse2 = near_and_long(128, 128)
        self.fuse3 = near_and_long(64, 64)
        self.fuse4 = near_and_long(32, 32)
        self.up1 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.up2 = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True)
        self.up3 = nn.Upsample(scale_factor=16, mode='bilinear', align_corners=True)
        self.up4 = nn.Upsample(scale_factor=32, mode='bilinear', align_corners=True)
        self.boundary2 = Boundary_guided_module(64, 64, 16)
        self.boundary3 = Boundary_guided_module(64, 128, 16)
        self.boundary4 = Boundary_guided_module(64, 256, 16)
        self.multi_fusion = multi_scale_fuseion(64, 64)
        self.edge_feature = nn.Conv2d(64, num_classes, 1)
        self.out_feature = nn.Conv2d(64, 1, 1)
        self.dis_feature = nn.Conv2d(64, 1, 1)
    def forward(self, x):
        e = self.edge_lap(x)
        e = self.conv1(e)
        p = self.backbone(x)
        x1 = self.drop(p[0])
        x2 = self.drop(p[1])
        x3 = self.drop(p[2])
        x4 = self.drop(p[3])
        x1 = self.IGC4(x1)
        x2 = self.IGC3(x2)
        x3 = self.IGC2(x3)
        x4 = self.IGC1(x4)
        x1 = self.fuse4(x1)
        x2 = self.fuse3(x2)
        x3 = self.fuse2(x3)
        x4 = self.fuse1(x4)
        x1 = self.up1(x1)
        e = torch.cat([e, x1], 1)
        e = self.attention2(e)
        e1 = self.conv2(e)
        x2 = self.up2(x2)
        b2 = self.boundary2(e, x2)
        x3 = self.up3(x3)
        b3 = self.boundary3(e, x3)
        x4 = self.up4(x4)
        b4 = self.boundary4(e, x4)
        m = torch.cat([e1, b2, b3, b4], 1)
        o = self.multi_fusion(m)
        edge_out = self.edge_feature(e)
        edge_out = F.log_softmax(edge_out, dim=1)
        mask_out = self.out_feature(o)
        dis_out = self.dis_feature(o)
        return [mask_out, edge_out, dis_out]

if __name__ == "__main__":
    x = torch.randn((2, 3, 512, 512))
    net = Field()
    y = net(x)
    for t in y:
        print(t.shape)
