
# IGCNet: Dual-Branch Implicit Feature and Global Context Network for Agricultural Parcel Delineation

## 🌱 Introduction
Accurate delineation of farmland parcels is critical for agricultural monitoring, yield estimation, and sustainable management. Existing methods often struggle with incomplete boundaries, irregular shapes, and inconsistent structures. To address these challenges, we propose IGCNet, a dual-branch network that integrates Implicit Feature (IF) Branch and Global Context (GC) Branch for balanced local refinement and global consistency.

1. **IF-Branch:**  
   Enhances nonlinear local representations via implicit Hadamard interactions, improving boundary delineation in blurred or irregular parcels. 

2. **GC-Branch:**  
   Incorporates a state-space mechanism with SS2D to model long-range directional dependencies and maintain structural coherence. 




---

## ⚙️ Installation
Clone this repository:
```bash
git clone https://github.com/Prodigal-lqg/IGCNET.git
cd IGCNNET
```
## Data Preprocessing
1.We crop the original images and their corresponding annotations into 256×256 patches to standardize the input size for training.

2.Patches with less than 30% parcel coverage are discarded to reduce class imbalance, and the remaining data are split into 5,499 training samples, 1,376 validation samples, and 1,208 testing samples to ensure a balanced dataset for model development and evaluation.

3.We apply multiple data augmentation techniques, including flipping, mirroring, Gaussian noise, contrast adjustment, scaling, and mix-up, to enhance sample diversity and improve model generalization..
## 📊 Ablation Study
We conducted detailed ablation studies on both Netherlands dataset (regular parcels) and FHAPD-JS dataset (irregular parcels in Jiangsu, China).

1. Removing the IF-Branch caused significant performance drops in boundary precision, especially in irregular parcels.

2. Removing the GC-Branch led to worse global consistency and shape completeness.
   Incorporates a state-space mechanism with SS2D to model long-range directional dependencies and maintain structural coherence. 
3. The parallel fusion of IF + GC branches achieved the best balance:

   Netherlands: +2.5% F1, +3.1% IoU over single-branch models.

   FHAPD-JS: +1.9% F1, +2.7% IoU improvement.
   <p align="center">
<img width="601" height="631" alt="image" src="https://github.com/user-attachments/assets/e78a2098-f4d9-4606-aa67-701f3951bf15" />
</p>
   



## 🚀 Usage
Run the following example to test the model:

```python
import torch
from IGCNet import Field

model = Field()
x = torch.randn(1, 3, 256, 256)

outputs = model(x)
mask, edge, distance = outputs
```

## 📜 Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{li2025igcnet,
  title={IGCNet: Dual-Branch Implicit Feature and Global Context Network for Agricultural Parcel Delineation},
  author={Li, Ye and Jia, Liruizhi and Liu, Chao and Kong, Bo and Liu, Yuan and Liu, Shengquan},
  booktitle={ICASSP},
  year={2025}
}

```
##  Acknowledgement

We are very grateful for these excellent works BsiNet, and HBGNet, which have provided the basis for our framework.

```bibtex
@article{zhao2025hbgnet,
  author       = {Zhao, Hang and Wu, Bingfang and Zhang, Miao and Long, Jiang and Tian, Fuyou and Xie, Yan and Zeng, Hongwei and Zheng, Zhaoju and Ma, Zonghan and Wang, Mingxing and others},
  title        = {A large-scale VHR parcel dataset and a novel hierarchical semantic boundary-guided network for agricultural parcel delineation},
  journal      = {ISPRS Journal of Photogrammetry and Remote Sensing},
  volume       = {221},
  pages        = {1--19},
  year         = {2025},
  doi          = {10.1016/j.isprsjprs.2025.01.034}
}
@article{LONG2022102871,
  title   = {Delineation of agricultural fields using multi-task BsiNet from high-resolution satellite images},
  journal = {International Journal of Applied Earth Observation and Geoinformation},
  volume  = {112},
  pages   = {102871},
  year    = {2022},
  issn    = {1569-8432},
  doi     = {https://doi.org/10.1016/j.jag.2022.102871},
  author  = {Jiang Long and Mengmeng Li and Xiaoqin Wang and Alfred Stein},
}


```
