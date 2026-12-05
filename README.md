<div align="center">

# PhysMap: Online Gaussian Splatting Mapping of Physical Parameters for Interactive Scenes

Sibaek Lee,
Seongbo Ha,
Minchul Kang,
Kyeongsu Kang,
Hyeonwoo Yu

Department of Intelligent Robotics, Sungkyunkwan University

[![arXiv](https://img.shields.io/badge/arXiv-2612.01495-b31b1b.svg)](https://arxiv.org/abs/2612.01495)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://lab-of-ai-and-robotics.github.io/PhysMap/)

<img src="docs/static/images/teaser.png" width="100%" alt="Teaser">

</div>

## Overview

We present PhysMap, an online Gaussian splatting SLAM system that estimates the density, Young's modulus, and Poisson's ratio of every object while the map is being built. The estimates come from the DINOv3 features that also answer open-vocabulary text queries. Each appearance estimate carries a standard deviation and is fused with a prior for the recognized object category, which keeps it reliable under blur and partial views. A value measured by interaction is treated as an observation of the map like a camera frame and propagated to similar objects by a Gaussian process that also selects the next object to measure. On Replica and ScanNet, PhysMap reduces the density error of appearance-based methods by more than half and the stiffness error by at least 20% in under 2 s per scene, while keeping the tracking accuracy of the underlying SLAM at up to 15 FPS. The estimated parameters drive the simulation of a mapped real room.

## Code

| Folder | Content |
|---|---|
| [`model/`](model) | The model that estimates the material, density, Young's modulus and Poisson's ratio from an image. |
| [`slam/`](slam) | The SLAM system that builds the Gaussian map with the physics map from an RGB-D sequence. |
| [`demo/`](demo) | An interactive viewer of three mapped rooms with rigid, deformable and cloth simulation. |

## Setup

Tested with Python 3.10, CUDA 11.8 and torch 2.3.1 on Linux. One environment serves the three folders.

**1. Environment**

```bash
conda create -n physmap python=3.10 -y
conda activate physmap
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu118

export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
pip install ninja "cmake<4" wheel
pip install --no-build-isolation -r requirements.txt
```

**2. DINOv3** (for `model/` and `slam/`)

DINOv3 is not part of this repository. Clone its code and download the ViT-L/16 checkpoint with the link that you get after requesting access on the [DINOv3 page](https://github.com/facebookresearch/dinov3).

```bash
git clone https://github.com/facebookresearch/dinov3
export DINOV3_REPO=$PWD/dinov3
export DINOV3_WEIGHTS=/path/to/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
```

**3. Compiled modules** (for `slam/`)

```bash
sudo apt install libpcl-dev
pip install --no-build-isolation ./slam/submodules/diff-gaussian-rasterization-feature-32
pip install --no-build-isolation ./slam/submodules/fast_gicp
```

**4. Optional models** (for `slam/`)

| Model | Needed for |
|---|---|
| SAM 2 | Object masks, when a dataset has no ground-truth instance masks (`MASK=sam2`) |
| Talk2DINO | The feature fidelity that is reported at the end of a run |

```bash
# SAM 2
SAM2_BUILD_CUDA=0 pip install --no-deps --no-build-isolation 'git+https://github.com/facebookresearch/sam2.git'
wget -P slam/weights https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt

# Talk2DINO
git clone https://github.com/lorebianchi98/Talk2DINO
export TALK2DINO_REPO=$PWD/Talk2DINO
```

## Acknowledgements

PhysMap uses [DINOv3](https://github.com/facebookresearch/dinov3) and [Talk2DINO](https://github.com/lorebianchi98/Talk2DINO) for the features, [SAM 2](https://github.com/facebookresearch/sam2) for the object masks, and [gsplat](https://github.com/nerfstudio-project/gsplat), [PyBullet](https://github.com/bulletphysics/bullet3) and [NVIDIA Warp](https://github.com/NVIDIA/warp) for the demo.

## Citation

```bibtex
@article{lee2026physmap,
  title={PhysMap: Online Gaussian Splatting Mapping of Physical Parameters for Interactive Scenes},
  author={Lee, Sibaek and Ha, Seongbo and Kang, Minchul and Kang, Kyeongsu and Yu, Hyeonwoo},
  journal={arXiv preprint arXiv:2612.01495},
  year={2026}
}
```
