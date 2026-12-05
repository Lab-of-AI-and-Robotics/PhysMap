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

Code will be released soon.

## Citation

```bibtex
@article{lee2026physmap,
  title={PhysMap: Online Gaussian Splatting Mapping of Physical Parameters for Interactive Scenes},
  author={Lee, Sibaek and Ha, Seongbo and Kang, Minchul and Kang, Kyeongsu and Yu, Hyeonwoo},
  journal={arXiv preprint arXiv:2612.01495},
  year={2026}
}
```
