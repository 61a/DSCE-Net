# Scope, attribution and use

This repository contains the DSCE-Net research implementation and its learned segmentation parameters. Access to this repository does not grant a public license to redistribute the code, checkpoints or associated materials. No open-source license is declared here. Contact the repository owner to arrange reuse or distribution.

When reporting results, identify the method as **DSCE-Net, Dual Spatial Contrast Encoding for Camera–LiDAR Off-Road Segmentation**, include the [repository URL](https://github.com/61a/DSCE-Net), and record the exact commit, checkpoint, split and foreground mapping. This repository makes no claim of publication or acceptance.

## External components

- The frozen visual branch uses [DINOv3](https://github.com/facebookresearch/dinov3), ViT-S/16 pretrained on LVD-1689M. Obtain the code and checkpoint from the provider under its terms.
- The four projected bird's-eye-view channels use the frozen scan model from [AME-2](https://github.com/leggedrobotics/ame2_minimal/tree/2f68676cc5388cc97c128036936d9a3d7c399d19). The adapter in this repository uses its deployed filter ordering, an ORAD-aligned height grid and a per-cell lower quartile.
- PyTorch, NumPy and optional OpenCV are installed separately. Their respective licenses apply.
- ORAD-3D, Finnish Winter, KITTI, GOOSE and RELLIS-3D belong to their respective providers. Obtain data and permissions from the original sources. The repository provides aggregate evaluation counts without images, point clouds, labels, coordinates or sample identifiers.

External pretrained weights, backbone source trees and datasets are excluded. The included model was evaluated for research on the settings documented in [REPRODUCING.md](REPRODUCING.md). Its outputs have not been validated for safety-critical vehicle control.

## 中文声明

本仓库提供 DSCE-Net 研究实现及其分割网络训练权重。当前未指定开源许可证。涉及再分发或另行授权的使用，请联系仓库所有者。使用研究结果时请注明方法名称、仓库地址、提交版本、权重文件和评价划分。外部预训练模型、依赖库和数据集遵循各自提供方的使用条件。
