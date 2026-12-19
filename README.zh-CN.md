# DSCE-Net：面向越野道路分割的相机与激光雷达双空间对比编码网络

[English](README.md) · [网络实现](dsce/model.py) · [权重清单](checkpoints/manifest.json) · [复现说明](REPRODUCING.md) · [使用说明](NOTICE.md)

在路面与路肩交界处，视觉响应与几何响应沿相反方向变化时，融合响应可能与道路内部一样平缓。DSCE-Net 在同一邻域内度量融合响应的空间变化和两路响应有符号差的空间变化，区分融合对比相近、视觉与几何变化模式不同的区域。

本仓库提供论文的**两阶段自适应 DSCE-Net**、训练与推理代码、ORAD-3D 特征提取工具、**20 份分割头权重**，以及复算论文表 1、表 2 和补表 S2 中 DSCE-Net 各项指标所需的汇总计数。

## 快速使用

建议使用 Python 3.10 及适配本机硬件的 PyTorch。以下命令可在 CPU 上运行，无需下载数据集和外部主干权重。

```bash
git clone https://github.com/61a/DSCE-Net.git
cd DSCE-Net
python -m pip install -r requirements.txt
python verify.py
python infer.py --demo
python report.py
python -m unittest discover -s tests -v
```

- `verify.py` 检查全部 20 份权重的 SHA-256、严格加载、训练样本顺序和合成输入前向计算。
- `infer.py --demo` 用默认全量源域权重处理两组合成特征，每帧输出 90 × 160 的道路概率网格。
- `report.py` 从[已归档的计数](results/counts.csv)复算论文指标，不会重新执行数据集推理。

## 选择权重

| 用途 | 权重目录 | 训练帧数 | 更新步数 |
|---|---|---:|---:|
| 跨域迁移或新场景分割 | [全部源域数据](checkpoints/full) | 1,663 | 3,119 |
| ORAD-3D 跨日评价第 0 折 | [第 0 折](checkpoints/fold-0) | 1,075 | 2,016 |
| ORAD-3D 跨日评价第 1 折 | [第 1 折](checkpoints/fold-1) | 1,131 | 2,121 |
| ORAD-3D 跨日评价第 2 折 | [第 2 折](checkpoints/fold-2) | 1,120 | 2,100 |

每个目录包含 5 份 PyTorch 状态字典。新场景默认使用全量源域训练的 [1701](checkpoints/full/seed-1701.pt)，也可选择 [2718](checkpoints/full/seed-2718.pt)、[3141](checkpoints/full/seed-3141.pt)、[5772](checkpoints/full/seed-5772.pt) 或 [8119](checkpoints/full/seed-8119.pt)。论文分别评价各个种子后对指标取均值，无需集成模型。

输入文件包含已对齐的 DINOv3 ViT-S/16 特征 `r`（形状为 `[N,384,24,40]`）和激光雷达特征 `l`（形状为 `[N,16,24,40]`）。从原始数据开始处理时，请按[特征提取说明](REPRODUCING.md#prepare-orad-3d)另行获取两个冻结编码器。

```bash
python infer.py --input data/scene.npz --output outputs/scene.npz
```

输出包括概率 `probability`、布尔道路掩膜 `mask` 和原始行号 `index`。进行 ORAD-3D 跨日评价时，请使用对应折的权重，避免在训练数据上评价全量源域模型。

## 自适应成对投影

设同一子区域的两路预测分数为 $r$ 和 $\ell$，网络通过同一窗口算子 $\mathcal C$ 计算融合对比和模态对比。

$$
F=\mathcal C\,\sigma(r+\ell),\qquad G=\mathcal C\,[\sigma(r)-\sigma(\ell)].
$$

网络根据两种对比的幅度、相对强度和有符号一致性学习保留系数 $\rho$，再将两个投影分量分别进行组归一化。

$$
A_R=\tfrac12(F+\rho G),\qquad A_L=\tfrac12(F-\rho G).
$$

两个分量之和保持融合对比 $F$，二者之差保留 $\rho G$。投影先于归一化，使融合对比和保留的模态对比在空间上的一致程度影响两个分量的相对归一化尺度。每阶段为八种子区域类型各学习五个系数，四个象限共享这些系数。与固定投影相比，两阶段共增加 80 个可训练参数。

分割头含 **163,888 个可训练参数**。计入冻结的图像和高程编码器，完整网络共有 **21,800,435 个参数**。按补充材料 B.2 节的统计方式，每帧计算量为 **59.058 GFLOPs**。

## 论文结果

精度单位为 %。表 1 使用 1701、2718、3141 三个种子，表 2 和补表 S2 另含 5772、8119。各项均采用两阶段训练结束后的最终权重。

| 论文表号 | 评价设置 | 种子数 | 道路 IoU | mIoU | 边界 IoU |
|---|---|---:|---:|---:|---:|---:|
| 1 | ORAD-3D 跨日 | 3 | 88.276 | 91.319 | 28.895 |
| 1 | 芬兰冬季道路 | 3 | 84.291 | 87.186 | 25.734 |
| 2 | ORAD-3D 跨日 | 5 | 88.363 | 91.386 | 29.157 |
| 2 | 芬兰冬季道路 | 5 | 83.245 | 86.214 | 24.932 |
| S2 | A2D2 | 5 | 86.314 | 89.238 | 32.930 |
| S2 | KITTI Road | 5 | 70.025 | 80.373 | 18.878 |
| S2 | KITTI 语义子集 | 5 | 84.749 | 89.938 | 32.935 |

ORAD-3D 对 12 个留出采集日等权平均。芬兰冬季道路在测试和验证划分内分别合并计数、计算指标，再对两个划分等权平均。其他迁移数据集在每个种子内汇总全部帧的计数。KITTI Road 使用有标注的训练集图像。类别定义和迁移评价范围详见[评价协议](REPRODUCING.md#evaluation)。
