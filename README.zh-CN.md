# DSCE-Net · 面向越野道路分割的跨模态双差分编码网络

[English](README.md) · [网络实现](dsce/model.py) · [全部权重](checkpoints) · [复现细节](REPRODUCING.md) · [使用与署名声明](NOTICE.md)

道路边界附近，图像纹理与激光雷达几何响应的局部变化可能方向相反。即使两路响应各自保留了边缘，融合后也可能只剩很弱的对比。DSCE-Net 将两路特征投影到相同的道路子区域，在水平和垂直方向的重叠窗口中同时计算融合响应的局部变化和两路响应差值的局部变化。成对编码的和恢复融合差分，差保留模态之间的相对变化。两层编码先后完成邻域交互与通道重组，最后由子像素解码器输出道路分割结果。

仓库包含最终固定双差分网络、12 份原始训练权重、训练和推理代码、ORAD-3D 预处理接口、评价脚本及可复算的匿名统计。网络可训练参数为 163,808 个，冻结的视觉和几何编码器另计。

## 快速使用

在 Python 3.10 或以上版本的独立环境中执行以下命令。下列检查可在 CPU 上运行，无需原始数据。

```bash
git clone https://github.com/61a/DSCE-Net.git
cd DSCE-Net
python -m pip install -r requirements.txt
python verify.py
python infer.py --demo
python report.py
python -m unittest discover -s tests -v
```

- `verify.py` 逐一检查权重的 SHA-256、参数对应关系、训练样本顺序和推理输出。
- `infer.py --demo` 使用两组合成特征检查网络能否运行，输出网格尺寸为 90 × 160。
- `report.py` 从[分组统计](results/counts.csv)复算六种评价设置的道路或代理前景 IoU、平均交并比与边界交并比。[英文首页](README.md#reference-results)列出完整数值。

## 如何选用权重

在新场景上推理，推荐从[全量训练权重 1701](checkpoints/full/seed-1701.pt)开始。三个全量训练模型都使用 ORAD-3D 的 1,663 帧源域样本。文件名中的 1701、2718 和 3141 对应三次独立训练。论文结果对每次训练的指标等权平均。

复现跨日评价时使用 [fold-0](checkpoints/fold-0)、[fold-1](checkpoints/fold-1) 和 [fold-2](checkpoints/fold-2) 中的相应权重。每折留出四个采集日。三个训练子集分别含 1,075、1,131 和 1,120 帧。全量模型见过这些日期，不能用于跨日留出评价。

## 推理与训练

已有配对特征时，直接用下列命令进行推理。输入文件含视觉特征 `r` 和几何特征 `l`，形状分别为 `[N,384,24,40]` 和 `[N,16,24,40]`。输出包含道路概率、二值掩膜和原始行号。

```bash
python infer.py --input data/scene.npz --output outputs/scene.npz
python train.py data/source.npz --fold 3 --seed 1701 --device cuda --output runs/full-1701.pt
python infer.py --input data/source.npz --checkpoint checkpoints/fold-0/seed-1701.pt --fold 0
```

训练还需要每个输出格的道路像素占比 `y` 和有效像素占比 `w`，跨日划分需要 `date`。从原始图像和点云开始时，请按[预处理说明](REPRODUCING.md#prepare-orad-3d)另行获取冻结的 DINOv3 和 AME-2 权重。原始数据、第三方模型及个人环境配置均未打包。

跨日评价先按日期计算指标，再对日期和训练重复等权平均。迁移评价在各设置内汇总计数后计算指标，再对三次训练取平均。KITTI 的 32 帧来自公开训练集中的八条轨迹。GOOSE 与 RELLIS-3D 使用具体地表类别构造代理前景。冬季、GOOSE 和 RELLIS-3D 结果属于回顾性分析。请结合[评价口径](REPRODUCING.md#evaluation)解读结果。
