# 改进的 U-Net 图像分割

本项目在 U-Net 的编码器—解码器和跳跃连接框架上，引入可选骨干网络、解码阶段的 CBAM 注意力和输出前的特征加权。仓库还包含图像预处理、训练、预测、结果拼接与评估脚本，使用前需根据自己的数据和环境调整路径与参数。

## 与原始 U-Net 的区别

下面以 [2015 年原始 U-Net 论文](https://arxiv.org/abs/1505.04597)为参照，说明当前 [`nets/unet.py`](nets/unet.py) 中实现的差异和设计目的。设计目的并不代表本仓库已验证这些改动带来性能提升。

| 位置 | 原始 U-Net | 本项目的实现与设计目的 |
| --- | --- | --- |
| 编码器 | 使用由卷积和池化组成的收缩路径提取特征。 | 可选 **VGG16 或 ResNet50** 提取不同层级的特征，并支持加载预训练权重及冻结、解冻骨干网络。目的是为下游任务利用现有骨干网络的特征表示；效果取决于数据和训练设置。模型类默认 VGG16，训练脚本配置为 ResNet50 且 `pretrained=True`。 |
| 解码器特征融合 | 将上采样后的解码器特征与对应编码器特征拼接，再进行卷积。 | 保留拼接与卷积，并在**四个解码阶段的卷积之后加入 CBAM**。通道注意力根据全局平均池化和最大池化生成通道权重，空间注意力再生成位置权重；目的是让网络自适应调整不同通道和位置的响应。参见 [CBAM 论文](https://arxiv.org/abs/1807.06521)。 |
| 分类层之前 | 最后一层特征经 1×1 卷积映射为类别输出。 | 在最终 1×1 分类卷积前加入代码中命名为 **SFAM** 的模块：全局平均池化 → 1×1 卷积 → sigmoid，生成通道权重并与输入特征相乘。目的是在输出类别分数前再次调整通道响应；该实现没有直接融合多个尺度的特征。 |
| 上采样 | 原论文的扩张路径使用上采样及 2×2 上卷积。 | 解码阶段使用**双线性插值**放大特征，再与跳跃连接特征拼接并卷积。它是一种不需要学习插值权重的尺寸恢复方式；ResNet50 分支在四级解码后还有一次上采样及卷积，以恢复输出分辨率。 |

模型前向流程为：**骨干网络提取多层特征 → 四级上采样、跳跃连接拼接与 CBAM → SFAM 通道加权 → 1×1 分类卷积**。ResNet50 分支在 SFAM 前还有额外的上采样卷积块。原始 U-Net 同样具有编码器—解码器和跳跃连接，这些共同结构并非本项目新增。

目前仓库未提供与原始 U-Net 的受控对比或消融结果，不能据此断言精度、速度或参数量的变化。若要判断各部分是否有效，应统一数据划分、输入和训练条件，分别比较基线、加入 CBAM、加入 SFAM 以及两者结合的结果，并报告 IoU、F1 等指标和计算成本。`nets/` 中虽有 ASPP 和 ECA 文件，但当前 `Unet` 的前向路径未调用它们。

## 文件与使用

| 入口 | 用途 |
| --- | --- |
| `prepare_data.py` | 转换图像或二值标签、成对随机裁剪和翻转、生成 VOC 划分。 |
| `train.py` | 训练或从已有分割权重开始微调，按验证损失保存 `best.pth` 和 `last.pth`。 |
| `predict.py` | 从权重识别骨干网络和类别数，批量输出原图尺寸的类别索引 PNG。 |
| `evaluate_masks.py` | 计算混淆矩阵、IoU、F1、精确率、召回率、像素准确率及 Cohen’s κ。 |
| `crop_tiles.py` / `merge_predictions.py` | 裁切遥感图块并把预测结果拼回 TIFF。 |

主流程需要 Python 3.10 及以上和 `requirements.txt` 中的依赖。遥感裁剪和拼接另需可导入 `osgeo.gdal` 的环境。数据集及已有模型权重由使用者提供。

```bash
python -m pip install -r requirements.txt
python prepare_data.py split VOCdevkit/VOC2007 --val 0.1 --test 0.1 --seed 0
python train.py VOCdevkit/VOC2007 runs/example --backbone resnet50 --classes 2 --size 512
python predict.py runs/example/best.pth VOCdevkit/VOC2007/JPEGImages predictions
python evaluate_masks.py VOCdevkit/VOC2007/SegmentationClass predictions --num-classes 2 --split VOCdevkit/VOC2007/ImageSets/Segmentation/test.txt
```

VOC 目录下使用 `JPEGImages/` 和 `SegmentationClass/`，影像和标签按文件名配对。标签使用单通道或调色板 PNG，每个像素存储类别号。二值 0/255 标签可用 `prepare_data.py convert 原标签目录 输出目录 --mode binary` 转为 0/1。来自同一区域的重叠图块应按区域划分，再分别裁剪和增强。随机划分适用于彼此独立的样本。

新训练入口默认使用水平翻转、Focal + Dice、Adam 和余弦学习率。可通过 `--weights` 加载匹配的分割权重，或用 `--pretrained` 初始化骨干。旧训练脚本移到 `legacy/` 供查阅，其中包含原有 DDP、混合精度和 TensorBoard 配置，复现实验时需要按旧脚本配置运行。新训练入口的验证损失与旧训练过程的结果可能不同。

遥感图块流程使用同一组裁剪尺寸和重叠量。使用原始影像作为空间参考时，输出 TIFF 会继承其投影和仿射变换。

```bash
python crop_tiles.py input.tif tiles --crop-size 512 --overlap 64
python predict.py best_epoch_weights.pth tiles tile_predictions --prefix pred_
python merge_predictions.py tile_predictions merged.tif --crop-size 512 --overlap 64 --indexed --reference input.tif
```

裁剪读取栅格第一波段并仅保留完整图块。右侧和底部可能剩余未覆盖像素。拼接要求 `pred_image_<列>_<行>.png` 构成从零开始的完整矩形网格，重叠区域按顺序覆盖。`--indexed` 保留类别号，默认模式兼容旧版 RGB 输出。请为每次裁剪和预测使用独立输出目录，避免混入上一批图块。

评估要求预测与真实标签同名同尺寸。超出类别范围的真实标签会被忽略，分母为零的指标显示为 NaN。训练裁剪与增强输出为 VOC 样本，不携带源影像空间参考。

## 来源与许可

本仓库整理自已有代码，原作者和许可信息尚未确认。请在确认权利和适用许可后再进行进一步分发或使用。
