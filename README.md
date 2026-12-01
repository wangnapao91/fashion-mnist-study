# 基于卷积神经网络的服饰商品图像分类与误判分析

使用 NumPy 在 Fashion-MNIST 上训练多层感知机（MLP）与卷积神经网络（CNN），比较十类服饰商品在原图和水平平移后的识别表现。逐图记录可用于核查准确率、类别混淆及两个模型各自识别正确的样本。

## 环境与快速复现

已在 Windows、Python 3.12、NumPy 2.3.5、Pillow 13.0.0、CPU 环境下复现。NumPy 用于模型训练和评价，Pillow 用于生成误判样本图。下载或克隆仓库后进入仓库根目录，建议先创建并激活 Python 3.12 虚拟环境，然后依次执行：

```sh
python -m pip install -r requirements.txt
python download_data.py
python experiment.py
python analyze.py
```

## 数据获取

下载脚本从 Fashion-MNIST 官方 S3 存储桶获取文件，保存到 dataset/，逐个核对官方 MD5。已有且校验通过的文件会跳过下载。如果网络中断，可以重新执行。也可以从[作者仓库的数据目录](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion)手动下载以下四个压缩文件，原名放入 dataset/，保留 gz 格式。

- train-images-idx3-ubyte.gz
- train-labels-idx1-ubyte.gz
- t10k-images-idx3-ubyte.gz
- t10k-labels-idx1-ubyte.gz

每张图为 28×28 灰度图。官方训练集按类别各留 600 张作验证，最终训练、验证、测试分别为 54,000、6,000、10,000 张。像素除以 255 归一化。

## 方法和实验条件

MLP 的两个隐藏层分别有 64、32 个单元。CNN 使用两层核大小 2×2、步长 2 的卷积，通道数分别为 8 和 16，最后展平并分类。两模型均使用 ReLU、交叉熵和 Adam，每批 128 张，学习率 0.001，训练 6 轮，按验证准确率选择参数。数据划分、权重初始化、洗牌种子依次为 2026、42、7。平移测评使用同一批测试图，水平移动两个像素，空出区域补零。

## 主要结果

| 模型 | 参数量 | 最佳验证轮次 | 原图准确率 | 左移准确率 | 右移准确率 |
|---|---:|---:|---:|---:|---:|
| MLP | 52,650 | 6 | 87.17% | 58.81% | 56.40% |
| CNN | 8,418 | 5 | 87.01% | 62.09% | 70.43% |

两者在 8,343 张原图上均正确，在 925 张上均错误。另有 374 张仅 MLP 正确，358 张仅 CNN 正确。CNN 的衬衫召回率为 65.1%，MLP 为 61.2%。在左端两列全零的 6,125 张图上，CNN 左移后准确率仍由 83.69% 降至 53.32%。以上结果来自一次固定种子的训练。

## 输出与核查

| 文件 | 内容 |
|---|---|
| results/validation.csv | 两模型逐轮验证准确率 |
| results/predictions.csv | 测试索引、真实标签和各模型在三个条件下的预测 |
| results/MLP_confusion.csv、results/CNN_confusion.csv | 原图混淆矩阵，行是真实类别，列是预测类别，顺序见表头 |
| results/cases.png | 上排为仅 CNN 判断正确的样本，下排为两模型均错的样本，各取最早的五个测试索引 |

experiment.py 会重新生成逐轮记录和预测，analyze.py 根据这些预测重建矩阵与样本图，并在终端打印平移分组统计。样本索引和类别编号均从 0 开始。编号 0 至 9 依次对应 T 恤／上衣、长裤、套衫、裙装、外套、凉鞋、衬衫、运动鞋、包、短靴。

![十个预测案例](results/cases.png)

数据来源：Xiao、Rasul 与 Vollgraf，Fashion-MNIST（2017）。[数据集说明](https://github.com/zalandoresearch/fashion-mnist)
