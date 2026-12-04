# 🐻 Bear Detector · 熊熊检测器

[English](README.md) | [简体中文](README.zh-CN.md) · [文档](docs/README.md) · [权重](https://github.com/xjn0412/bear-detector/releases) · [Docker](docs/getting-started/DOCKER.zh-CN.md) · [微调](#微调)

**有一点重，就像熊一样。** 作者喜欢熊，而检测器也确实有点“大块头”，于是有了这个名字。它是通用多类别检测器，并不只检测熊。

**训练已完成（2026-11-14）：** Tiny、Small、Base、Large最佳EMA权重均可下载。Tiny / Base / Large分别完成68 / 52 / 44轮；Small由作者在68轮停止。[训练策略](docs/benchmarks/TRAINING_POLICY.md)。

![Bear Detector检测小熊](assets/bear-detected.jpg)

图片由AI生成；框与**0.9637置信度**来自真实**Base第41轮EMA**，PyTorch CPU FP32、640输入。[原始结果与权重哈希](assets/bear-inference.json)。这是展示图片，不是精度基准。

## 性能 · COCO val2017 / RTX5090

新发布混合包：**FP16主体存储 + 原始FP32解码器**。全量5,000张COCO验证，单尺度640、同一最佳EMA，无额外训练；PT与TRT的AP分别列出。

| 模型 | 输入 | AP50:95（PT / TRT） | 参数 M（完整 / 部署） | GFLOPs | PyTorch AMP ms | TensorRT ms | 混合.pt MB |
|---|---:|---:|---:|---:|---:|---:|---|
| [Bear-T](configs/T.yml) | 640 | 56.4851 / 56.4449 | 52.05 / 51.10 | 132.18 | 12.84 | 2.75 | [124.43](https://github.com/xjn0412/bear-detector/releases/download/v0.2.0-tiny/bear-t-coco-mixed.pt) |
| [Bear-S](configs/S.yml) | 640 | 57.8864 / 57.8563 | 73.68 / 72.73 | 201.21 | 16.44 | 3.34 | [167.75](https://github.com/xjn0412/bear-detector/releases/download/v0.1.0-weights/bear-s-coco-mixed.pt) |
| [Bear-B](configs/B.yml) | 640 | 59.0192 / 58.9243 | 112.11 / 111.16 | 310.75 | 15.69 | 3.82 | [244.60](https://github.com/xjn0412/bear-detector/releases/download/v0.2.1-base/bear-b-coco-mixed.pt) |
| [Bear-L](configs/L.yml) | 640 | 60.0748 / 60.0236 | 221.40 / 220.45 | 622.32 | 15.20 | 4.79 | [463.18](https://github.com/xjn0412/bear-detector/releases/download/v0.3.0-large/bear-l-coco-mixed.pt) |

延迟为单张RTX5090 GPU7、batch1，100次预热、3×300次CUDA Event、无CUDA Graph，从GPU输入到top300后处理；不含预处理与主机传输，TRT包含设备输入拷贝。挖矿和训练均停止；引擎并行构建结束后才测速。PT使用FP16主体+完整FP32解码器，TRT10.13.3.9同样保护解码器及敏感归一化/归约。

PT精度验证batch8，TRT固定batch1；因此AP差异同时包含后端及batch数值影响。两项门限均为最多下降0.1 AP点。FLOPs沿用明确范围的算术计数，1 MAC=2 FLOPs，不等同延迟。[完整结果与复现](docs/benchmarks/DEPLOYMENT5090.zh-CN.md) · [FLOPs口径](docs/benchmarks/COMPLEXITY.zh-CN.md)。

### BEAR-S：在每个 ConvNeXt 阶段之后添加 UltraViT 模块

[S-pyramid](configs/S-pyramid.yml) 使用已发布的 DINOv3 ConvNeXt-S，包括 stem、下采样和四个阶段的 3/3/27/3 个 ConvNeXt 块。各阶段先执行原有卷积块，再执行表中的新增模块。增强后的特征同时进入下一 ConvNeXt 阶段和原有的 BEAR 特征分支。C5 用一个全宽单头注意力块替换原来的降维六头上下文模块，C2 细节分支、neck 和六层 decoder 均沿用原设计。

| ConvNeXt 输出（640 输入） | 新增单元 | 重复数 |
|---|---|---:|
| C2 · 160×160×96 | 1×1 → 5×5 深度卷积 → 1×1 的局部混合块，不使用注意力 | 2 |
| C3 · 80×80×192 | 一个局部混合块，接一个独立的单头稀疏注意力块 | 3 对 |
| C4 · 40×40×384 | 96 通道参加单头注意力，结果与 288 个旁路通道拼接后投影 | 5 |
| C5 · 20×20×768 | 全宽单头注意力，Q/K/V 均为 768 维 | 1 |

C3 使用图 1c 括号中的成对结构。每个块各自包含预归一化的空间混合和通道 MLP 两个残差分支。稀疏块用步长 4 的 1×1 卷积生成 Q/K/V（16/16/48 维），在 20×20 网格上做注意力，再用最近邻上采样回到 80×80 后投影。图 1b 同时标注步长 4 和 N/4 个位置，此处采用步长标注，对应二维位置数 N/16。重复数采用 2/3/5/1，约为论文 4/7/10/2 的一半，80×80 的 C3 向下取整为三对；新增块使用通道 LayerNorm 和 2 倍宽度的 GELU MLP。[三星 UltraViT 论文第 3 节与图 1](https://arxiv.org/html/2607.23373v1)

初始化工具检查已发布权重，迁移 ConvNeXt-S、各尺度投影、C2 细节分支、neck 和 decoder，排除原 C5 上下文参数。新增残差分支的末端投影置零；移除旧 C5 模块后，初始预测会改变。640 输入下完整模型为 **237.714 GFLOPs、79.938M 参数**，原 S 为 201.215 GFLOPs、73.683M 参数。微调后的 COCO AP 和 GPU 速度待测。

```bash
python tools/init_s_pyramid.py bear-s-coco-mixed.pt bear-s-pyramid-init.pt
python tools/predict.py --config configs/S-pyramid.yml --checkpoint bear-s-pyramid-init.pt --image assets/bear-detected.jpg --output predictions.json --device cpu
```

## 微调

使用[微调指南](docs/guides/FINETUNE.zh-CN.md)或[Docker快速开始](docs/getting-started/DOCKER.zh-CN.md)，将Bear预训练权重适配到自己的数据集。

**640输入，AP50:95（%）。** 验证集选择权重，测试分数来自独立测试集。

### 工业缺陷微调基准

| 数据集 | Bear-L 验证 | YOLO26x 验证 | Bear-L 测试 | YOLO26x 测试 |
|---|---:|---:|---:|---:|
| CR7-DET | **59.56** | 55.00 | **58.52** | 51.80 |
| GC10-DET | **38.67** | 31.44 | **41.87** | 31.14 |
| NEU-DET | **51.09** | 49.53 | **49.65** | 45.91 |
| KSDD2 · 掩码转检测框 | **39.20** | 26.82 | **36.69** | 11.07 |

验证 = 记录中最高的原生验证mAP；测试 = 对应权重的独立测试结果。**历史Bear验证存在标注ID0局限，统一修正后的FP32测试分数更适合直接比较。**

[完整报告](docs/benchmarks/INDUSTRIAL_TRANSFER.md) · [每轮mAP](validation/benchmarks/industrial-20261116/epoch-progress.md) · [下载CSV](validation/benchmarks/industrial-20261116/all-epochs.csv)

### 通用数据集微调

以下为独立测试结果，各列标明训练预算。

| 数据集 | Bear-B · 50轮 | Bear-L · 50轮 | YOLO26x共享配方 · 50轮 | YOLO26x默认配方 · ≤100轮 |
|---|---:|---:|---:|---:|
| African Wildlife | 91.35 | **91.54** | 83.87 | 82.09 |
| Aquarium | 55.49 | **58.44** | 52.53 | 54.63 |
| VOC2007 · 全标注 | 75.46 | **76.30** | 66.25 | 57.27† |

† VOC采用全标注COCO AP，不是官方VOC AP；默认YOLO按patience20在第21轮停止。

[Bear-B/L报告](docs/benchmarks/BEAR_L_TRANSFER.zh-CN.md) · [YOLO报告与曲线](docs/benchmarks/YOLO_LONG_BUDGET.zh-CN.md)

<details>
<summary>训练条件、结果局限与原始资料</summary>

**工业数据集：** 八组训练全部完成；共享图像与划分，seed42、batch8、最多100轮、patience20。模型大小、预训练与配方不同。CR7/GC10/NEU使用内部划分；KSDD2由分割掩码生成检测框。验证使用不同的原生评估器；历史Bear验证及权重选择保留标注ID0局限。最终测试统一使用修正后的FP32 COCO评估器。

[工业方法与最佳轮次](docs/benchmarks/INDUSTRIAL_TRANSFER.md) · [发布数据审计](docs/benchmarks/INDUSTRIAL_TRANSFER.md#publication-audit) · [TensorRT复验](docs/benchmarks/TENSORRT_REVALIDATION_20261116.md)

**通用数据集：** 只使用一个种子，模型大小、预训练和原生优化不同。Bear-B/L和共享配方YOLO训练50轮；默认配方YOLO最多100轮。这是整套迁移系统的比较，并非仅替换网络结构的消融实验。

[数据与配方](docs/benchmarks/MULTIDATA_TRANSFER.zh-CN.md) · [Wildlife详情](docs/benchmarks/WILDLIFE_TRANSFER.zh-CN.md) · [Wildlife权重](https://github.com/xjn0412/bear-detector/releases/tag/wildlife-transfer-20261114)

</details>

## 仅COCO检测训练的比较

![仅COCO检测训练的精度、参数与计算量](assets/benchmarks/comparison-efficiency.png)

**检测监督限定COCO train2017、640输入，不含Objects365检测预训练阶段。** 骨干表征预训练单独披露：Bear为DINOv3 ConvNeXt，DEIMv2也使用DINOv3特征。这里比较作者发布的整套系统，增强、损失和计算预算没有完全统一。

Bear-B/L达到59.02/60.07AP；对应参照是D-FINE-X的**仅COCO55.8**、RT-DETRv4-X57.0及DEIMv2-X57.8。Bear-S与DEIMv2-X精度接近但参数更多，参数效率仍需改进。原先混合训练数据的总览已替换。

![Bear、YOLO26及当前RT-DETRv4比较](assets/benchmarks/comparison-latest-baselines.png)

**已加入指定基线：** 最新RT-DETRv4-X为57.0AP；YOLO26-x为57.5AP，采用Objects365→COCO训练（虚线）。RT-DETRv4使用仅训练时的DINOv3教师；YOLO26额外数据结果与仅COCO主图保持区分。

[仅COCO表格、训练条件审计与分析](docs/benchmarks/COMPARISON.zh-CN.md) · [单独标注的额外数据/排行榜背景](docs/benchmarks/COMPARISON_EXTRA_DATA.zh-CN.md)。YOLO26已在指定基线图中展示并标注额外数据；Objects365版本和未核验预览仍不进入仅COCO主分组。组织方式参考[Ultralytics](https://github.com/ultralytics/ultralytics)。

## 模型与下载

混合包作为默认下载，所有尺寸采用同一策略；直接加载到FP32模型，推理使用AMP并保留整个FP32解码器。**不要调用整个模型的`half()`**。混合包也可用于微调，准备脚本重置类别头并建立FP32参数与全新优化器。

| 模型 | 参数 | 最佳轮次 | 默认混合包 |
|---|---:|---:|---|
| Tiny | 52.05M | 58 | [124.43 MB](https://github.com/xjn0412/bear-detector/releases/download/v0.2.0-tiny/bear-t-coco-mixed.pt) |
| Small | 73.68M | 57 | [167.75 MB](https://github.com/xjn0412/bear-detector/releases/download/v0.1.0-weights/bear-s-coco-mixed.pt) |
| Base | 112.11M | 42 | [244.60 MB](https://github.com/xjn0412/bear-detector/releases/download/v0.2.1-base/bear-b-coco-mixed.pt) |
| Large | 221.40M | 24 | [463.18 MB](https://github.com/xjn0412/bear-detector/releases/download/v0.3.0-large/bear-l-coco-mixed.pt) |

<details>
<summary>原始FP32 EMA归档（精确复现 / 可选微调起点）</summary>

[Tiny · 208.86 MB](https://github.com/xjn0412/bear-detector/releases/download/v0.2.0-tiny/bear-t-coco-ema.pt) · [Small · 295.46 MB](https://github.com/xjn0412/bear-detector/releases/download/v0.1.0-weights/bear-s-coco-ema.pt) · [Base · 449.16 MB](https://github.com/xjn0412/bear-detector/releases/download/v0.2.1-base/bear-b-coco-ema.pt) · [Large · 886.32 MB](https://github.com/xjn0412/bear-detector/releases/download/v0.3.0-large/bear-l-coco-ema.pt)

保留原始权重用于精确复现；FP16存储舍入无法恢复。它们不包含optimizer/scaler续训状态。

</details>

[SHA256 & usage](docs/models/WEIGHTS.zh-CN.md) · [Epoch history](docs/benchmarks/TRAINING_HISTORY.md)

检测监督仅使用COCO train2017，但DINOv3骨干使用外部LVD-1689M预训练，因此不是所有预训练数据都仅来自COCO，也不是COCO零样本检测。

## 快速开始

公开NVIDIA微调镜像，无需登录：

```bash
docker pull ghcr.io/xjn0412/bear-detector:finetune-cu130
```

| 任务 | 指南 |
|---|---|
| Docker微调、持久化挂载与Small初始化 | [Docker指南](docs/getting-started/DOCKER.zh-CN.md) |
| 源码安装与离线检查 | [安装](docs/getting-started/INSTALL.zh-CN.md) |
| COCO JSON / YOLO标注、任意正整数类别微调 | [微调](docs/guides/FINETUNE.zh-CN.md) |
| PyTorch预测和验证 | [推理](docs/guides/INFERENCE.zh-CN.md) |
| ONNX/TensorRT导出与精度验证 | [导出](docs/guides/EXPORT.zh-CN.md) |
| 查询命令和目录职责 | [命令索引](docs/reference/TOOLS.md) · [仓库结构](docs/reference/REPOSITORY.md) |

镜像已通过构建、依赖与CPU流程检查；镜像内GPU反向/DDP仍需在目标主机验证。数据和权重单独挂载。[全部文档](docs/README.md) · [验证范围](docs/benchmarks/VERIFICATION.zh-CN.md)。

## 架构

![Bear Detector architecture](assets/architecture/bear-detector.svg)

DINOv3预训练**ConvNeXt CNN** → 两个stride32上下文注意力模块 → 卷积多尺度颈部及轻量P2→P3细节分支 → 六层、三尺度DEIMv2查询解码器，300查询，固定640输入。主体FP16；**整个解码器、预测、匹配和损失FP32**。这些配置不使用ViT。[架构指南](docs/models/ARCHITECTURE.zh-CN.md)。

这是基于DEIMv2 / DEIM / D-FINE / RT-DETR的研究集成，不把上游解码器宣称为原创。[训练记录](docs/benchmarks/TRAINING_HISTORY.md) · [基准方法](docs/benchmarks/BENCHMARKS.zh-CN.md) · [验证资料索引](validation/README.md)。

## 写给自己

这个个人仓库，也是我在计算机视觉领域走过七年的一份纪念。说不上多么努力，但那是我人生中的七年。希望未来的我，能找到人生的目标。

—— xjn0412

## 许可与致谢

上游DEIMv2代码仅限**非商业用途**，DINOv3权重另有条款；本仓库不授予商业部署权利。[LICENSE.md](LICENSE.md) · [THIRD_PARTY.md](THIRD_PARTY.md) · [贡献指南](CONTRIBUTING.md)。

感谢DEIMv2、DEIM、D-FINE、RT-DETR、DINOv3和timm；原始声明保留在`source/`和`licenses/`中。
