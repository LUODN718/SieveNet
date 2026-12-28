# SieveNet（多域特征筛分网络 · Multi-Domain Feature Sieving Network）

本目录记录 **SieveNet** 的完整结构实现、零训练可行性探针、纯交叉熵（Pure CE，零蒸馏）全量 ImageNet-1K 20 轮训练曲线与官方 Val50k 评测结果。

## 方法概述

**SieveNet** 以“多域特征筛分（Feature Sieving）”为核心思路，在不改变 `160×160` 完整输入图像、不破坏块间残差接口的前提下，在 MCUNet-in2 高分辨率倒残差块（MBConv）内部协同筛除**通道、频域（细节）与空间**三个维度的冗余计算：

1. **通道域筛分（Channel Sieving）**：继承 DCR2 Path 0 的通道分组稀疏结果，将 `B02、B04、B06、B07` 中未激活的 30%–33% 闲置扩充通道物理剪除，参数量由 729,974 降至 **716,760**。
2. **频域/细节筛分（Frequency Sieving）**：针对最耗算力与内存的 5 个高分辨率残差块 **`B02、B03、B04`（40×40）与 `B06、B07`（20×20）**，按通道空间高频能量占比
   $$r_c = \frac{\|a_c - \text{Upsample}(\text{AvgPool}_{2\times 2}(a_c))\|_2^2}{\|a_c\|_2^2}$$
   将扩充通道筛分为两路（其余 13 个块与块间残差接口保持不变）：
   - **高频细节通道（25%）**：保留在全分辨率（`40×40` / `20×20`），专注抓取前景边缘与细粒度纹理；
   - **低频结构通道（75%）**：经 `AvgPool(2×2)` 筛入半分辨率（`20×20` / `10×10`），以 **1/4 空间计算量**执行倒残差卷积（同时等效感受野扩大 2×），再 `NearestUpsample` 乘可学习通道缩放 `low_scale` 后与高频支路相加并汇入恒等残差。
3. **空间域筛分（Spatial Sieving，可选）**：在 `SieveNet-FS` 中，50% 低频通道覆盖全图半分辨率以保留全局上下文，50% 高频通道仅在 `B01` 4K 参数空间打分头（由网络自身 `B17 Self-CAM` 闭环自监督，无外部 Teacher）选出的连续前景窗口（`28×28` / `14×14`）上执行残差细化。

> **两个已验证型号**：
> - **`SieveNet-F`**（对应配置 `octave25`）：通道 + 频域筛分，全程仅使用标准静态 TFLM 算子，无动态选区器，可直接单文件导出 INT8 TFLite 部署至 ESP32-S3。
> - **`SieveNet-FS`**（对应配置 `trisparse50_28`）：通道 + 频域 + 空间三域联合筛分。
>
> **学术定位说明**：高低频多分辨率通道分流的基础算子思想源自 Octave Convolution（Chen et al., ICCV 2019）；SieveNet 将其面向 TinyML 倒残差块（MBConv）改造为无接口破坏的块内多域特征筛分结构，并与通道稀疏、前景空间残差筛分统一验证。

## 全量 ImageNet-1K 官方 Val50k 结果（50,000 张，纯 CE 无蒸馏）

训练配方：全量 1,281,167 张 ImageNet-1K 训练集、20 轮、batch 256、seed 2026、SGD（momentum 0.9、weight decay 4e-5、1 轮 warmup + cosine `0.02 → 1e-4`）、输入归一化 `[-1, 1]`、**纯标准交叉熵（无 Teacher、无 KD）**。

| 模型 | 筛分域 | 训练目标 | Val50k Top-1 | Val50k Top-5 | MAC / 图（相对 IN2 / DCR2） | 参数量 | B02 理论 INT8 峰值 |
|---|---|---|---:|---:|---:|---:|---:|
| MCUNet-in2 · RGB160 (F0) | 无（稠密基线） | 纯 CE | 61.028% | 83.326% | 67.287M（基准） | 729,392 | 325.0 KiB |
| DCR2 Path 0 · RGB160（原版） | 通道 | 通道稀疏 | 59.856% | 82.640% | 57.687M（↓14.3% vs IN2） | 729,974 | 225.0 KiB |
| **`SieveNet-F`**（`octave25`） | **通道 + 频域** | **纯 CE** | **59.652%** | **82.226%** | **43.525M（↓35.3% / ↓24.6%）** | **716,760** | **75.0 KiB（↓66.7%）** |
| **`SieveNet-FS`**（`trisparse50_28`） | **通道 + 频域 + 空间** | **纯 CE** | **58.868%** | **81.580%** | **42.405M（↓37.0% / ↓26.5%）** | **720,937** | **74.0 KiB（↓67.1%）** |
| DCR2 Path 0 · RGB112（静态基线） | 静态分辨率 | 纯 CE | 55.310% | 79.076% | 29.821M（↓55.7% vs IN2） | 729,974 | 110.3 KiB |

- **相对原版 DCR2-160**：`SieveNet-F` Top-1 仅低 **0.204 pp**，同时再降 **24.6% MAC**、参数量更低、B02 峰值激活暴降 **66.7%**（225 KiB → 75 KiB）。
- **相对同算力静态缩放前沿**：`DCR2-112` 与 `DCR2-160` 线性插值在 `43.53M MAC` 处为 `57.55%`，`SieveNet-F` 高出 **+2.11 pp**，`SieveNet-FS` 高出 **+1.51 pp**。

## 最终权重校验哈希（本地保存，按仓库规则不提交二进制）

- **`SieveNet-F`** (`output/octave25_pureCE_e20/final.pt`) SHA-256: `ee423d9837ba2e794ce13f749a7b654217c9fcafed10fe8386ab8cfa6f893393`
- **`SieveNet-FS`** (`output/trisparse50_28_pureCE_e20/final.pt`) SHA-256: `3dab6bc3856bb061758af44072883363c9ef7aa3b0b25a86dcd4fc2c8ef6b593`

## 复现命令

```bash
# 1. 核验全部 5 档结构的精确 MAC、参数量、B02 峰值与反向梯度
python -B train_trisparse.py --mode all_preflight

# 2. 零训练可行性探针（5,000 张分层验证集）
python -B probe_trisparse.py

# 3. 复现 SieveNet-F (octave25) 全量 20 轮纯 CE 训练与 Val50k 评测
python -B train_trisparse.py --mode octave25 --epochs 20 --workers 6

# 4. 复现 SieveNet-FS (trisparse50_28) 全量 20 轮纯 CE 训练与 Val50k 评测
python -B train_trisparse.py --mode trisparse50_28 --epochs 20 --workers 6
```
