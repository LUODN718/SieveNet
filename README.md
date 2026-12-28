# SieveNet: Multi-Domain Feature Sieving Network for TinyML ImageNet-1K Inference

[![PyTorch](https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch)](src/sievenet/trisparse_model.py)
[![Dataset](https://img.shields.io/badge/ImageNet--1K-Val50k%20Verified-1976D2)](results/sievenet_20261228/sievenet_f/summary.json)
[![Training](https://img.shields.io/badge/Objective-Pure%20CE%20(Zero%20KD)-2E7D32)](src/sievenet/train_trisparse.py)
[![Target](https://img.shields.io/badge/Target-MCU%20%2F%20ESP32--S3%20%2F%20STM32H743-6A1B9A)](results/sievenet_20261228/README.md)

**SieveNet** (*Multi-Domain Feature Sieving Network*) is a pure-Cross-Entropy, MCU-friendly lightweight CNN architecture built on top of MCUNet-in2 / DCR2 for ImageNet-1K classification. Instead of distorting, downsampling, or cropping the input image—approaches that systematically underperform uniform resolution scaling on compact 730K-parameter networks—**SieveNet** preserves the complete `160×160` RGB input and all inter-block residual interfaces, and performs structured **Channel + Frequency (Detail) + Spatial feature sieving** directly *inside* the five highest-cost inverted residual blocks (`B02, B03, B04` at `40×40` and `B06, B07` at `20×20`).

### Headline Results (Official ImageNet-1K Val50k, 50,000 Images, Zero KD)

- **`SieveNet-F`** (Channel + Frequency Sieving, static TFLM-ready single graph):
  - **59.652% Top-1 / 82.226% Top-5** on complete official ImageNet-1K Val50k (**−0.204 pp** vs. DCR2-160 `59.856%`)
  - **43.525M Conv/Linear MACs** (**−35.3%** vs. MCUNet-in2 `67.287M`, **−24.6%** vs. DCR2-160 `57.687M`)
  - **716,760 parameters** (**fewer** than both MCUNet-in2 `729,392` and DCR2-160 `729,974`)
  - **75.0 KiB B02 INT8 peak activation** (**−76.9%** vs. MCUNet-in2 `325.0 KiB`, **−66.7%** vs. DCR2-160 `225.0 KiB`)
  - **+2.11 pp above the static resolution scaling frontier** (`57.55%` linearly interpolated between DCR2-112 and DCR2-160 at `43.53M MAC`)
- **`SieveNet-FS`** (Channel + Frequency + Self-CAM Spatial Sieving):
  - **58.868% Top-1 / 81.580% Top-5** at **42.405M MACs** (**−37.0%** vs. MCUNet-in2, **−26.5%** vs. DCR2-160), **720,937 parameters**, and **74.0 KiB B02 INT8 peak** (**+1.51 pp** above static scaling).

---

## Table of Contents

1. [Motivation & Empirical Diagnosis: Why Input-Level Sparsity Fails on Tiny CNNs](#1-motivation--empirical-diagnosis-why-input-level-sparsity-fails-on-tiny-cnns)
2. [Detail vs. Spatial Block Diagnostic Radar (960-Image Truth Study)](#2-detail-vs-spatial-block-diagnostic-radar-960-image-truth-study)
3. [Method: SieveNet Multi-Domain Feature Sieving Architecture](#3-method-sievenet-multi-domain-feature-sieving-architecture)
4. [Main ImageNet-1K Val50k Results & Comprehensive Comparisons](#4-main-imagenet-1k-val50k-results--comprehensive-comparisons)
5. [Ablations, Zero-Training Analysis & Training Convergence](#5-ablations-zero-training-analysis--training-convergence)
6. [MCU Hardware Compatibility & Peak SRAM Analysis](#6-mcu-hardware-compatibility--peak-sram-analysis)
7. [Repository Layout & Exact Reproduction](#7-repository-layout--exact-reproduction)
8. [Checkpoint Provenance, Limitations & Future Work](#8-checkpoint-provenance-limitations--future-work)

---

## 1. Motivation & Empirical Diagnosis: Why Input-Level Sparsity Fails on Tiny CNNs

A widespread intuition in TinyML progressive inference is to exploit **detail sparsity** (e.g., Haar wavelet subbands `LL/LH/HL/HH`) and **spatial sparsity** (e.g., foreground RoI cropping, foveated warping, or two-pass coarse-to-fine local crops) at the **input or early-layer level**. Prior to designing SieveNet, we systematically evaluated over ten full ImageNet-1K (`1,281,167` train / `50,000` official Val50k) input-level and two-pass schemes on MCUNet-in2 (`729K` params):

| Prior Input/Crop/Two-Pass Scheme | Objective | MACs / Image | Official Val50k Top-1 | Gap vs. Matched Static Scaling | Root Failure Mode |
|---|---|---:|---:|---:|---|
| Native Haar `LL80` (`F1`, 20 ep) | Pure CE | 18.022M | 48.262% | −1.08 pp vs. DCR2-RGB80 | Discards high-freq detail globally |
| Signed 12-ch Haar (`LL+LH+HL+HH` @ 80×80, 5 ep) | Pure CE | 20.095M | 48.516% | +0.06 pp over 3-ch LL80 | 3×3 stem bottlenecks 4 subbands at 80×80 |
| Haar Dual-Stream `S4` | Pure CE | 23.348M | 48.914% | Below RGB80-DCR2 (15.62M) | Extra stem/branch overhead without spatial gain |
| `Haar112` Mixed-Res + DCR2 Path 0 (`M0`, 15 ep) | Pure CE | 29.821M | 53.278% | **−2.03 pp** vs. uniform RGB112-DCR2 | Unsupervised Haar energy locks onto background clutter |
| `LL80` + CAM-Selected `RGB80` Crop (`C1`, 20 ep) | Pure CE | 36.044M | 51.888% | **−3.43 pp** vs. static RGB112 `B1` | Two-pass duplicate compute; 80×80 crop cuts object |
| `LL80` + 2× `RGB64` Local Crops (`N0`, 20 ep) | Pure CE | ~39.0M | 49.398% | **−5.92 pp** vs. static RGB112 `B1` | Fragmented patches lose global spatial coherence |
| Hard-Cropped `B02 RoI32` (L2 energy, 5 ep) | Pure CE | 50.232M | 56.186% | Below static frontier | Permanently discards 36% outer context; 325 KiB peak |
| Hard-Cropped `B02 SRoI32 + GC` (CAM scorer, 15 ep) | CE + KD | 50.822M | 56.844% | Below static frontier | Permanent spatial truncation still hurts border/context |
| Two-Pass Early-Exit (`RGB80 → RGB160` DCR2) | KD (Pass 1) | 39.7–52.9M | −0.37 to −0.51 pp | Below static mix on held-out 25k | 27.1% Pass-1 sunk cost (no feature reuse) |

**Key Takeaway**: On a tiny 730K-parameter CNN, **modifying the input or permanently truncating intermediate feature maps destroys information needed by hard images**, while **two-pass non-reusing cascades pay duplicated compute overhead**. In contrast, **DCR2** (which keeps the full `160×160` input intact and prunes redundant *internal* expansion channels inside `B02, B04, B06, B07`) achieved **59.856% Val50k** at **57.687M MACs** and **1.37× measured speedup on ESP32-S3** (`1,075 ms → 782 ms`). This motivated **SieveNet**: moving detail and spatial sparsity *inside* the high-resolution inverted residual blocks alongside channel sparsity.

---

## 2. Detail vs. Spatial Block Diagnostic Radar (960-Image Truth Study)

To understand *which* image details and spatial regions actually matter—and why unsupervised pixel heuristics failed—we mined two ground-truth 960-image (`24` ImageNet classes × `40` images, `576` discovery / `384` held-out / `301` LL-error focus subset) `5×5` (`32×32`-block) importance matrices (`D[i, 25]`: margin gain from restoring `LH/HL/HH` onto `LL`; `S[i, 25]`: margin drop from occluding RGB blocks) and benchmarked **21 zero-training block-scoring signals** ([src/sievenet/run_radar.py](src/sievenet/run_radar.py), [REPORT.md](results/sievenet_20261228/detail_spatial_radar/REPORT.md)):

1. **Extreme true block-level sparsity**: Only **3.9 / 25** blocks account for **50%** of positive detail gain (**Top-5 = 66.4%**, **7.9 / 25 = 80%**), while **36.6%** of detail blocks and **41.6%** of spatial blocks have *negative* marginal contribution (background noise). Restoring `HL+LH` on only the oracle Top-8/25 blocks (`32%` area) reaches **69.53% Top-1** on the 384 held-out images—**+2.34 pp higher than full RGB160 (`67.19%`)**.
2. **Detail blocks (`D`) and Spatial blocks (`S`) are distinct**: Per-image Spearman correlation between `D` and `S` is only **`0.137 ± 0.266`** (Top-5 overlap `33.3%`, vs. `20.0%` random). Spatial blocks track coarse object silhouette, whereas detail blocks concentrate on fine-grained diagnostic parts (faces, ears, fur, beaks, architectural windows).
3. **Frequency subband asymmetry & class stratification**: `HL + LH` alone (dropping `HH` completely) recovers **98.01%** of the 301 LL errors (**66.41%** vs. **67.19%** full RGB160), with `HL > LH` in `18/24` classes. Fine-grained mammals (`three-toed sloth`, `polecat`, `Norwegian elkhound`, `otterhound`) gain `+3.2` to `+5.6` margin from `HL/LH`, while color/shape classes (`tennis ball`, `tick`, `medicine chest`) show strong spatial concentration (`maxS = +3.0` to `+4.0`) but near-zero high-frequency gain.
4. **Why unsupervised Haar energy failed**: Visual inspection confirms that raw Haar energy fires heavily on high-frequency background clutter (grass, tree bark, foliage), whereas lightweight semantic scorers (`sroi_scorer_v2` at `B02`, 4K params) capture **46.1%** of oracle Top-5 detail gain (vs. `35.0%` for Haar energy) and improve real Top-8 `HL+LH` restoration accuracy by **+7.55 pp** (`51.56% → 59.11%`).

![SieveNet Detail vs Spatial Signal Radar](results/sievenet_20261228/detail_spatial_radar/fig1_radar_comparison.png)

![12-Image Visual Diagnostic Case Studies](results/sievenet_20261228/detail_spatial_radar/fig2_case_studies_12imgs.png)

---

## 3. Method: SieveNet Multi-Domain Feature Sieving Architecture

### 3.1 Target Bottleneck Blocks

Per-block profiling of `DCR2 Path 0` at `160×160` (`57.687M` MACs total) reveals that **five high-resolution residual blocks (`B02, B03, B04` at `40×40` and `B06, B07` at `20×20`) consume 25.178M MACs (`43.6%` of the entire network)** and drive peak activation SRAM (`B02`: `225.0 KiB`). All five blocks have identity residual shortcuts ($y = x + F(x)$).

### 3.2 Three-Domain Intra-Block Sieving (`TriSparseMBConv`)

SieveNet leaves the `160×160` input, stem, all 13 remaining blocks, and all inter-block residual channel dimensions completely unchanged, replacing only `B02, B03, B04, B06, B07` with materialized multi-domain sieving blocks ([src/sievenet/trisparse_model.py](src/sievenet/trisparse_model.py)):

```text
Input feature x ∈ R^{C × H × W}  (H = 40 for B02–B04; H = 20 for B06–B07)
  │
  ├──► [Identity Shortcut] ───────────────────────────────────────────────────────────┐
  │                                                                                   │
  ├──► [High-Freq Detail Branch: α_hi channels, full H × W (or RoI R × R in FS)]      │
  │      PW_1x1(C → C_hi) → BN → ReLU6 → DW_k×k(C_hi) → BN → ReLU6 → PW_1x1(C_hi → C) │
  │                                                                    │              │
  └──► [Low-Freq Structure Branch: (1−α_hi) channels, 1/4 spatial MACs]│              │
         AvgPool_2×2 → (H/2 × W/2)                                     ▼              ▼
         → PW_1x1(C → C_lo) → BN → ReLU6 → DW_k×k(C_lo) → BN → ReLU6 → PW_1x1(C_lo → C)
         → NearestUpsample_2×2 × low_scale  ──► (+) ──► out_BN ──► (+) ──► Output y
```

1. **Channel Sieving (Materialized DCR2 Path 0)**: Inactive expansion channels in `B02, B04, B06, B07` are physically pruned from the checkpoint, reducing parameter count from `729,974` to **`716,760`** (zero runtime gather/scatter overhead).
2. **Frequency / Detail Sieving (`SieveNet-F`, $\alpha_{\text{hi}} = 0.25$)**:
   - **Data-Driven Initialization**: On 1,024 calibration images, each active expansion channel $a_c$ is ranked by its spatial high-frequency energy ratio:
     $$r_c = \frac{\left\|a_c - \operatorname{Upsample}_{2\times 2}\!\left(\operatorname{AvgPool}_{2\times 2}(a_c)\right)\right\|_2^2}{\|a_c\|_2^2}$$
   - Channels with the highest $r_c$ (top 25%) naturally encode sharp edges/textures and are assigned to the **full-resolution High-Freq branch**; the remaining 75% naturally encode smooth global structure and are routed to the **half-resolution Low-Freq branch**.
   - **Why it beats static resolution scaling (+2.11 pp)**: (a) High-frequency edges survive at full `40×40` / `20×20` resolution across the entire image; (b) running the existing `7×7` and `5×5` depthwise kernels on half-resolution feature maps cuts their MACs by **75%** while **doubling their effective receptive field** (equivalent to `14×14` / `10×10`), strengthening mid-level semantic context; (c) a lightweight per-channel scalar `low_scale` (`96` floats across all 5 blocks) re-balances branch magnitudes during end-to-end fine-tuning.

| Block | Resolution | Kernel | DCR2 Active Channels | `SieveNet-F` High-Freq (Full Res) | `SieveNet-F` Low-Freq (Half Res, 1/4 MACs) | Block MACs: DCR2 → `SieveNet-F` |
|---|---:|---:|---:|---:|---:|---:|
| `B02` | `40×40` | `7×7` | 64 | 16 @ `40×40` | 48 @ `20×20` | `8.294M → 3.629M` (−56.3%) |
| `B03` | `40×40` | `3×3` | 80 | 20 @ `40×40` | 60 @ `20×20` | `5.248M → 2.296M` (−56.3%) |
| `B04` | `40×40` | `5×5` | 56 | 14 @ `40×40` | 42 @ `20×20` | `5.107M → 2.234M` (−56.3%) |
| `B06` | `20×20` | `7×7` | 96 | 24 @ `20×20` | 72 @ `10×10` | `3.725M → 1.630M` (−56.3%) |
| `B07` | `20×20` | `5×5` | 96 | 24 @ `20×20` | 72 @ `10×10` | `2.803M → 1.226M` (−56.3%) |
| **Total (5 blocks)** | — | — | 392 | **98 (25%)** | **294 (75%)** | **`25.178M → 11.015M` (−56.3%)** |

3. **Spatial Sieving (`SieveNet-FS`, $\alpha_{\text{hi}} = 0.50$, `RoI = 28×28 / 14×14`)**:
   - Rather than hard-cropping the feature map (which permanently deletes outer context), `SieveNet-FS` runs the 50% low-frequency branch globally across the full `40×40` / `20×20` map and restricts ONLY the 50% high-frequency residual branch to a contiguous foreground window (`28×28` on `40×40`; `14×14` on `20×20`, 49% area), scatter-added back into the full-resolution residual canvas.
   - Foreground coordinates are predicted once at `B01` (`16×40×40 → 1×10×10`) by a 4,177-parameter multi-scale depthwise-separable `SemanticScorer` (`~0.58M MAC`), supervised purely by the network's **own `B17` Self-CAM** ($\mathcal{L} = \mathcal{L}_{\text{CE}} + 0.25\,\mathcal{L}_{\text{spatial-KL}}$, **zero external teacher, zero KD**).

### 3.3 Related Work & Attribution

The multi-resolution high/low-frequency feature decomposition builds upon **Octave Convolution** (*Chen et al., "Drop an Octave: Reducing Spatial Redundancy in Convolutional Neural Networks with Octave Convolution", ICCV 2019*) and **MCUNet / ProxylessNAS** (*Lin et al., NeurIPS 2020; Cai et al., ICLR 2019*). Unlike standard Octave Convolution—which splits both inputs and outputs of standard `3×3` layers into four cross-frequency paths (`H→H, H→L, L→H, L→L`)—SieveNet adapts dual-frequency decomposition specifically for MCU inverted residual bottlenecks (`MBConv`) without altering residual interfaces, introduces spatial high-frequency energy ranking ($r_c$) for post-training channel partitioning, and unifies it with DCR2 channel sieving and foreground residual spatial sieving.

---

## 4. Main ImageNet-1K Val50k Results & Comprehensive Comparisons

All entries below are evaluated on the **complete official ImageNet-1K validation set (50,000 images, single center crop)** under unified accounting:

| Model / Method | Sparsity Axis | Training Objective | Val50k Top-1 | Val50k Top-5 | MACs / Image | vs. IN2-160 | vs. DCR2-160 | Params | B02 INT8 Peak |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| MCUNet-in2 · RGB160 (`F0`) | None (Dense) | Pure CE (20 ep) | 61.028% | 83.326% | 67.287M | — | +16.6% | 729,392 | 325.0 KiB |
| DCR2 Path 0 · RGB160 | Channel | Channel-Sparse | 59.856% | 82.640% | 57.687M | −14.3% | — | 729,974 | 225.0 KiB |
| **`SieveNet-F`** (`octave25`) | **Channel + Freq** | **Pure CE (20 ep)** | **59.652%** | **82.226%** | **43.525M** | **−35.3%** | **−24.6%** | **716,760** | **75.0 KiB** |
| **`SieveNet-FS`** (`trisparse50_28`) | **Channel + Freq + Space** | **Pure CE + Self-CAM (20 ep)** | **58.868%** | **81.580%** | **42.405M** | **−37.0%** | **−26.5%** | **720,937** | **74.0 KiB** |
| `SRoI32 + GC` (Hard B02 Crop) | Space (Hard Crop) | CE + KD (15 ep) | 56.844% | 80.120% | 50.822M | −24.5% | −11.9% | 745,057 | 325.0 KiB |
| `B02 RoI32` (L2 Energy Crop) | Space (Hard Crop) | Pure CE (5 ep) | 56.186% | — | 50.232M | −25.3% | −12.9% | 729,392 | 325.0 KiB |
| MCUNet-in2 · RGB112 (`B1`) | Static Resize | Pure CE (20 ep) | 55.320% | 79.120% | 34.525M | −48.7% | −40.2% | 729,392 | 159.3 KiB |
| DCR2 Path 0 · RGB112 (`M0_RGB112`) | Channel + Resize | Pure CE (15 ep) | 55.310% | 79.076% | 29.821M | −55.7% | −48.3% | 729,974 | 110.3 KiB |
| `Haar112` + DCR2 Path 0 (`M0`) | Channel + Haar | Pure CE (15 ep) | 53.278% | 77.690% | 29.821M | −55.7% | −48.3% | 729,974 | 110.3 KiB |
| `LL80` + CAM `RGB80` (`C1`) | Two-Pass Crop | Pure CE (20 ep) | 51.888% | 76.318% | 36.044M | −46.4% | −37.5% | 729,393 | — |
| DCR2 Path 0 · RGB80 | Channel + Resize | CE + KD (15 ep) | 49.338% | 74.514% | 15.622M | −76.8% | −72.9% | 729,974 | 56.3 KiB |
| MCUNet-in2 · Native `LL80` (`F1`) | Input Wavelet | Pure CE (20 ep) | 48.262% | 73.320% | 18.022M | −73.2% | −68.8% | 729,392 | 81.3 KiB |

**Pareto Dominance Summary**:
- **`SieveNet-F` vs. DCR2-160**: **−0.204 pp** Top-1 for **−24.6% MACs**, **−13,214 params**, and **−66.7% B02 peak SRAM**.
- **`SieveNet-F` vs. Static Scaling**: At `43.525M MACs`, linear interpolation between `DCR2-112` (`55.310%` @ `29.821M`) and `DCR2-160` (`59.856%` @ `57.687M`) yields `57.546%`; `SieveNet-F` achieves **`59.652%` (+2.11 pp)**.
- **`SieveNet-F` vs. Hard-Cropped `SRoI32 + GC`**: **+2.808 pp** higher Top-1 with **−7.30M fewer MACs**, **−28.3K fewer params**, **−76.9% lower B02 peak SRAM**, and **zero KD**.
- **`SieveNet-F` vs. `SieveNet-FS`**: Keeping 25% high-frequency channels across the full spatial map (`SieveNet-F`) outperforms restricting 50% high-frequency channels to a single `28×28` rectangle (`SieveNet-FS`) by **+0.784 pp** while eliminating the spatial scorer altogether—demonstrating that full-field sparse high-frequency channels handle off-center and multi-object scenes better than single-box cropping.

---

## 5. Ablations, Zero-Training Analysis & Training Convergence

### 5.1 Architectural Presets & Preflight Hardware Audit

All five presets were verified via `python -B src/sievenet/train_trisparse.py --mode all_preflight` for exact Conv/Linear MACs, parameter counts, compact INT8 B02 peak buffer size, and full finite gradient propagation:

| Preset | High-Freq Fraction | RoI (`40×40` / `20×20`) | Exact MACs | vs. DCR2 / IN2 | Params | B02 INT8 Peak | Status |
|---|---:|---|---:|---|---:|---:|---|
| `octave50` | 50% | Full (`40` / `20`) | 48.246M | −16.4% / −28.3% | 716,760 | 125.0 KiB | Preflight passed |
| **`octave25` (`SieveNet-F`)** | **25%** | **Full (`40` / `20`)** | **43.525M** | **−24.6% / −35.3%** | **716,760** | **75.0 KiB** | **Trained (59.652%)** |
| `ssr28` | 100% | `28×28` / `14×14` | 45.426M | −21.3% / −32.5% | 720,841 | 123.0 KiB | Preflight passed |
| **`trisparse50_28` (`SieveNet-FS`)** | **50%** | **`28×28` / `14×14`** | **42.405M** | **−26.5% / −37.0%** | **720,937** | **74.0 KiB** | **Trained (58.868%)** |
| `trisparse25_28` | 25% | `28×28` / `14×14` | 40.894M | −29.1% / −39.2% | 720,937 | **62.5 KiB** *(≤64 KB)* | Preflight passed |

### 5.2 Zero-Training Probe (5,000 Stratified Val Images, All 1,000 Classes)

Evaluating pretrained `dcr2-weights.pt` directly with half-resolution low-frequency paths *without* fine-tuning ([probe_zero_train/summary.json](results/sievenet_20261228/probe_zero_train/summary.json)) drops Top-1 from `59.74%` to `30.22%` (`octave25`) and `21.16%` (`trisparse50_28`) due to kernel-scale shift (`7×7` / `5×5` DWConv applied to 2× downsampled maps) and uncalibrated BN statistics. End-to-end 20-epoch pure-CE adaptation completely recovers this gap (**`30.22% → 59.652%`**, +29.43 pp; **`21.16% → 58.868%`**, +37.71 pp). In the zero-training SSR probe, the learned `SemanticScorer` also outperformed static center cropping (`37.42%` vs. `35.50%` at `RoI28`, **+1.92 pp**).

### 5.3 Training Protocol & Convergence Trajectory

- **Dataset & Preprocessing**: Full ImageNet-1K (`1,281,167` train images padded to `1,281,280` = `5,005` batches of `256` per epoch; `100,100` total optimizer updates). Deterministic per-image-per-epoch SHA-256-seeded `RandomResizedCrop(160, bicubic)` + `RandomHorizontalFlip`; validation uses `Resize(182, bicubic)` + `CenterCrop(160)` and zero-float `[-1, 1]` normalization (`2x - 1`).
- **Optimization**: `SGD` (`momentum=0.9`, `weight_decay=4e-5`), 1-epoch linear warmup to `lr=0.02`, cosine decay to `1e-4`, `seed=2026`. Hardware: single Quadro RTX 8000 (48 GB), ~26 min/epoch (~8.8 h per 20-epoch run).

| Model | Epoch 1 CE | Epoch 5 CE | Epoch 10 CE | Epoch 15 CE | Epoch 20 CE | Final Self-CAM KL | Final Val50k Top-1 / Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`SieveNet-F`** | 2.3333 | 2.3180 | 2.1807 | 2.0292 | **1.9412** | — | **59.652% / 82.226%** |
| **`SieveNet-FS`** | 2.4347 | 2.3673 | 2.2271 | 2.0751 | **1.9853** | 0.1832 | **58.868% / 81.580%** |

Full per-epoch trajectories are archived in [sievenet_f/history.json](results/sievenet_20261228/sievenet_f/history.json) and [sievenet_fs/history.json](results/sievenet_20261228/sievenet_fs/history.json).

---

## 6. MCU Hardware Compatibility & Peak SRAM Analysis

`SieveNet-F` is explicitly designed for zero-friction deployment on **TensorFlow Lite for Microcontrollers (TFLM) + ESP-NN / CMSIS-NN**:

- **100% Static, Standard Operators**: Uses only `AVG_POOL_2D`, `CONV_2D`, `DEPTHWISE_CONV_2D`, `RESIZE_NEAREST_NEIGHBOR`, `ADD`, and `MEAN`—no custom sparse kernels, no scatter/gather, no dynamic shapes, and zero-float `-128` INT8 input quantization (`[-1, 1]`).
- **Peak Activation Buffer Reduction**: In `B02` (`16×40×40`), the high-frequency (`16` ch @ `40×40`) and low-frequency (`48` ch @ `20×20`) branches can execute sequentially reusing the same intermediate scratch arena:
  $$\text{Peak}_{\text{B02}} = \underbrace{16 \times 40^2}_{25.0\,\text{KiB residual}} + \max\!\Big(\underbrace{2 \times 16 \times 40^2}_{50.0\,\text{KiB high}},\; \underbrace{2 \times 48 \times 20^2}_{37.5\,\text{KiB low}}\Big) = \mathbf{75.0\,\text{KiB}}$$
  Compared to MCUNet-in2 (`325.0 KiB`) and DCR2-160 (`225.0 KiB`), this cuts peak B02 activation memory by **−76.9%** and **−66.7%**, bringing the hottest high-resolution bottleneck close to the **64 KB L1 data cache** of ESP32-S3 and well inside **128 KB internal SRAM** budgets of STM32H7-class MCUs. *(Note: actual on-board INT8 accuracy, TFLM arena size including operator scratch, and real millisecond latency remain to be measured in the hardware deployment stage.)*

---

## 7. Repository Layout & Exact Reproduction

```text
SieveNet/
├── README.md
├── requirements.txt
├── src/sievenet/
│   ├── trisparse_model.py        # SieveNet-F / SieveNet-FS blocks, Self-CAM, exact MAC & B02 peak profiler
│   ├── probe_trisparse.py        # Channel HF energy ratio (r_c) calibration & 5,000-image zero-training probe
│   ├── train_trisparse.py        # Pure-CE 20-epoch ImageNet-1K trainer (resumable) & official Val50k evaluator
│   └── run_radar.py              # 21-signal Detail (D) vs Spatial (S) block benchmark & PIL visual renderer
├── results/sievenet_20261228/
│   ├── README.md                 # Detailed Chinese technical report & reproduction notes
│   ├── sievenet_f/               # SieveNet-F official Val50k summary.json & 20-epoch history.json
│   ├── sievenet_fs/              # SieveNet-FS official Val50k summary.json & 20-epoch history.json
│   ├── probe_zero_train/         # 13-config zero-training probe summary.json
│   └── detail_spatial_radar/     # 21-signal radar REPORT.md, summary.json, fig1 & fig2 PNG boards
└── weights/
    └── mcunet-256kb-1mb_imagenet.json  # Base MCUNet-in2 ProxylessNAS architecture config
```

### Reproduction Commands

```bash
# 1. Verify exact MACs, parameter counts, B02 INT8 peak, and gradient flow across all 5 presets
python -B src/sievenet/train_trisparse.py --mode all_preflight

# 2. Run the 5,000-image zero-training probe
python -B src/sievenet/probe_trisparse.py

# 3. Train SieveNet-F (20 epochs, pure CE, zero KD) and evaluate complete official Val50k
python -B src/sievenet/train_trisparse.py --mode octave25 --epochs 20 --workers 6

# 4. Train SieveNet-FS (20 epochs, pure CE + Self-CAM) and evaluate complete official Val50k
python -B src/sievenet/train_trisparse.py --mode trisparse50_28 --epochs 20 --workers 6
```

---

## 8. Checkpoint Provenance, Limitations & Future Work

### Checkpoint SHA-256 Provenance (Stored Locally, Excluded from Git)

- **`SieveNet-F`** (`octave25_pureCE_e20/final.pt`, 3.07 MB):
  `ee423d9837ba2e794ce13f749a7b654217c9fcafed10fe8386ab8cfa6f893393`
- **`SieveNet-FS`** (`trisparse50_28_pureCE_e20/final.pt`, 3.10 MB):
  `3dab6bc3856bb061758af44072883363c9ef7aa3b0b25a86dcd4fc2c8ef6b593`

### Current Scope & Limitations

- All reported ImageNet-1K Val50k accuracies for `SieveNet-F` and `SieveNet-FS` are **FP32** with a single fixed seed (`2026`).
- Full-integer **INT8 PTQ** accuracy verification and **on-board ESP32-S3 / STM32H743 latency & arena benchmarking** are pending hardware deployment.
- Reported MACs count Conv2d and Linear multiply-accumulates; pooling, upsampling, and runtime memory copy overhead are excluded and will be captured in end-to-end device wall-clock measurements.

### Roadmap (Toward Publication)

1. **ESP32-S3 Hardware-in-the-Loop Verification**: Export `SieveNet-F` via `PyTorch → ONNX → onnx2tf → INT8 TFLite` and benchmark real latency and PSRAM arena directly against `MCUNet-in2` (`1,075 ms / 529 KB`) and `DCR2-160` (`782 ms / 467 KB`).
2. **Sample-Adaptive Dynamic High-Frequency Bypass**: Leverage the class-level high-frequency stratification uncovered in Section 2 to dynamically skip the 25% high-frequency branch on low-detail inputs (targeting `~38.8M` average MACs).
3. **Hardware-Aware Per-Layer Frequency Allocation**: Replace the uniform 25% split across `B02–B07` with differentiable per-channel frequency gating optimized jointly for ImageNet accuracy and measured MCU latency/SRAM across `B02–B12`.
