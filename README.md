# SieveNet: Multi-Domain Feature Sieving Network for TinyML

**SieveNet** is a hardware-friendly, pure-Cross-Entropy (zero knowledge distillation) architecture built on MCUNet-in2 / DCR2 for ImageNet-1K inference on resource-constrained MCUs (e.g., STM32H743, ESP32-S3).

Instead of distorting or cropping the input image (which repeatedly underperformed uniform resolution scaling on ImageNet-1K), **SieveNet** keeps the full `160×160` RGB input and all residual interfaces intact, and sieves out redundancy **inside the five highest-cost inverted residual blocks** (`B02, B03, B04` at `40×40` and `B06, B07` at `20×20`) across three domains:

1. **Channel Sieving**: Physically prunes inactive expansion channels from DCR2 Path 0 (`729,974 → 716,760` params).
2. **Frequency / Detail Sieving (`SieveNet-F`)**: Ranks active expansion channels by spatial high-frequency energy ratio $r_c = \|a_c - \text{Upsample}(\text{AvgPool}_{2\times 2}(a_c))\|_2^2 / \|a_c\|_2^2$. The top **25%** high-frequency channels remain at full spatial resolution (`40×40` / `20×20`) to preserve fine edges and textures, while the bottom **75%** low-frequency channels run at half resolution (`20×20` / `10×10`) via `AvgPool(2×2) → MBConv → NearestUpsample(2×2)` at **1/4 spatial MACs** (while doubling effective receptive field). Uses 100% standard static TFLM + ESP-NN operators with zero dynamic routing overhead.
3. **Spatial Sieving (`SieveNet-FS`)**: Optionally restricts the high-frequency residual branch to a contiguous foreground window (`28×28` / `14×14`) predicted by a 4K-parameter `B01` spatial scorer trained with self-supervised `B17 Self-CAM` (zero external teacher), while the low-frequency half-resolution branch preserves global context everywhere.

> **Attribution**: The multi-resolution high/low-frequency channel decomposition draws from Octave Convolution (Chen et al., ICCV 2019), adapted here to MCU inverted residual blocks (MBConv) without breaking residual interfaces, initialized via per-channel high-frequency energy ranking, and unified with channel and spatial sieving.

---

## Official ImageNet-1K Val50k Results (50,000 Images, Pure CE, No KD)

All SieveNet models are trained on full ImageNet-1K (1,281,167 images), 20 epochs, batch 256, seed 2026, SGD (`0.02 → 1e-4` cosine, 1-epoch warmup), `[-1, 1]` normalization, **pure Cross-Entropy loss (zero teacher / zero KD)**.

| Model | Sieving Domains | Objective | Val50k Top-1 | Val50k Top-5 | MACs / Image (vs IN2 / DCR2) | Params | B02 INT8 Peak |
|---|---|---|---:|---:|---:|---:|---:|
| MCUNet-in2 · RGB160 (F0) | None (Dense) | Pure CE | 61.028% | 83.326% | 67.287M (base) | 729,392 | 325.0 KiB |
| DCR2 Path 0 · RGB160 | Channel | Channel-Sparse | 59.856% | 82.640% | 57.687M (−14.3% vs IN2) | 729,974 | 225.0 KiB |
| **`SieveNet-F`** (`octave25`) | **Channel + Frequency** | **Pure CE** | **59.652%** | **82.226%** | **43.525M (−35.3% / −24.6%)** | **716,760** | **75.0 KiB (−66.7%)** |
| **`SieveNet-FS`** (`trisparse50_28`) | **Channel + Frequency + Spatial** | **Pure CE** | **58.868%** | **81.580%** | **42.405M (−37.0% / −26.5%)** | **720,937** | **74.0 KiB (−67.1%)** |
| DCR2 Path 0 · RGB112 | Static Resize | Pure CE | 55.310% | 79.076% | 29.821M (−55.7% vs IN2) | 729,974 | 110.3 KiB |

- **`SieveNet-F`** matches `DCR2-160` within **−0.204 pp** while cutting **−24.6% MACs**, reducing parameters, slashing B02 peak INT8 activation by **−66.7%** (`225 KiB → 75.0 KiB`), and outperforming the static resolution scaling frontier (`57.55%` interpolated at `43.53M MAC`) by **+2.11 pp**.
- **`SieveNet-FS`** achieves **58.868%** at **42.405M MAC** and **74.0 KiB** peak activation (**+1.51 pp** above static scaling).

---

## Detail vs. Spatial Block Diagnostic Radar

![SieveNet Detail vs Spatial Signal Radar](results/sievenet_20261228/detail_spatial_radar/fig1_radar_comparison.png)

Full 21-signal benchmark and 12-image side-by-side diagnostic visualizations are in [results/sievenet_20261228/detail_spatial_radar/REPORT.md](results/sievenet_20261228/detail_spatial_radar/REPORT.md).

---

## Repository Layout

```text
SieveNet/
├── README.md
├── requirements.txt
├── src/sievenet/
│   ├── trisparse_model.py        # SieveNet-F / SieveNet-FS architecture & exact MAC/SRAM profiler
│   ├── probe_trisparse.py        # Channel high-frequency energy ranking & zero-training probe
│   ├── train_trisparse.py        # Pure-CE full ImageNet-1K trainer & official Val50k evaluator
│   └── run_radar.py              # 21-signal Detail vs Spatial block diagnostic radar
├── results/sievenet_20261228/
│   ├── README.md                 # Detailed Chinese report & checkpoint SHA-256 hashes
│   ├── sievenet_f/               # SieveNet-F Val50k summary.json & 20-epoch history.json
│   ├── sievenet_fs/              # SieveNet-FS Val50k summary.json & 20-epoch history.json
│   ├── probe_zero_train/         # 5,000-image zero-training ablation summary
│   └── detail_spatial_radar/     # Radar report, summary.json, and diagnostic figures
└── weights/
    └── mcunet-256kb-1mb_imagenet.json  # Base MCUNet-in2 architecture definition
```

## Quick Start

```bash
# Verify exact MACs, parameter counts, B02 peak SRAM, and gradient flow across all 5 presets
python -B src/sievenet/train_trisparse.py --mode all_preflight

# Train SieveNet-F (20 epochs, pure CE, full ImageNet-1K)
python -B src/sievenet/train_trisparse.py --mode octave25 --epochs 20 --workers 6

# Train SieveNet-FS (20 epochs, pure CE + Self-CAM, full ImageNet-1K)
python -B src/sievenet/train_trisparse.py --mode trisparse50_28 --epochs 20 --workers 6
```

## Checkpoints (SHA-256 Provenance, Stored Locally)

- **`SieveNet-F`** (`final.pt`): `ee423d9837ba2e794ce13f749a7b654217c9fcafed10fe8386ab8cfa6f893393`
- **`SieveNet-FS`** (`final.pt`): `3dab6bc3856bb061758af44072883363c9ef7aa3b0b25a86dcd4fc2c8ef6b593`
