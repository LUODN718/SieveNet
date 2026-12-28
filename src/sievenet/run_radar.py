"""Dual-truth signal radar & visual diagnostic board for Detail blocks (D) vs Spatial blocks (S).

Evaluates 17 low-cost candidate block-scoring signals on the exact 960-image benchmark
(576 discovery / 384 held-out / 301 LL-error focus images) against:
  - D[i, 25]: Ground-truth margin gain from restoring high-freq (LH/HL/HH) to each 32x32 block over LL
  - S[i, 25]: Ground-truth margin drop from occluding each 32x32 RGB block

Also runs a real end-to-end composite rescue check on the 384 held-out & 301 focus images
(restoring Top-5 / Top-8 predicted blocks onto LL and evaluating F0) and renders crisp PIL
diagnostic figures (radar comparison chart + 12-image side-by-side case study board).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time
import types

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DCR2_DIR = REPO / "experiments" / "haar_dcr2_112"
# Avoid Anaconda site-packages/scripts shadowing upstream/scripts
_up_scripts = types.ModuleType("scripts")
_up_scripts.__path__ = [str(DCR2_DIR / "dependencies" / "upstream" / "scripts")]
sys.modules["scripts"] = _up_scripts

sys.path.insert(0, str(REPO / "experiments" / "detail_spatial_full_20261121"))
sys.path.insert(0, str(REPO / "experiments" / "rgb160_importance"))
sys.path.insert(0, str(REPO / "experiments" / "sroi_gc_20261225"))
sys.path.insert(0, str(DCR2_DIR))

from analyze import ReadOnlyVal
import full_common as fc
import full_data_local as fd
import integration as dcr2_int
from sroi_model import SemanticScorer

IMP_OUT = REPO / "experiments" / "rgb160_importance" / "output"
F0_CKPT = fc.OUTPUT / "runs" / "F0_rgb160" / "final.pt"
F1_CKPT = fc.OUTPUT / "runs" / "F1_ll80" / "final.pt"
DCR2_RGB80_CKPT = REPO / "experiments" / "dcr2_progressive_20261226" / "output" / "dcr2_rgb80_path0_kd_e15" / "final.pt"
SCORER_V2_CKPT = REPO / "experiments" / "sroi_gc_20261225" / "output" / "stage0_probe" / "scorer_stage0.pt"
LABELS_JSON = Path(r"C:\Users\lixianfeng\.gemini\antigravity\brain\0cda7b57-09f1-42d2-9674-66ee44d79163\scratch\esp32s3-ref\desktop_ui\imagenet_labels.json")
CLASSES_JSON = REPO.parent / "runs" / "detail_spatial_full_20261121" / "data" / "classes.json"

OUT_DIR = HERE / "output"
BLOCKS = [f"r{r}c{c}" for r in range(1, 6) for c in range(1, 6)]


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_mcunet(ckpt_path: Path, kind: str) -> torch.nn.Module:
    m = fc.make_model({"kind": kind}).cuda().eval()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"]
    m.load_state_dict(state, strict=True)
    return m


def load_dcr2_rgb80() -> torch.nn.Module:
    m = dcr2_int.make_model("cuda").eval()
    state = torch.load(DCR2_RGB80_CKPT, map_location="cpu", weights_only=True)["model"]
    m.load_state_dict(state, strict=True)
    return m


def load_scorer_v2() -> SemanticScorer:
    sc = SemanticScorer(in_channels=16).cuda().eval()
    state = torch.load(SCORER_V2_CKPT, map_location="cpu", weights_only=True)["scorer"]
    sc.load_state_dict(state, strict=True)
    return sc


def haar_forward_inv_components(raw: torch.Tensor):
    """Return LL (scaled 0..1), LH, HL, HH matching full_common.haar, plus inverse reconstructor."""
    ll, lh, hl, hh = fc.haar(raw)
    return ll, lh, hl, hh


def inverse_haar(ll: torch.Tensor, lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor) -> torch.Tensor:
    # Exact inverse of orthogonal 2x2 Haar (where forward uses 0.5*(a+b+c+d) etc.)
    a = 0.5 * (ll + lh + hl + hh)
    b = 0.5 * (ll + lh - hl - hh)
    c = 0.5 * (ll - lh + hl - hh)
    d = 0.5 * (ll - lh - hl + hh)
    B, C, H, W = ll.shape
    out = torch.empty((B, C, H * 2, W * 2), device=ll.device, dtype=ll.dtype)
    out[:, :, 0::2, 0::2] = a
    out[:, :, 0::2, 1::2] = b
    out[:, :, 1::2, 0::2] = c
    out[:, :, 1::2, 1::2] = d
    return out


@torch.inference_mode()
def extract_backbone_feat_and_logits(backbone: torch.nn.Module, x_norm: torch.Tensor, return_b02: bool = False):
    x = backbone.first_conv(x_norm)
    b02 = None
    for idx, blk in enumerate(backbone.blocks):
        x = blk(x)
        if idx == 2 and return_b02:
            b02 = x
    if backbone.feature_mix_layer is not None:
        x = backbone.feature_mix_layer(x)
    logits = backbone.classifier(x.mean(dim=(2, 3)))
    if return_b02:
        return x, logits, b02
    return x, logits


@torch.inference_mode()
def extract_dcr2_feat_and_logits(dcr2_net: torch.nn.Module, x_norm: torch.Tensor):
    dcr2_net.block.forced = 0
    try:
        m = dcr2_net.net
        x = m.first_conv(x_norm)
        for i, b in enumerate(m.blocks):
            if i in dcr2_net.indices and i != 2:
                b.full = False
                b.reference = False
                b.external_choice = dcr2_net.block.last["choice"]
                b.external_scores = dcr2_net.block.last["scores"]
                b.forced = dcr2_net.block.last["mask"]
            x = b(x)
        if m.feature_mix_layer is not None:
            x = m.feature_mix_layer(x)
        logits = m.classifier(x.mean(dim=(2, 3)))
        return x, logits
    finally:
        dcr2_net.block.forced = None


def cam_signals_5x5(feat: torch.Tensor, logits: torch.Tensor, cls_weight: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compute CAM-based 5x5 spatial maps from feature map (B,C,H,W) and classifier weight (1000,C)."""
    top5 = logits.topk(5, dim=1).indices  # (B, 5)
    w5 = cls_weight[top5]  # (B, 5, C)
    # raw linear activation per class: (B, 5, H, W)
    cams5 = torch.einsum("bkc,bchw->bkhw", w5, feat)
    cams5_up = F.interpolate(cams5, size=(5, 5), mode="bilinear", align_corners=False)

    cam_top1 = cams5_up[:, 0].relu()
    cam_top2 = cams5_up[:, 1].relu()
    cam_diff12 = (cams5_up[:, 0] - cams5_up[:, 1]).abs()
    cam_pos12 = cam_top1 + cam_top2
    cam_top5_std = cams5_up.std(dim=1)
    act_l2 = F.interpolate(feat.float().square().sum(1, keepdim=True).sqrt(), size=(5, 5), mode="bilinear", align_corners=False)[:, 0]

    return dict(
        act_l2=act_l2,
        cam_top1=cam_top1,
        cam_diff12=cam_diff12,
        cam_pos12=cam_pos12,
        cam_top5_std=cam_top5_std,
    )


def norm01_batch(m: np.ndarray) -> np.ndarray:
    """Normalize each (25,) row to [0, 1] safely."""
    lo = m.min(axis=1, keepdims=True)
    hi = m.max(axis=1, keepdims=True)
    return (m - lo) / np.maximum(hi - lo, 1e-8)


def spearman_vec(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.linalg.norm(ra) * np.linalg.norm(rb)
    return float(np.dot(ra, rb) / denom) if denom > 1e-12 else 0.0


def evaluate_signal(pred_scores: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> dict:
    P = pred_scores[mask]
    T = truth[mask]
    n = len(P)
    sp = np.array([spearman_vec(P[i], T[i]) for i in range(n)])
    ov5 = []
    cap5_num = cap5_den = 0.0
    cap8_num = cap8_den = 0.0
    for i in range(n):
        t_order = np.argsort(T[i])[::-1]
        p_order = np.argsort(P[i])[::-1]
        ov5.append(len(set(p_order[:5]) & set(t_order[:5])) / 5.0 * 100.0)
        t_pos = np.maximum(T[i], 0.0)
        cap5_num += float(T[i, p_order[:5]].sum())
        cap5_den += float(t_pos[t_order[:5]].sum())
        cap8_num += float(T[i, p_order[:8]].sum())
        cap8_den += float(t_pos[t_order[:8]].sum())
    return dict(
        n=int(n),
        spearman_mean=float(sp.mean()),
        spearman_sd=float(sp.std()),
        top5_overlap_pct=float(np.mean(ov5)),
        top5_captured_gain_pct=float(cap5_num / max(cap5_den, 1e-8) * 100.0),
        top8_captured_gain_pct=float(cap8_num / max(cap8_den, 1e-8) * 100.0),
    )


def get_font(size: int):
    for name in ["arial.ttf", "consola.ttf", "msyh.ttc", "seguiemj.ttf", "DejaVuSans.ttf"]:
        p = Path("C:/Windows/Fonts") / name
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:
                pass
    return ImageFont.load_default()


def heatmap_overlay(rgb_uint8: np.ndarray, grid5: np.ndarray, top_color: tuple[int, int, int], k: int = 5) -> Image.Image:
    """Render 160x160 RGB image with 5x5 warm heatmap tint and outlined Top-k blocks."""
    g = grid5.reshape(5, 5).astype(np.float32)
    g_pos = np.maximum(g, 0.0)
    denom = float(g_pos.max()) if float(g_pos.max()) > 1e-8 else 1.0
    gn = g_pos / denom  # [0, 1]

    # Upsample 5x5 to 160x160 blockwise
    up = np.repeat(np.repeat(gn, 32, axis=0), 32, axis=1)  # (160, 160)
    # Warm red-orange overlay
    tint = np.zeros_like(rgb_uint8, dtype=np.float32)
    tint[:, :, 0] = 255.0
    tint[:, :, 1] = (1.0 - up) * 140.0
    tint[:, :, 2] = 20.0
    alpha = (0.12 + 0.55 * up)[:, :, None]
    blended = np.clip(rgb_uint8.astype(np.float32) * (1.0 - alpha) + tint * alpha, 0, 255).astype(np.uint8)
    img = Image.fromarray(blended)
    draw = ImageDraw.Draw(img)

    # Subtle 5x5 grid
    for step in range(32, 160, 32):
        draw.line([(step, 0), (step, 159)], fill=(210, 210, 210), width=1)
        draw.line([(0, step), (159, step)], fill=(210, 210, 210), width=1)

    # Highlight Top-k blocks with rank numbers
    order = np.argsort(grid5)[::-1][:k]
    font_s = get_font(12)
    for rank, idx in enumerate(order, 1):
        r, c = divmod(int(idx), 5)
        x0, y0 = c * 32 + 1, r * 32 + 1
        x1, y1 = x0 + 29, y0 + 29
        draw.rectangle([x0, y0, x1, y1], outline=top_color, width=2)
        draw.rectangle([x0 + 1, y0 + 1, x0 + 13, y0 + 14], fill=(15, 15, 15))
        draw.text((x0 + 3, y0 + 1), str(rank), fill=top_color, font=font_s)
    return img


def render_bar_chart(results: dict, out_path: Path):
    """Render side-by-side horizontal bar chart (Detail D vs Spatial S Top-5 Captured Gain %)."""
    names = list(results.keys())
    # Sort by average of D_focus and S_heldout captured gain
    names.sort(key=lambda k: -(results[k]["D_all"]["top5_captured_gain_pct"] + results[k]["S_all"]["top5_captured_gain_pct"]))

    row_h = 34
    left_w = 240
    bar_w = 340
    gap = 70
    top_h = 85
    bot_h = 40
    W = left_w + bar_w * 2 + gap + 60
    H = top_h + len(names) * row_h + bot_h

    canvas = Image.new("RGB", (W, H), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    f_title = get_font(20)
    f_sub = get_font(14)
    f_lbl = get_font(13)

    draw.text((20, 16), "Detail Blocks (D) vs Spatial Blocks (S) — Signal Radar (960 Images, Top-5 Captured Gain %)", fill=(240, 244, 248), font=f_title)
    draw.text((left_w, 52), "Detail Truth D (HF restore gain, % of Oracle Top-5)", fill=(86, 204, 242), font=f_sub)
    draw.text((left_w + bar_w + gap, 52), "Spatial Truth S (RGB occlusion drop, % of Oracle Top-5)", fill=(242, 201, 76), font=f_sub)

    for i, name in enumerate(names):
        y = top_h + i * row_h
        is_oracle = name.startswith("oracle_")
        lbl_col = (180, 185, 195) if is_oracle else (235, 238, 242)
        draw.text((16, y + 6), name, fill=lbl_col, font=f_lbl)

        d_val = results[name]["D_all"]["top5_captured_gain_pct"]
        d_sp = results[name]["D_all"]["spearman_mean"]
        s_val = results[name]["S_all"]["top5_captured_gain_pct"]
        s_sp = results[name]["S_all"]["spearman_mean"]

        # Background rails
        draw.rectangle([left_w, y + 5, left_w + bar_w, y + 25], fill=(34, 38, 48))
        draw.rectangle([left_w + bar_w + gap, y + 5, left_w + bar_w * 2 + gap, y + 25], fill=(34, 38, 48))

        # Bars (scale 0..100%)
        dw = int(max(0.0, min(100.0, d_val)) / 100.0 * bar_w)
        sw = int(max(0.0, min(100.0, s_val)) / 100.0 * bar_w)
        d_col = (110, 130, 155) if is_oracle else (56, 189, 248)
        s_col = (150, 135, 95) if is_oracle else (250, 204, 21)
        draw.rectangle([left_w, y + 5, left_w + dw, y + 25], fill=d_col)
        draw.rectangle([left_w + bar_w + gap, y + 5, left_w + bar_w + gap + sw, y + 25], fill=s_col)

        draw.text((left_w + 6, y + 7), f"{d_val:5.1f}%  (rho={d_sp:+.3f})", fill=(15, 18, 24) if dw > 140 else (230, 235, 240), font=f_lbl)
        draw.text((left_w + bar_w + gap + 6, y + 7), f"{s_val:5.1f}%  (rho={s_sp:+.3f})", fill=(15, 18, 24) if sw > 140 else (230, 235, 240), font=f_lbl)

    canvas.save(out_path)


def render_case_studies(
    raw_imgs: np.ndarray,
    meta: list[dict],
    D: np.ndarray,
    S: np.ndarray,
    best_d_name: str,
    best_d_scores: np.ndarray,
    best_s_name: str,
    best_s_scores: np.ndarray,
    haar_scores: np.ndarray,
    labels_map: list[str],
    out_path: Path,
):
    """Render 12 representative cases: 6 detail-hungry focus images + 6 spatial-strong/detail-tolerant images."""
    # Pick 6 focus images (rgb_correct=1, ll_correct=0) with highest D max from distinct classes
    focus_idx = [i for i, m in enumerate(meta) if m["focus"]]
    focus_idx.sort(key=lambda i: -D[i].max())
    chosen_detail, seen_c = [], set()
    for i in focus_idx:
        if meta[i]["wnid"] not in seen_c:
            chosen_detail.append(i)
            seen_c.add(meta[i]["wnid"])
        if len(chosen_detail) == 6:
            break

    # Pick 6 images with high S max but low/negative HL+LH (spatial-strong, detail-tolerant)
    spatial_idx = [i for i, m in enumerate(meta) if m["rgb_correct"] and (m["hl"] + m["lh"]) < 1.0]
    spatial_idx.sort(key=lambda i: -S[i].max())
    chosen_spatial, seen_c2 = [], set()
    for i in spatial_idx:
        if meta[i]["wnid"] not in seen_c2:
            chosen_spatial.append(i)
            seen_c2.add(meta[i]["wnid"])
        if len(chosen_spatial) == 6:
            break

    chosen = [("DETAIL-HUNGRY", i) for i in chosen_detail] + [("SPATIAL-ONLY", i) for i in chosen_spatial]
    cols = ["Original RGB160", "Truth Detail (D)", "Truth Spatial (S)", f"Best D: {best_d_name}", f"Best S: {best_s_name}", "Old Haar Energy"]
    cell = 160
    pad = 10
    lbl_w = 185
    head_h = 56
    W = lbl_w + len(cols) * (cell + pad) + pad
    H = head_h + len(chosen) * (cell + pad) + pad

    canvas = Image.new("RGB", (W, H), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    f_head = get_font(14)
    f_row = get_font(12)

    for c_idx, title in enumerate(cols):
        x = lbl_w + c_idx * (cell + pad)
        draw.text((x + 4, 18), title, fill=(235, 240, 245), font=f_head)

    for r_idx, (group, idx) in enumerate(chosen):
        y = head_h + r_idx * (cell + pad)
        m = meta[idx]
        cname = labels_map[m["target"]] if m["target"] < len(labels_map) else m["wnid"]
        gcol = (86, 204, 242) if group == "DETAIL-HUNGRY" else (250, 204, 21)
        draw.text((10, y + 10), f"[{group}]", fill=gcol, font=f_row)
        draw.text((10, y + 30), cname[:24], fill=(240, 242, 245), font=f_row)
        draw.text((10, y + 50), f"val_id={m['val_id']}", fill=(160, 168, 180), font=f_row)
        draw.text((10, y + 70), f"HL={m['hl']:+.2f} LH={m['lh']:+.2f}", fill=(160, 168, 180), font=f_row)
        draw.text((10, y + 90), f"maxD={D[idx].max():+.2f}", fill=(86, 204, 242), font=f_row)
        draw.text((10, y + 110), f"maxS={S[idx].max():+.2f}", fill=(250, 204, 21), font=f_row)

        rgb = raw_imgs[idx]
        imgs = [
            Image.fromarray(rgb),
            heatmap_overlay(rgb, D[idx], (0, 230, 255), k=5),
            heatmap_overlay(rgb, S[idx], (255, 220, 0), k=5),
            heatmap_overlay(rgb, best_d_scores[idx], (0, 230, 255), k=5),
            heatmap_overlay(rgb, best_s_scores[idx], (255, 220, 0), k=5),
            heatmap_overlay(rgb, haar_scores[idx], (255, 110, 110), k=5),
        ]
        for c_idx, im in enumerate(imgs):
            canvas.paste(im, (lbl_w + c_idx * (cell + pad), y))

    canvas.save(out_path)


@torch.inference_mode()
def evaluate_real_block_restoration(
    f0_model: torch.nn.Module,
    raw_tensors: torch.Tensor,
    targets: np.ndarray,
    signals_to_test: dict[str, np.ndarray],
    mask: np.ndarray,
    ks=(5, 8),
) -> list[dict]:
    """Actually restore LH+HL (and LH+HL+HH) on Top-k blocks over LL and measure real F0 Top-1 accuracy."""
    idxs = np.where(mask)[0]
    raw_sub = raw_tensors[idxs].cuda()
    y_sub = targets[idxs]
    ll, lh, hl, hh = fc.haar(raw_sub)
    zeros = torch.zeros_like(ll)

    # LL-only baseline & full RGB baseline
    def eval_imgs(imgs: torch.Tensor) -> float:
        preds = []
        for chunk in imgs.split(64):
            preds.append(f0_model(chunk).argmax(1).cpu().numpy())
        return float((np.concatenate(preds) == y_sub).mean() * 100.0)

    ll_only_acc = eval_imgs(inverse_haar(ll, zeros, zeros, zeros))
    rgb_full_acc = eval_imgs(raw_sub)
    hl_full_acc = eval_imgs(inverse_haar(ll, zeros, hl, zeros))
    hllh_full_acc = eval_imgs(inverse_haar(ll, lh, hl, zeros))

    rows = [
        dict(method="LL_only (0 blocks)", k=0, bands="none", top1=ll_only_acc),
        dict(method="Full_HL_only (25 blocks)", k=25, bands="HL", top1=hl_full_acc),
        dict(method="Full_HL+LH (25 blocks)", k=25, bands="HL+LH", top1=hllh_full_acc),
        dict(method="Full_RGB160 (25 blocks)", k=25, bands="HL+LH+HH", top1=rgb_full_acc),
    ]

    for name, scores in signals_to_test.items():
        sc_sub = scores[idxs]
        for k in ks:
            # Build 80x80 spatial mask (each 32x32 RGB block = 16x16 in Haar subband coords)
            m80 = torch.zeros((len(idxs), 1, 80, 80), device=raw_sub.device, dtype=raw_sub.dtype)
            for i in range(len(idxs)):
                top_b = np.argsort(sc_sub[i])[::-1][:k]
                for b in top_b:
                    r, c = divmod(int(b), 5)
                    m80[i, :, r * 16:(r + 1) * 16, c * 16:(c + 1) * 16] = 1.0
            comp_hllh = inverse_haar(ll, lh * m80, hl * m80, zeros)
            acc = eval_imgs(comp_hllh)
            rows.append(dict(method=name, k=k, bands="HL+LH", top1=acc))
    return rows


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dm = [r for r in load_csv(IMP_OUT / "detail_matrix.csv") if r.get("val_id", "").isdigit()]
    sm = [r for r in load_csv(IMP_OUT / "statistical_pass" / "space_matrix.csv") if r.get("val_id", "").isdigit()]
    dm_map = {int(r["val_id"]): r for r in dm}
    sm_map = {int(r["val_id"]): r for r in sm}
    val_ids = sorted(set(dm_map) & set(sm_map))
    assert len(val_ids) == 960

    D = np.array([[float(dm_map[i][b]) for b in BLOCKS] for i in val_ids], dtype=np.float32)
    S = np.array([[float(sm_map[i][b]) for b in BLOCKS] for i in val_ids], dtype=np.float32)
    meta = []
    for i in val_ids:
        r = dm_map[i]
        rgb_ok = str(r.get("rgb_correct", "0")).lower() in ("1", "true")
        ll_ok = str(r.get("ll_correct", "0")).lower() in ("1", "true")
        meta.append(dict(
            val_id=i,
            target=int(r["target"]),
            wnid=r["wnid"],
            split=r["split"],
            rgb_correct=rgb_ok,
            ll_correct=ll_ok,
            focus=bool(rgb_ok and not ll_ok),
            hl=float(r["HL"]),
            lh=float(r["LH"]),
            hh=float(r["HH"]),
        ))
    targets = np.array([m["target"] for m in meta], dtype=np.int64)
    mask_all = np.ones(len(val_ids), dtype=bool)
    mask_held = np.array([m["split"] == "heldout" for m in meta], dtype=bool)
    mask_focus = np.array([m["focus"] for m in meta], dtype=bool)
    print(f"Loaded 960 truth rows: heldout={mask_held.sum()}, focus={mask_focus.sum()}", flush=True)

    # Load models
    f0 = load_mcunet(F0_CKPT, "rgb")
    f1 = load_mcunet(F1_CKPT, "ll")
    dcr80 = load_dcr2_rgb80()
    scorer_v2 = load_scorer_v2()

    # Center prior on 5x5 grid
    yy, xx = np.mgrid[0:5, 0:5]
    center_grid = np.exp(-((yy - 2.0) ** 2 + (xx - 2.0) ** 2) / (2.0 * 1.4 ** 2)).reshape(1, 25).astype(np.float32)
    center_prior = np.repeat(center_grid, len(val_ids), axis=0)

    # Collect raw tensors + signals in batches
    loader = fd.make_loader(ReadOnlyVal("val"), sampler=val_ids, workers=4, batch=64)
    raw_list = []
    buckets: dict[str, list[np.ndarray]] = {k: [] for k in [
        "haar_all_energy", "haar_HL_only", "haar_HL_LH", "rgb_local_std",
        "dcr80_act_L2", "dcr80_cam_top1", "dcr80_cam_diff12", "dcr80_cam_pos12", "dcr80_cam_top5_std",
        "f1_ll80_cam_top1", "f1_ll80_cam_diff12",
        "sroi_scorer_v2",
        "oracle_F0_cam_top1", "oracle_F0_cam_diff12",
    ]}

    with torch.inference_mode():
        for raw, _labels, _ids in loader:
            raw_list.append(raw.cpu())
            raw_g = raw.cuda(non_blocking=True)  # [0, 1], 160x160

            # Pixel & Haar block energies (5x5 -> each 16x16 in 80x80 Haar space)
            ll, lh, hl, hh = fc.haar(raw_g)
            e_hl = F.avg_pool2d(hl.abs().mean(1, keepdim=True), 16, stride=16).flatten(1)
            e_lh = F.avg_pool2d(lh.abs().mean(1, keepdim=True), 16, stride=16).flatten(1)
            e_hh = F.avg_pool2d(hh.abs().mean(1, keepdim=True), 16, stride=16).flatten(1)
            buckets["haar_HL_only"].append(e_hl.cpu().numpy())
            buckets["haar_HL_LH"].append((e_hl + e_lh).cpu().numpy())
            buckets["haar_all_energy"].append((e_hl + e_lh + e_hh).cpu().numpy())

            # RGB local std per 32x32 block
            mu = F.avg_pool2d(raw_g, 32, stride=32)
            mu2 = F.avg_pool2d(raw_g * raw_g, 32, stride=32)
            rgb_std = (mu2 - mu * mu).clamp_min(1e-8).sqrt().mean(1).flatten(1)
            buckets["rgb_local_std"].append(rgb_std.cpu().numpy())

            # Pass-1 A: RGB80 DCR2 Path 0 (15.62M MAC, [-1,1])
            x80 = TF.resize(raw_g, [80, 80], InterpolationMode.BICUBIC, antialias=True).clamp_(0.0, 1.0)
            feat80, logits80 = extract_dcr2_feat_and_logits(dcr80, x80 * 2.0 - 1.0)
            c80 = cam_signals_5x5(feat80, logits80, dcr80.net.classifier.linear.weight)
            for k_src, k_dst in [
                ("act_l2", "dcr80_act_L2"),
                ("cam_top1", "dcr80_cam_top1"),
                ("cam_diff12", "dcr80_cam_diff12"),
                ("cam_pos12", "dcr80_cam_pos12"),
                ("cam_top5_std", "dcr80_cam_top5_std"),
            ]:
                buckets[k_dst].append(c80[k_src].flatten(1).cpu().numpy())

            # Pass-1 B: F1 LL80 (18.02M MAC)
            ll_norm = (ll * 0.5) * 2.0 - 1.0
            feat_f1, logits_f1 = extract_backbone_feat_and_logits(f1.backbone, ll_norm)
            cf1 = cam_signals_5x5(feat_f1, logits_f1, f1.backbone.classifier.linear.weight)
            buckets["f1_ll80_cam_top1"].append(cf1["cam_top1"].flatten(1).cpu().numpy())
            buckets["f1_ll80_cam_diff12"].append(cf1["cam_diff12"].flatten(1).cpu().numpy())

            # F0 RGB160 (for B02 SemanticScorer v2 + Oracle F0 CAM)
            feat_f0, logits_f0, b02_f0 = extract_backbone_feat_and_logits(f0.backbone, raw_g * 2.0 - 1.0, return_b02=True)
            s_v2 = F.avg_pool2d(scorer_v2(b02_f0), 2, stride=2).flatten(1)  # 10x10 -> 5x5
            buckets["sroi_scorer_v2"].append(s_v2.cpu().numpy())

            cf0 = cam_signals_5x5(feat_f0, logits_f0, f0.backbone.classifier.linear.weight)
            buckets["oracle_F0_cam_top1"].append(cf0["cam_top1"].flatten(1).cpu().numpy())
            buckets["oracle_F0_cam_diff12"].append(cf0["cam_diff12"].flatten(1).cpu().numpy())

    raw_all = torch.cat(raw_list, dim=0)  # (960, 3, 160, 160) float [0,1]
    signals: dict[str, np.ndarray] = {k: np.concatenate(v, axis=0) for k, v in buckets.items()}
    signals["center_prior"] = center_prior

    # Add frequency x semantic interaction signals!
    n_hl = norm01_batch(signals["haar_HL_only"])
    n_hllh = norm01_batch(signals["haar_HL_LH"])
    n_c1 = norm01_batch(signals["dcr80_cam_top1"])
    n_cd = norm01_batch(signals["dcr80_cam_diff12"])
    n_sv2 = norm01_batch(signals["sroi_scorer_v2"])
    n_ctr = norm01_batch(center_prior)

    signals["HL_x_dcr80_cam1"] = n_hl * (0.15 + n_c1)
    signals["HL_x_dcr80_diff12"] = n_hl * (0.15 + n_cd)
    signals["HLLH_x_dcr80_cam1"] = n_hllh * (0.15 + n_c1)
    signals["dcr80_cam1_x_center"] = (0.15 + n_c1) * (0.25 + n_ctr)
    signals["HL_x_cam1_x_center"] = n_hl * (0.15 + n_c1) * (0.25 + n_ctr)
    signals["HL_x_scorer_v2"] = n_hl * (0.15 + n_sv2)

    # Evaluate all signals against D and S across All-960, Heldout-384, and Focus-301
    results = {}
    for name, sc in signals.items():
        results[name] = dict(
            D_all=evaluate_signal(sc, D, mask_all),
            D_held=evaluate_signal(sc, D, mask_held),
            D_focus=evaluate_signal(sc, D, mask_focus),
            S_all=evaluate_signal(sc, S, mask_all),
            S_held=evaluate_signal(sc, S, mask_held),
        )

    # Identify best non-oracle cheap signals for D and S
    non_oracle = [k for k in results if not k.startswith("oracle_")]
    best_d = max(non_oracle, key=lambda k: results[k]["D_held"]["top5_captured_gain_pct"])
    best_s = max(non_oracle, key=lambda k: results[k]["S_held"]["top5_captured_gain_pct"])
    print(f"Best cheap Detail predictor (heldout384): {best_d} -> {results[best_d]['D_held']['top5_captured_gain_pct']:.1f}%", flush=True)
    print(f"Best cheap Spatial predictor (heldout384): {best_s} -> {results[best_s]['S_held']['top5_captured_gain_pct']:.1f}%", flush=True)

    # Real end-to-end composite rescue check on 384 held-out and 301 focus images
    to_restore = {
        "Oracle_Truth_D": D,
        "sroi_scorer_v2": signals["sroi_scorer_v2"],
        "HL_x_cam1_x_center": signals["HL_x_cam1_x_center"],
        "dcr80_cam1_x_center": signals["dcr80_cam1_x_center"],
        "HLLH_x_dcr80_cam1": signals["HLLH_x_dcr80_cam1"],
        "HL_x_dcr80_cam1": signals["HL_x_dcr80_cam1"],
        "center_prior": signals["center_prior"],
        "haar_all_energy (old)": signals["haar_all_energy"],
    }
    rescue_held384 = evaluate_real_block_restoration(f0, raw_all, targets, to_restore, mask_held, ks=(5, 8))
    rescue_focus301 = evaluate_real_block_restoration(f0, raw_all, targets, to_restore, mask_focus, ks=(5, 8))

    # Render diagnostic figures
    render_bar_chart(results, OUT_DIR / "fig1_radar_comparison.png")
    labels_map = json.loads(LABELS_JSON.read_text(encoding="utf-8"))
    raw_uint8 = (raw_all.permute(0, 2, 3, 1).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    render_case_studies(
        raw_uint8, meta, D, S,
        best_d, signals[best_d],
        best_s, signals[best_s],
        signals["haar_all_energy"],
        labels_map,
        OUT_DIR / "fig2_case_studies_12imgs.png",
    )

    payload = dict(
        elapsed_sec=round(time.monotonic() - t0, 1),
        best_cheap_detail=best_d,
        best_cheap_spatial=best_s,
        signals=results,
        rescue_held384=rescue_held384,
        rescue_focus301=rescue_focus301,
    )
    (OUT_DIR / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Write clean markdown report
    lines = [
        "# 细节块 (D) vs 空间块 (S) 双真值选区信号雷达报告",
        "",
        f"共评测 **{len(results)} 种候选选区信号**（零训练），基于 960 张真值矩阵（留出 384 张 / LL 纠错重点 301 张），耗时 {payload['elapsed_sec']} s。",
        "",
        "## 1. 全量 960 张双真值榜单（按 Top-5 捕获收益占比排序）",
        "",
        "| 候选信号 | 细节块 D: Top-5 捕获收益 | D: Top-5 重合率 | D: Spearman | 空间块 S: Top-5 捕获收益 | S: Top-5 重合率 | S: Spearman |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in sorted(results, key=lambda k: -results[k]["D_all"]["top5_captured_gain_pct"]):
        da, sa = results[name]["D_all"], results[name]["S_all"]
        lines.append(
            f"| `{name}` | **{da['top5_captured_gain_pct']:.1f}%** | {da['top5_overlap_pct']:.1f}% | {da['spearman_mean']:+.3f} "
            f"| **{sa['top5_captured_gain_pct']:.1f}%** | {sa['top5_overlap_pct']:.1f}% | {sa['spearman_mean']:+.3f} |"
        )
    lines += [
        "",
        "## 2. 真实补高频（HL+LH）端到端准确率验证（384 留出集 / 301 纠错重点集，F0 评估）",
        "",
        "| 选区方法 | 补回块数 K | 384 留出集 Top-1 | 301 重点集纠错率 (Top-1) |",
        "|---|---:|---:|---:|",
    ]
    for r_h, r_f in zip(rescue_held384, rescue_focus301):
        lines.append(f"| `{r_h['method']}` | {r_h['k']}/25 | **{r_h['top1']:.2f}%** | **{r_f['top1']:.2f}%** |")

    (OUT_DIR / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Done in {payload['elapsed_sec']}s! Report saved to {OUT_DIR / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
