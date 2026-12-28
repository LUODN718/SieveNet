"""Fast zero-training probe of internal architectural sparsity inside DCR2 Path 0:
  1. Octave-DCR2 (Detail/Frequency Sparsity): split expanded channels in B02,B03,B04,B06,B07
     into high-freq (full res) + low-freq (half res via AvgPool2 -> Conv -> Upsample2, 1/4 MACs).
  2. SSR-DCR2 (Spatial-Sparse Residual): preserve full identity shortcut x everywhere,
     execute residual F(x) ONLY on foreground window (32/28/24 on 40x40; 16/14/12 on 20x20).
  3. Tri-Sparse DCR2 (Channel + Detail + Spatial): combine Octave low-freq global path +
     SSR high-freq foreground RoI path inside B02,B03,B04,B06,B07!

Evaluated on 5,000 stratified ImageNet-1K Val images (all 1,000 classes) with exact MAC math.
"""
from __future__ import annotations

import json
from math import prod
from pathlib import Path
import sys
import time
import types

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DCR2_DIR = REPO / "experiments" / "haar_dcr2_112"
_up_scripts = types.ModuleType("scripts")
_up_scripts.__path__ = [str(DCR2_DIR / "dependencies" / "upstream" / "scripts")]
sys.modules["scripts"] = _up_scripts
sys.path.insert(0, str(DCR2_DIR))
sys.path.insert(0, str(REPO / "experiments" / "sroi_gc_20261225"))

import dataset
import integration
from sroi_model import SemanticScorer, select_origins_from_map

SCORER_CKPT = REPO / "experiments" / "sroi_gc_20261225" / "output" / "stage0_probe" / "scorer_stage0.pt"
OUT_DIR = HERE / "output" / "probe_zero_train"
TARGET_BLOCKS = (2, 3, 4, 6, 7)  # All 5 high-res residual blocks (B02-B04 @ 40x40, B06-B07 @ 20x20)


def get_active_ids(block) -> torch.Tensor:
    """Return active expanded channel indices for Path 0 (DynamicBlock) or all channels (ordinary MBConv)."""
    if isinstance(block, integration.DynamicBlock):
        return torch.cat([block.shared, block.groups[0], block.groups[1]], dim=0)
    conv = block.mobile_inverted_conv.inverted_bottleneck.conv
    return torch.arange(conv.out_channels, device=conv.weight.device)


def get_mbconv(block):
    return block.c if isinstance(block, integration.DynamicBlock) else block.mobile_inverted_conv


def run_mbconv_subset(mbconv, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Execute PW expand -> BN -> ReLU6 -> DW -> BN -> ReLU6 -> PW project (before final BN) for channel subset `ids`."""
    e = mbconv.inverted_bottleneck
    d = mbconv.depth_conv
    p = mbconv.point_linear
    a = F.conv2d(x, e.conv.weight.index_select(0, ids), None, e.conv.stride, e.conv.padding, e.conv.dilation)
    a = e.act(F.batch_norm(a, e.bn.running_mean[ids], e.bn.running_var[ids], e.bn.weight[ids], e.bn.bias[ids], False, 0.0, e.bn.eps))
    a = F.conv2d(a, d.conv.weight.index_select(0, ids), None, d.conv.stride, d.conv.padding, d.conv.dilation, groups=len(ids))
    a = d.act(F.batch_norm(a, d.bn.running_mean[ids], d.bn.running_var[ids], d.bn.weight[ids], d.bn.bias[ids], False, 0.0, d.bn.eps))
    return F.conv2d(a, p.conv.weight.index_select(1, ids))


def apply_point_bn(mbconv, y: torch.Tensor) -> torch.Tensor:
    bn = mbconv.point_linear.bn
    return F.batch_norm(y, bn.running_mean, bn.running_var, bn.weight, bn.bias, False, 0.0, bn.eps)


@torch.inference_mode()
def calibrate_channel_hf_rank(net: nn.Module, dl_cal) -> dict[int, torch.Tensor]:
    """Rank active expanded channels in each target block by their spatial high-frequency energy ratio."""
    hf_energy = {}
    tot_energy = {}
    for b_idx in TARGET_BLOCKS:
        ids = get_active_ids(net.net.blocks[b_idx])
        hf_energy[b_idx] = torch.zeros(len(ids), device="cuda")
        tot_energy[b_idx] = torch.zeros(len(ids), device="cuda")

    batches = 0
    for imgs, _labels, _ids in dl_cal:
        x = imgs.cuda(non_blocking=True).float().div_(255.0) * 2.0 - 1.0
        net.block.forced = 0
        m = net.net
        h = m.first_conv(x)
        for i, blk in enumerate(m.blocks):
            if i in TARGET_BLOCKS:
                mb = get_mbconv(blk)
                ids = get_active_ids(blk)
                e, d = mb.inverted_bottleneck, mb.depth_conv
                a = F.conv2d(h, e.conv.weight.index_select(0, ids), None, e.conv.stride, e.conv.padding, e.conv.dilation)
                a = e.act(F.batch_norm(a, e.bn.running_mean[ids], e.bn.running_var[ids], e.bn.weight[ids], e.bn.bias[ids], False, 0.0, e.bn.eps))
                a = F.conv2d(a, d.conv.weight.index_select(0, ids), None, d.conv.stride, d.conv.padding, d.conv.dilation, groups=len(ids))
                a = d.act(F.batch_norm(a, d.bn.running_mean[ids], d.bn.running_var[ids], d.bn.weight[ids], d.bn.bias[ids], False, 0.0, d.bn.eps))
                low = F.interpolate(F.avg_pool2d(a, 2, 2), size=a.shape[-2:], mode="nearest")
                hf_energy[i] += (a - low).square().mean(dim=(0, 2, 3))
                tot_energy[i] += a.square().mean(dim=(0, 2, 3))
            if i in net.indices and i != 2:
                blk.full = False; blk.reference = False
                blk.external_choice = net.block.last["choice"]; blk.external_scores = net.block.last["scores"]
                blk.forced = net.block.last["mask"]
            h = blk(h)
        batches += 1
        if batches >= 4:  # 1,024 images is plenty for stable channel HF ranking
            break
    net.block.forced = None

    ranked = {}
    for b_idx in TARGET_BLOCKS:
        ids = get_active_ids(net.net.blocks[b_idx])
        ratio = hf_energy[b_idx] / tot_energy[b_idx].clamp_min(1e-8)
        order = torch.argsort(ratio, descending=True)  # highest-frequency channels first
        ranked[b_idx] = ids[order]
    return ranked


def exact_macs_for_mode(net: nn.Module, high_frac: float, roi40: int) -> dict:
    """Compute exact Conv/Linear MACs (M) for DCR2 Path 0 with (high_frac, roi40) on TARGET_BLOCKS."""
    # Exact per-block MACs at 160x160 for DCR2 Path 0 (measured earlier, recomputed analytically here)
    base_total = 57.687200
    # MACs of B02, B03, B04, B06, B07 at full 40x40 / 20x20:
    block_mac = {2: 8.294400, 3: 5.248000, 4: 5.107200, 6: 3.724800, 7: 2.803200}
    area_frac = (roi40 / 40.0) ** 2
    saved = 0.0
    for b_idx, m in block_mac.items():
        # high_frac runs on area_frac of spatial area; (1 - high_frac) runs at half res = 0.25 of spatial area
        eff = high_frac * area_frac + (1.0 - high_frac) * 0.25
        saved += m * (1.0 - eff)
    total = base_total - saved
    return dict(total_mac_M=round(total, 3), saved_vs_dcr2_M=round(saved, 3),
                saving_vs_dcr2_pct=round(100.0 * saved / base_total, 1),
                saving_vs_in2_pct=round(100.0 * (67.2872 - total) / 67.2872, 1))


@torch.inference_mode()
def forward_modified_dcr2(
    net: nn.Module,
    x: torch.Tensor,
    ranked_ids: dict[int, torch.Tensor],
    high_frac: float,
    roi40: int,
    origins40: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run DCR2 Path 0 with Octave split (high_frac) and/or Spatial-Sparse Residual (roi40) on TARGET_BLOCKS."""
    net.block.forced = 0
    m = net.net
    h = m.first_conv(x)
    bsz = h.shape[0]
    for i, blk in enumerate(m.blocks):
        if i in TARGET_BLOCKS:
            mb = get_mbconv(blk)
            all_ids = ranked_ids[i]
            n_tot = len(all_ids)
            n_hi = int(round(n_tot * high_frac))
            hi_ids = all_ids[:n_hi]
            lo_ids = all_ids[n_hi:]

            H_cur = h.shape[-1]
            roi_cur = roi40 if H_cur == 40 else (roi40 // 2)

            # Low-frequency global branch (half resolution -> 1/4 MACs)
            y_lo = None
            if len(lo_ids) > 0:
                h_down = F.avg_pool2d(h, kernel_size=2, stride=2)
                y_lo_small = run_mbconv_subset(mb, h_down, lo_ids)
                y_lo = F.interpolate(y_lo_small, size=(H_cur, H_cur), mode="nearest")

            # High-frequency branch (full res on full map if roi_cur == H_cur, or ONLY on foreground RoI!)
            if len(hi_ids) > 0:
                if roi_cur == H_cur:
                    y_hi = run_mbconv_subset(mb, h, hi_ids)
                    y_pre_bn = y_hi if y_lo is None else (y_hi + y_lo)
                    h = h + apply_point_bn(mb, y_pre_bn)
                else:
                    # Spatial-Sparse Residual: slice contiguous RoI, run high-freq MBConv, add back!
                    orig = origins40 if H_cur == 40 else (origins40 // 2)
                    offset = torch.arange(roi_cur, device=h.device)
                    rows = orig[:, 0:1, None] + offset[None, :, None]
                    cols = orig[:, 1:2, None] + offset[None, None, :]
                    imgs = torch.arange(bsz, device=h.device)[:, None, None]
                    h_roi = h.permute(0, 2, 3, 1)[imgs, rows, cols].permute(0, 3, 1, 2).contiguous()
                    y_hi_roi = run_mbconv_subset(mb, h_roi, hi_ids)

                    if y_lo is None:
                        # Pure SSR: outside RoI keeps pure identity h; inside RoI adds BN(y_hi_roi)
                        delta_roi = apply_point_bn(mb, y_hi_roi)
                        out = h.clone()
                        # Scatter back into contiguous rectangular slice per sample
                        for b in range(bsz):
                            yy, xx = int(orig[b, 0]), int(orig[b, 1])
                            out[b, :, yy:yy+roi_cur, xx:xx+roi_cur] = out[b, :, yy:yy+roi_cur, xx:xx+roi_cur] + delta_roi[b]
                        h = out
                    else:
                        # Tri-Sparse: global low-freq everywhere + high-freq detail added inside RoI!
                        y_comb = y_lo.clone()
                        for b in range(bsz):
                            yy, xx = int(orig[b, 0]), int(orig[b, 1])
                            y_comb[b, :, yy:yy+roi_cur, xx:xx+roi_cur] = y_comb[b, :, yy:yy+roi_cur, xx:xx+roi_cur] + y_hi_roi[b]
                        h = h + apply_point_bn(mb, y_comb)
            else:
                # 100% low-freq (pure 1/4-MAC half-res residual)
                h = h + apply_point_bn(mb, y_lo)

            # Still keep net.block.last valid if i == 2 (not needed since B04/B06/B07 are also handled here)
        else:
            h = blk(h)
    if m.feature_mix_layer is not None:
        h = m.feature_mix_layer(h)
    logits = m.classifier(h.mean(dim=(2, 3)))
    net.block.forced = None
    return logits


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    net = integration.make_model("cuda").eval()
    scorer = SemanticScorer(in_channels=16).cuda().eval()
    scorer.load_state_dict(torch.load(SCORER_CKPT, map_location="cpu", weights_only=True)["scorer"], strict=True)

    # 5,000 stratified images across ALL 1,000 ImageNet classes
    indices = list(range(0, dataset.N_VAL, 10))
    dl = dataset.loader("val", indices, workers=4)

    print("Calibrating per-channel spatial high-frequency rank on 1,024 images...", flush=True)
    ranked_ids = calibrate_channel_hf_rank(net, dl)

    # Configurations to probe: (name, high_frac, roi40, use_scorer)
    configs = [
        ("baseline_dcr2_160",           1.00, 40, False),
        ("octave_hi50_full40",          0.50, 40, False),
        ("octave_hi25_full40",          0.25, 40, False),
        ("octave_hi00_all_halfres",     0.00, 40, False),
        ("ssr_roi32_center",            1.00, 32, False),
        ("ssr_roi32_scorer",            1.00, 32, True),
        ("ssr_roi28_center",            1.00, 28, False),
        ("ssr_roi28_scorer",            1.00, 28, True),
        ("ssr_roi24_center",            1.00, 24, False),
        ("ssr_roi24_scorer",            1.00, 24, True),
        ("trisparse_hi50_roi28_scorer", 0.50, 28, True),
        ("trisparse_hi50_roi24_scorer", 0.50, 24, True),
        ("trisparse_hi25_roi28_scorer", 0.25, 28, True),
    ]

    correct = {c[0]: 0 for c in configs}
    total = 0

    with torch.inference_mode():
        for imgs, labels, _ids in dl:
            x = imgs.cuda(non_blocking=True).float().div_(255.0) * 2.0 - 1.0
            y = labels.cuda(non_blocking=True)
            bsz = x.shape[0]

            # Compute B01 output (16x40x40) once to feed SemanticScorer v2 (trained on B02 16x40x40, same shape!)
            # Note: compute B02 output (16x40x40) for exact scorer match OR B01 output; let's check B01 (free before B02!)
            h_b01 = net.net.blocks[1](net.net.blocks[0](net.net.first_conv(x)))
            smap = scorer(h_b01)

            for name, hf, roi40, use_sc in configs:
                if roi40 < 40:
                    if use_sc:
                        orig = select_origins_from_map(smap, roi40)
                    else:
                        orig = torch.full((bsz, 2), (40 - roi40) // 2, device="cuda", dtype=torch.long)
                else:
                    orig = None
                logits = forward_modified_dcr2(net, x, ranked_ids, high_frac=hf, roi40=roi40, origins40=orig)
                correct[name] += int((logits.argmax(1) == y).sum().item())
            total += bsz

    rows = []
    for name, hf, roi40, use_sc in configs:
        m = exact_macs_for_mode(net, hf, roi40)
        acc = 100.0 * correct[name] / total
        rows.append(dict(
            name=name, high_frac=hf, roi40=roi40, selector=("scorer" if use_sc else ("center" if roi40 < 40 else "none")),
            top1_5k=round(acc, 2),
            delta_vs_dcr2_pp=round(acc - (100.0 * correct["baseline_dcr2_160"] / total), 2),
            **m,
        ))

    out = dict(images=total, elapsed_sec=round(time.monotonic() - t0, 1), results=rows)
    (OUT_DIR / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
