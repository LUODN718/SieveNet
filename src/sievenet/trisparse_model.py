"""Pure-CE, single-pass internal architectural sparsity inside DCR2 Path 0:
  - Channel Sparsity (DCR2 Path 0): 67% active expanded channels in B02, B04, B06, B07
  - Detail Sparsity (Octave split): low-freq expanded channels run at half spatial res (1/4 MACs)
  - Spatial Sparsity (SSR): high-freq expanded channels run ONLY on contiguous foreground RoI,
    preserving full identity shortcut + global low-freq context outside the RoI!

100% self-contained (zero external teacher, zero KD):
  - When roi40 < 40, a tiny 4K-param SpatialScorer at B01 (16x40x40 -> 1x10x10) is trained purely
    by the network's OWN B17 class activation map (Self-CAM) during pure-CE training.
  - All ops are standard TFLM + ESP-NN INT8 primitives (AvgPool, Conv2d, DWConv2d, Upsample, Slice, Add).
"""
from __future__ import annotations

from math import prod
from pathlib import Path
import sys
import types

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

import integration
from sroi_model import SemanticScorer, select_origins_from_map, spatial_kl_loss

TARGET_BLOCKS = (2, 3, 4, 6, 7)


def _slice_bn(bn: nn.BatchNorm2d, ids: torch.Tensor) -> nn.BatchNorm2d:
    new_bn = nn.BatchNorm2d(len(ids), eps=bn.eps, momentum=bn.momentum)
    with torch.no_grad():
        new_bn.weight.copy_(bn.weight.index_select(0, ids))
        new_bn.bias.copy_(bn.bias.index_select(0, ids))
        new_bn.running_mean.copy_(bn.running_mean.index_select(0, ids))
        new_bn.running_var.copy_(bn.running_var.index_select(0, ids))
    return new_bn


def _slice_mbconv_branch(mbconv, ids: torch.Tensor) -> nn.Sequential:
    """Materialize a genuine, clean, TFLM-exportable static sub-MBConv for channel subset `ids`."""
    e = mbconv.inverted_bottleneck
    d = mbconv.depth_conv
    p = mbconv.point_linear
    n = len(ids)

    c_exp = nn.Conv2d(e.conv.in_channels, n, e.conv.kernel_size, e.conv.stride, e.conv.padding, e.conv.dilation, bias=False)
    c_dw = nn.Conv2d(n, n, d.conv.kernel_size, d.conv.stride, d.conv.padding, d.conv.dilation, groups=n, bias=False)
    c_pw = nn.Conv2d(n, p.conv.out_channels, p.conv.kernel_size, p.conv.stride, p.conv.padding, p.conv.dilation, bias=False)
    with torch.no_grad():
        c_exp.weight.copy_(e.conv.weight.index_select(0, ids))
        c_dw.weight.copy_(d.conv.weight.index_select(0, ids))
        c_pw.weight.copy_(p.conv.weight.index_select(1, ids))

    return nn.Sequential(
        c_exp, _slice_bn(e.bn, ids), nn.ReLU6(inplace=True),
        c_dw, _slice_bn(d.bn, ids), nn.ReLU6(inplace=True),
        c_pw,
    )


class TriSparseMBConv(nn.Module):
    """Materialized DCR2 Path-0 residual block with Octave Detail Split + SSR Foreground Spatial Sparsity.

    Zero wasted inactive weights (already physically pruned to DCR2 Path 0 active channels!).
    """

    def __init__(self, orig_block, ranked_ids: torch.Tensor, high_frac: float, roi_side: int, full_side: int):
        super().__init__()
        mb = orig_block.c if isinstance(orig_block, integration.DynamicBlock) else orig_block.mobile_inverted_conv
        self.full_side = int(full_side)
        self.roi_side = int(roi_side)
        self.in_channels = mb.inverted_bottleneck.conv.in_channels
        self.out_channels = mb.point_linear.conv.out_channels

        n_tot = len(ranked_ids)
        n_hi = int(round(n_tot * high_frac))
        hi_ids = ranked_ids[:n_hi]
        lo_ids = ranked_ids[n_hi:]
        self.n_hi = int(len(hi_ids))
        self.n_lo = int(len(lo_ids))

        self.high_branch = _slice_mbconv_branch(mb, hi_ids) if self.n_hi > 0 else None
        self.low_branch = _slice_mbconv_branch(mb, lo_ids) if self.n_lo > 0 else None

        # Copy final point-linear BN cleanly
        old_bn = mb.point_linear.bn
        self.out_bn = nn.BatchNorm2d(self.out_channels, eps=old_bn.eps, momentum=old_bn.momentum)
        with torch.no_grad():
            self.out_bn.weight.copy_(old_bn.weight)
            self.out_bn.bias.copy_(old_bn.bias)
            self.out_bn.running_mean.copy_(old_bn.running_mean)
            self.out_bn.running_var.copy_(old_bn.running_var)

        # Learnable low-frequency residual scale (starts at 1.0)
        self.low_scale = nn.Parameter(torch.ones(1, self.out_channels, 1, 1)) if self.low_branch is not None else None

    def forward(self, x: torch.Tensor, origins: torch.Tensor | None = None) -> torch.Tensor:
        bsz, c, H, W = x.shape
        y_lo = None
        if self.low_branch is not None:
            x_half = F.avg_pool2d(x, kernel_size=2, stride=2)
            y_lo = F.interpolate(self.low_branch(x_half), size=(H, W), mode="nearest") * self.low_scale

        if self.high_branch is not None:
            if self.roi_side >= H or origins is None:
                y_hi = self.high_branch(x)
                y_sum = y_hi if y_lo is None else (y_hi + y_lo)
                return x + self.out_bn(y_sum)
            else:
                # Contiguous spatial RoI crop -> high-freq MBConv -> scatter-add back to full spatial grid
                R = self.roi_side
                offset = torch.arange(R, device=x.device)
                rows = origins[:, 0:1, None] + offset[None, :, None]
                cols = origins[:, 1:2, None] + offset[None, None, :]
                imgs = torch.arange(bsz, device=x.device)[:, None, None]
                x_roi = x.permute(0, 2, 3, 1)[imgs, rows, cols].permute(0, 3, 1, 2).contiguous()
                y_hi_roi = self.high_branch(x_roi)

                # Differentiable scatter-add using index_put / mask-free contiguous placement
                canvas = torch.zeros_like(x) if y_lo is None else y_lo.clone()
                # Vectorized placement via flat scatter_add preserves full gradient flow!
                flat_idx = (rows * W + cols).reshape(bsz, 1, R * R).expand(bsz, c, R * R)
                canvas_flat = canvas.reshape(bsz, c, H * W)
                canvas_flat = canvas_flat.scatter_add(2, flat_idx, y_hi_roi.reshape(bsz, c, R * R))
                y_sum = canvas_flat.reshape(bsz, c, H, W)
                return x + self.out_bn(y_sum)
        else:
            return x + self.out_bn(y_lo)


class TriSparseDCR2(nn.Module):
    """Materialized DCR2 Path 0 with physically pruned Path-0 channels + TriSparseMBConv on B02,B03,B04,B06,B07."""

    def __init__(self, base_dcr2: nn.Module, ranked_ids: dict[int, torch.Tensor], high_frac: float = 0.5, roi40: int = 28):
        super().__init__()
        self.high_frac = float(high_frac)
        self.roi40 = int(roi40)
        self.use_scorer = bool(roi40 < 40 and high_frac > 0.0)

        m = base_dcr2.net
        self.first_conv = m.first_conv
        self.blocks = nn.ModuleList()
        for i, blk in enumerate(m.blocks):
            if i in TARGET_BLOCKS:
                full_side = 40 if i <= 4 else 20
                roi_side = roi40 if i <= 4 else (roi40 // 2)
                self.blocks.append(TriSparseMBConv(blk, ranked_ids[i], high_frac=high_frac, roi_side=roi_side, full_side=full_side))
            else:
                self.blocks.append(blk)
        self.feature_mix_layer = m.feature_mix_layer
        self.classifier = m.classifier
        self.scorer = SemanticScorer(in_channels=16) if self.use_scorer else None

    def forward(self, x: torch.Tensor, force_center: bool = False, return_aux: bool = False):
        h = self.first_conv(x)
        origins40 = None
        score_map = None

        for i, blk in enumerate(self.blocks):
            if i == 2 and self.use_scorer:
                score_map = self.scorer(h)
                if force_center:
                    origins40 = torch.full((h.shape[0], 2), (40 - self.roi40) // 2, device=h.device, dtype=torch.long)
                else:
                    with torch.no_grad():
                        origins40 = select_origins_from_map(score_map.detach(), self.roi40)
            if isinstance(blk, TriSparseMBConv):
                orig = None if origins40 is None else (origins40 if i <= 4 else (origins40 // 2))
                h = blk(h, origins=orig)
            else:
                h = blk(h)

        if self.feature_mix_layer is not None:
            h = self.feature_mix_layer(h)
        logits = self.classifier(h.mean(dim=(2, 3)))
        if return_aux:
            return logits, h, score_map
        return logits


def compute_self_cam(feat_b17: torch.Tensor, cls_weight: torch.Tensor, targets: torch.Tensor, out_size: int = 10) -> torch.Tensor:
    """Compute Self-CAM purely from the model's OWN B17 feature map and OWN classifier weights (NO teacher!)."""
    with torch.no_grad():
        w = cls_weight[targets]  # (B, 160)
        cam = torch.einsum("bc,bchw->bhw", w, feat_b17.detach()).relu_()
        return F.interpolate(cam[:, None], size=(out_size, out_size), mode="bilinear", align_corners=False)


@torch.inference_mode()
def profile_trisparse(model: TriSparseDCR2) -> dict:
    """Measure exact Conv/Linear MACs, parameter count, and B02 INT8 peak bytes."""
    model.eval()
    macs = []

    def hook(mod, _inp, out):
        if isinstance(mod, nn.Conv2d):
            macs.append(out.numel() * (mod.in_channels // mod.groups) * prod(mod.kernel_size))
        elif isinstance(mod, nn.Linear):
            macs.append(out.numel() * mod.in_features)

    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    try:
        model(torch.zeros(1, 3, 160, 160, device=next(model.parameters()).device))
    finally:
        for h in handles:
            h.remove()

    # Compact B02 peak INT8 estimate: live residual (16*40*40) + max(high_branch_peak, low_branch_peak)
    b02: TriSparseMBConv = model.blocks[2]
    res_bytes = 16 * 40 * 40
    hi_peak = (b02.n_hi * b02.roi_side * b02.roi_side * 2) if b02.n_hi > 0 else 0
    lo_peak = (b02.n_lo * 20 * 20 * 2) if b02.n_lo > 0 else 0
    b02_peak = res_bytes + max(hi_peak, lo_peak)

    return dict(
        total_mac=int(sum(macs)),
        total_mac_M=round(sum(macs) / 1e6, 3),
        params=int(sum(p.numel() for p in model.parameters())),
        b02_peak_bytes=int(b02_peak),
        b02_peak_kib=round(b02_peak / 1024.0, 2),
    )
