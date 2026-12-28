"""Pure Cross-Entropy (ZERO KD, ZERO external teacher) training for Octave-DCR2 / SSR-DCR2 / Tri-Sparse DCR2.

Features:
  - Physically prunes DCR2 to Path 0 active channels -> LOWER params than original DCR2/IN2!
  - Pure CE loss (+ Self-CAM spatial KL from the model's own B17 when scorer is active)
  - --preflight-only verifies exact MACs, param reduction, gradients, and runs fast sanity check
  - Resumable checkpoints (last.pt) + full official ImageNet-1K Val50k evaluation
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from trisparse_model import (
    TARGET_BLOCKS,
    TriSparseDCR2,
    compute_self_cam,
    profile_trisparse,
    spatial_kl_loss,
)
from probe_trisparse import calibrate_channel_hf_rank
import dataset
import integration

OUT_ROOT = HERE / "output"


def save_ckpt(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, tmp)
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def evaluate_val50k(model: TriSparseDCR2, workers: int = 6) -> dict:
    model.eval()
    dl = dataset.loader("val", list(range(dataset.N_VAL)), workers=workers)
    preds, top5s, labels_all, ids_all = [], [], [], []
    t0 = time.monotonic()
    for imgs, labels, ids in dl:
        x = imgs.cuda(non_blocking=True).float().div_(255.0) * 2.0 - 1.0
        logits = model(x)
        top5 = logits.topk(5, dim=1).indices.cpu().numpy().astype(np.int16)
        preds.append(top5[:, 0])
        top5s.append(top5)
        labels_all.append(labels.numpy().astype(np.int16))
        ids_all.append(ids.numpy().astype(np.int32))
    pred = np.concatenate(preds)
    top5 = np.concatenate(top5s)
    y = np.concatenate(labels_all)
    ids = np.concatenate(ids_all)
    assert np.array_equal(ids, np.arange(dataset.N_VAL))
    return dict(
        top1=float((pred == y).mean() * 100.0),
        top5=float((top5 == y[:, None]).any(axis=1).mean() * 100.0),
        elapsed_sec=round(time.monotonic() - t0, 1),
        pred=pred,
        labels=y,
        ids=ids,
    )


def build_model_with_hf_rank(high_frac: float, roi40: int, workers: int = 4) -> tuple[TriSparseDCR2, dict]:
    base = integration.make_model("cuda").eval()
    cal_dl = dataset.loader("val", list(range(0, 1024)), workers=workers)
    ranked = calibrate_channel_hf_rank(base, cal_dl)
    model = TriSparseDCR2(base, ranked, high_frac=high_frac, roi40=roi40).cuda()
    prof = profile_trisparse(model)
    return model, prof


def preflight_arm(high_frac: float, roi40: int) -> dict:
    model, prof = build_model_with_hf_rank(high_frac, roi40, workers=0)
    model.train()
    x = torch.rand(4, 3, 160, 160, device="cuda") * 2.0 - 1.0
    y = torch.tensor([0, 1, 2, 3], device="cuda")
    logits, feat_b17, smap = model(x, return_aux=True)
    loss = F.cross_entropy(logits, y)
    if smap is not None:
        scam = compute_self_cam(feat_b17, model.classifier.linear.weight, y, out_size=10)
        loss = loss + 0.25 * spatial_kl_loss(smap, scam, roi_side=roi40)
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all()):
            raise RuntimeError(f"Bad grad on {name}")
    return dict(status="passed", high_frac=high_frac, roi40=roi40, loss=round(float(loss.detach()), 4), **prof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=str, default="trisparse", choices=["octave50", "octave25", "ssr28", "trisparse50_28", "trisparse25_28", "all_preflight"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(dataset.SEED)
    torch.cuda.manual_seed_all(dataset.SEED)

    presets = {
        "octave50":       (0.50, 40),
        "octave25":       (0.25, 40),
        "ssr28":          (1.00, 28),
        "trisparse50_28": (0.50, 28),
        "trisparse25_28": (0.25, 28),
    }

    if args.mode == "all_preflight":
        out = {k: preflight_arm(*v) for k, v in presets.items()}
        print(json.dumps(out, indent=2), flush=True)
        return

    high_frac, roi40 = presets[args.mode]
    run_id = f"{args.mode}_pureCE_e{args.epochs}"
    run_dir = OUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.preflight_only:
        pf = preflight_arm(high_frac, roi40)
        (run_dir / "preflight.json").write_text(json.dumps(pf, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(pf, indent=2), flush=True)
        return

    model, prof = build_model_with_hf_rank(high_frac, roi40, workers=args.workers)
    print(f"Starting {run_id}: {prof}", flush=True)

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=4e-5)
    sampler = dataset.TrainingSampler()
    steps_per_epoch = sampler.size // dataset.BATCH
    total_steps = args.epochs * steps_per_epoch
    warm_steps = steps_per_epoch

    last_ckpt = run_dir / "last.pt"
    epoch = 0
    history = []
    if last_ckpt.exists():
        saved = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        epoch = int(saved["epoch"])
        history = list(saved["history"])
        print(f"Resumed {run_id} at epoch={epoch}", flush=True)

    global_step = epoch * steps_per_epoch
    while epoch < args.epochs:
        model.train()
        sampler = dataset.TrainingSampler()
        sampler.epoch, sampler.start = epoch, 0
        dl = dataset.loader("train", sampler, workers=args.workers)
        ce_sum = sp_sum = 0.0
        n_steps = 0
        t0 = time.monotonic()

        # Epoch 1 uses center window while Self-CAM scorer warms up from scratch; Epoch 2+ uses learned scorer
        force_center = bool(epoch == 0 and model.use_scorer)

        for imgs, targets, _ids in dl:
            x = imgs.cuda(non_blocking=True).float().div_(255.0) * 2.0 - 1.0
            targets = targets.cuda(non_blocking=True)

            if global_step < warm_steps:
                lr_now = args.lr * (global_step + 1) / warm_steps
            else:
                prog = (global_step - warm_steps) / max(total_steps - warm_steps - 1, 1)
                lr_now = 1e-4 + (args.lr - 1e-4) * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            logits, feat_b17, smap = model(x, force_center=force_center, return_aux=True)
            l_ce = F.cross_entropy(logits, targets)
            if smap is not None:
                scam = compute_self_cam(feat_b17, model.classifier.linear.weight, targets, out_size=10)
                l_sp = spatial_kl_loss(smap, scam, roi_side=roi40)
                loss = l_ce + 0.25 * l_sp
            else:
                l_sp = torch.zeros((), device=x.device)
                loss = l_ce

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            ce_sum += float(l_ce.detach())
            sp_sum += float(l_sp.detach())
            n_steps += 1
            global_step += 1
            if n_steps % 500 == 0:
                print(
                    f"[{run_id} E{epoch+1}/{args.epochs}] step={n_steps}/{steps_per_epoch} "
                    f"ce={ce_sum/n_steps:.4f} sp={sp_sum/n_steps:.4f} lr={lr_now:.5f} "
                    f"elapsed={time.monotonic()-t0:.0f}s",
                    flush=True,
                )

        epoch += 1
        rec = dict(epoch=epoch, ce=ce_sum / max(n_steps, 1), self_cam_kl=sp_sum / max(n_steps, 1), elapsed_sec=round(time.monotonic() - t0, 1))
        history.append(rec)
        save_ckpt(last_ckpt, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch, history=history))
        (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(f"[{run_id}] Epoch {epoch}/{args.epochs} done in {rec['elapsed_sec']}s (ce={rec['ce']:.4f})", flush=True)

    final_path = run_dir / "final.pt"
    save_ckpt(final_path, dict(model=model.state_dict(), high_frac=high_frac, roi40=roi40))
    print(f"Evaluating {run_id} on official Val50k...", flush=True)
    val = evaluate_val50k(model, workers=args.workers)
    np.savez_compressed(run_dir / "val50k_predictions.npz", ids=val["ids"], targets=val["labels"], pred=val["pred"])

    summary = dict(
        run_id=run_id,
        mode=args.mode,
        high_frac=high_frac,
        roi40=roi40,
        epochs=args.epochs,
        training_objective="Pure Cross-Entropy (zero KD, zero external teacher)",
        val50k_top1=val["top1"],
        val50k_top5=val["top5"],
        final_checkpoint_sha256=sha256_file(final_path),
        **prof,
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
