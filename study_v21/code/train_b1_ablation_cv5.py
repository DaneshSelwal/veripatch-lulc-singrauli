"""Job B1: Controlled ablation (81 ch no-radar vs 92 ch full56) + 5-fold whole-block train-CV CenterConvNeXtSE.

Attaches daneshselwal/singrauli-v21-extra-terrain & daneshjangra/singrauli-v21-extra-stac.
STRICT ANTI-LEAKAGE:
  - Channel-stack ablation (81 vs 92) chosen strictly on outer validation (27 blocks).
  - 5-fold train-CV trains & early-stops STRICTLY inside the 163 training blocks (ZERO outer val peeking!).
  - Logs metrics ONLY on validation; exports validation/calibration/test/blind .npz silently.
"""
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from v21_common import (
    SEED,
    load_v2_21x21,
    log,
    save_roles,
    save_split_npz,
    seed_all,
    val_report_only,
)
from v21_features56 import build_fp16_stack, load_v21_extra, make_block_kfold

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)


class SEBlock(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, c // r, 1),
            nn.GELU(),
            nn.Conv2d(c // r, c, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        return x * (x.new_empty(shape).bernoulli_(keep) / keep)


class ConvNeXtSEBlock(nn.Module):
    def __init__(self, c, k=7, dp=0.0):
        super().__init__()
        self.dw = nn.Conv2d(c, c, k, padding=k // 2, groups=c)
        self.norm = nn.GroupNorm(1, c)
        self.pw1 = nn.Conv2d(c, c * 3, 1)
        self.pw2 = nn.Conv2d(c * 3, c, 1)
        self.se = SEBlock(c)
        self.gamma = nn.Parameter(1e-2 * torch.ones(1, c, 1, 1))
        self.dp = DropPath(dp)

    def forward(self, x):
        z = self.se(self.pw2(F.gelu(self.pw1(self.norm(self.dw(x))))))
        return x + self.dp(self.gamma * z)


def multiscale_center_pool(fmap):
    c_mid = fmap[:, :, 10, 10]
    core = fmap[:, :, 8:13, 8:13]
    core_mean = core.mean((2, 3))
    core_max = core.amax((2, 3))
    mid_mean = fmap[:, :, 5:16, 5:16].mean((2, 3))
    full_mean = fmap.mean((2, 3))
    ring_mean = (fmap.sum((2, 3)) - core.sum((2, 3))) / float(21 * 21 - 25)
    return torch.cat([c_mid, core_mean, core_max, mid_mean, full_mean, core_mean - ring_mean], dim=1)


class CenterConvNeXtSE(nn.Module):
    def __init__(self, in_ch, c=128, n_classes=10, ch_drop=0.08):
        super().__init__()
        self.ch_drop = nn.Dropout2d(ch_drop) if ch_drop > 0 else nn.Identity()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.GELU(),
        )
        ks = [3, 7, 3, 7, 5, 7]
        dps = np.linspace(0.0, 0.14, len(ks)).tolist()
        self.blocks = nn.Sequential(*[ConvNeXtSEBlock(c, k=k, dp=dp) for k, dp in zip(ks, dps)])
        self.head = nn.Sequential(
            nn.LayerNorm(c * 6),
            nn.Dropout(0.32),
            nn.Linear(c * 6, 256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.head(multiscale_center_pool(self.blocks(self.stem(self.ch_drop(x)))))


def augment(x, rng):
    k = int(rng.integers(4))
    if k:
        x = torch.rot90(x, k, (2, 3))
    if rng.random() < 0.5:
        x = x.flip(3)
    if rng.random() < 0.5:
        sy, sx = int(rng.integers(-1, 2)), int(rng.integers(-1, 2))
        if sy or sx:
            xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
            x = xp[:, :, 1 + sy:22 + sy, 1 + sx:22 + sx]
    if rng.random() < 0.5:
        x = x + 0.03 * torch.randn_like(x)
    return x


@torch.no_grad()
def predict_tta(model, A, idx, device, tta=8, batch_size=256):
    model.eval()
    views = [(0, False)] if tta == 1 else [(k, f) for k in range(4) for f in (False, True)]
    chunks = []
    for s in range(0, len(idx), batch_size):
        xb = A[idx[s:s + batch_size]].to(device, dtype=torch.float32, non_blocking=True)
        lsum = None
        for k, fl in views:
            xv = torch.rot90(xb, k, (2, 3)) if k else xb
            if fl:
                xv = xv.flip(3)
            with torch.autocast("cuda", dtype=torch.float16):
                z = model(xv).float()
            lsum = z if lsum is None else lsum + z
        chunks.append((lsum / len(views)).cpu())
    return torch.cat(chunks, dim=0)


def update_ema(ema, model, decay=0.995):
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm, alpha=1.0 - decay)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)


def fit_model(tag, A, f_tr, f_va, y, in_ch, width, seed, device, epochs=38, patience=11, bs=128, wd=0.05, ch_drop=0.08):
    seed_all(seed)
    Y = torch.from_numpy(y).to(device)
    cnts = np.bincount(y[f_tr], minlength=10).astype(np.float64)
    w = torch.tensor((cnts.mean() / cnts) ** 0.50, dtype=torch.float32, device=device)

    model = CenterConvNeXtSE(in_ch=in_ch, c=width, n_classes=10, ch_drop=ch_drop).to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=9e-4, weight_decay=wd)
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(seed)
    ckpt = OUT / f"{tag}.pt"
    best_f1, best_ep, best_tag = -1.0, 0, "raw"
    warmup = 3

    for ep in range(1, epochs + 1):
        t0 = time.monotonic()
        if ep <= warmup:
            lr = 9e-4 * (ep / warmup)
        else:
            prog = (ep - warmup) / max(1, epochs - warmup)
            lr = 9e-4 * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = lr

        model.train()
        perm = rng.permutation(f_tr)
        for s in range(0, len(perm), bs):
            ix = perm[s:s + bs]
            xb = augment(A[ix].to(device, dtype=torch.float32, non_blocking=True), rng)
            yb = Y[ix]
            opt.zero_grad(set_to_none=True)
            use_mix = (ep <= epochs - 6) and (rng.random() < 0.35)
            with torch.autocast("cuda", dtype=torch.float16):
                if use_mix:
                    lam = float(rng.beta(0.2, 0.2))
                    p2 = torch.randperm(len(xb), device=device)
                    z = model(lam * xb + (1.0 - lam) * xb[p2])
                    loss = lam * F.cross_entropy(z, yb, weight=w, label_smoothing=0.02) + \
                           (1.0 - lam) * F.cross_entropy(z, yb[p2], weight=w, label_smoothing=0.02)
                else:
                    loss = F.cross_entropy(model(xb), yb, weight=w, label_smoothing=0.02)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            update_ema(ema, model, decay=0.992 if ep <= 5 else 0.995)

        zr = predict_tta(model, A, f_va, device, tta=1)
        f1r = float(f1_score(y[f_va], zr.argmax(1).numpy(), average="macro", zero_division=0))
        ze = predict_tta(ema, A, f_va, device, tta=1)
        f1e = float(f1_score(y[f_va], ze.argmax(1).numpy(), average="macro", zero_division=0))
        cf1, cmod, ctag = (f1e, ema, "ema") if f1e >= f1r else (f1r, model, "raw")
        if cf1 > best_f1:
            best_f1, best_ep, best_tag = cf1, ep, ctag
            torch.save(cmod.state_dict(), ckpt)
        if ep in (1, 5, 10, 15, 20, 25, 30, 35, epochs) or cf1 == best_f1:
            log(tag, f"ep={ep:02d} raw={f1r:.4f} ema={f1e:.4f} best={best_f1:.4f}({best_tag}@{best_ep}) {time.monotonic()-t0:.1f}s")
        if ep - best_ep >= patience and ep >= 18:
            log(f"EARLY_STOP {tag} ep={ep} best_ep={best_ep} best={best_f1:.4f}")
            break

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    return model, best_ep, best_tag, best_f1


def main():
    assert torch.cuda.is_available()
    device = "cuda"
    log("GPU", torch.cuda.get_device_name(), "torch", torch.__version__)
    root = Path("/kaggle/input")
    data = load_v2_21x21(root, load_blind=True)
    save_roles(OUT, data)
    extra = load_v21_extra(root)
    tr, va, cal, te = data["tr"], data["va"], data["cal"], data["te"]
    y = data["y"]
    bl = data["blind"]
    bl_idx = np.arange(len(bl["y"]))

    summary = {"split_fingerprint": data["fingerprint"], "ablation": {}}

    # --- Controlled ablation on outer val (seed 42, C=128): B1a (81ch no-radar) vs B1b (92ch full56) ---
    ab_results = {}
    for mode, label in [("no_radar", "B1a_81ch_no_radar"), ("full56", "B1b_92ch_full56")]:
        A_np, B_np, _, _ = build_fp16_stack(
            data["X21"], extra["t6_s"], extra["re9_s"], extra["rad8_s"] if mode == "full56" else None,
            tr, mode=mode, out_dir=OUT,
            x33_b=bl["X21"], t6_b=extra["t6_b"], re9_b=extra["re9_b"],
            rad8_b=extra["rad8_b"] if mode == "full56" else None,
        )
        A = torch.from_numpy(A_np)
        B = torch.from_numpy(B_np)
        mod, bep, btag, bf1 = fit_model(label, A, tr, va, y, A.shape[1], 128, SEED, device, epochs=36, patience=11, ch_drop=0.08)
        z_va = predict_tta(mod, A, va, device, tta=8)
        rep = val_report_only(y[va], z_va.softmax(1).numpy(), label=f"{label}_TTA8")
        summary["ablation"][mode] = dict(channels=int(A.shape[1]), best_ep=bep, best_tag=btag, val_tta8=rep)
        ab_results[mode] = (rep["macro_f1"], A, B, z_va, mod)
        if mode == "no_radar":
            # Save only predictions if it ends up winning; free tensors right after comparing
            pass

    # Pick winning channel stack STRICTLY on validation Macro F1
    win_mode = "full56" if ab_results["full56"][0] >= ab_results["no_radar"][0] else "no_radar"
    log("ABLATION_WINNER", win_mode,
        "no_radar=", round(ab_results["no_radar"][0], 4),
        "full56=", round(ab_results["full56"][0], 4))
    summary["ablation_winner"] = win_mode

    _, A_win, B_win, z_va_ab, mod_ab = ab_results[win_mode]
    save_split_npz(OUT, "ablation_best_validation", data["ids"][va], y[va], data["xy"][va], data["blocks"][va], z_va_ab.numpy(), z_va_ab.softmax(1).numpy())
    for rname, idx in (("calibration", cal), ("test", te)):
        zr = predict_tta(mod_ab, A_win, idx, device, tta=8)
        save_split_npz(OUT, f"ablation_best_{rname}", data["ids"][idx], y[idx], data["xy"][idx], data["blocks"][idx], zr.numpy(), zr.softmax(1).numpy())
    zb = predict_tta(mod_ab, B_win, bl_idx, device, tta=8)
    save_split_npz(OUT, "ablation_best_blind", bl["id"], bl["y"], bl["xy"], bl["block_id"], zb.numpy(), zb.softmax(1).numpy(),
                   extra=dict(conf=bl["conf"], weights=bl["weights"]))

    # Free losing stack & raw arrays to maximise RAM headroom
    lose_mode = "no_radar" if win_mode == "full56" else "full56"
    del ab_results[lose_mode], mod_ab, z_va_ab, zr, zb
    data["X21"] = None
    data["blind"]["X21"] = None
    extra.clear()

    # --- 5-Fold Whole-Block Train-CV (STRICTLY inside 163 train blocks, C=160, TTAx8 per fold!) ---
    folds = make_block_kfold(data["blocks"], y, tr, n_splits=5, seed=SEED)
    in_ch = int(A_win.shape[1])
    sum_va = torch.zeros((len(va), 10), dtype=torch.float32)
    sum_cal = torch.zeros((len(cal), 10), dtype=torch.float32)
    sum_te = torch.zeros((len(te), 10), dtype=torch.float32)
    sum_bl = torch.zeros((len(bl["y"]), 10), dtype=torch.float32)
    fold_stats = []

    for fi, (f_tr, f_va) in enumerate(folds):
        ftag = f"cv5_conv56_f{fi}"
        mod, bep, btag, bf1_in = fit_model(
            ftag, A_win, f_tr, f_va, y, in_ch, 160, SEED + 100 + fi, device,
            epochs=38, patience=10, bs=128, wd=0.05, ch_drop=0.08,
        )
        zv = predict_tta(mod, A_win, va, device, tta=8)
        frep = val_report_only(y[va], zv.softmax(1).numpy(), label=f"{ftag}_OUTER_VAL_TTA8")
        sum_va += zv
        sum_cal += predict_tta(mod, A_win, cal, device, tta=8)
        sum_te += predict_tta(mod, A_win, te, device, tta=8)
        sum_bl += predict_tta(mod, B_win, bl_idx, device, tta=8)
        fold_stats.append(dict(fold=fi, inner_f1=round(bf1_in, 4), best_ep=bep, best_tag=btag, outer_val=frep))
        del mod
        torch.cuda.empty_cache()

    n_f = float(len(folds))
    zv_ens, zc_ens, zt_ens, zb_ens = sum_va / n_f, sum_cal / n_f, sum_te / n_f, sum_bl / n_f
    cv_rep = val_report_only(y[va], zv_ens.softmax(1).numpy(), label=f"CV5_CONV_{win_mode}_TTA8")

    save_split_npz(OUT, "cv5_conv56_validation", data["ids"][va], y[va], data["xy"][va], data["blocks"][va], zv_ens.numpy(), zv_ens.softmax(1).numpy())
    save_split_npz(OUT, "cv5_conv56_calibration", data["ids"][cal], y[cal], data["xy"][cal], data["blocks"][cal], zc_ens.numpy(), zc_ens.softmax(1).numpy())
    save_split_npz(OUT, "cv5_conv56_test", data["ids"][te], y[te], data["xy"][te], data["blocks"][te], zt_ens.numpy(), zt_ens.softmax(1).numpy())
    save_split_npz(OUT, "cv5_conv56_blind", bl["id"], bl["y"], bl["xy"], bl["block_id"], zb_ens.numpy(), zb_ens.softmax(1).numpy(),
                   extra=dict(conf=bl["conf"], weights=bl["weights"]))

    summary["cv5_conv56_folds"] = fold_stats
    summary["cv5_conv56_val"] = cv_rep
    (OUT / "val_summary.json").write_text(json.dumps(summary, indent=2))
    log("FINISHED b1_conv56", win_mode,
        "ablation=", round(summary["ablation"][win_mode]["val_tta8"]["macro_f1"], 4),
        "cv5=", round(cv_rep["macro_f1"], 4), "oa=", round(cv_rep["accuracy"], 4))


if __name__ == "__main__":
    main()
