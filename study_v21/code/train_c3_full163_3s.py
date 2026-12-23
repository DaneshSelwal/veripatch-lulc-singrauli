"""Job C3: Full-163-block 3-seed ensembles (42, 43, 44) on 92 ch (full56), TTAx8.

Keeps 100% of BOTH Fly-ash training blocks in every seed!
  1. CenterConvNeXtSE (C=160, 92 ch, w=0.50, ch_drop=0.06, wd=0.05, MixUp p=0.25, EMA, TTAx8)
  2. DynamicLocalV21  (C=128, 92 ch, w=0.50, ch_drop=0.06, wd=0.05, MixUp p=0.25, EMA, TTAx8)
STRICT ANTI-LEAKAGE: Logs ONLY validation metrics; exports conv56_3s_* and dynlocal56_3s_* .npz.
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

from v21_common import load_v2_21x21, log, save_roles, save_split_npz, seed_all, val_report_only
from v21_features56 import build_fp16_stack, load_v21_extra

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)


class GRN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        g = x.float().square().mean((2, 3), keepdim=True).add(1e-6).sqrt()
        return x + self.bias + self.scale * x * (g / (g.mean(1, keepdim=True) + 1e-6))


class SEBlock(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c // r, 1), nn.GELU(), nn.Conv2d(c // r, c, 1), nn.Sigmoid()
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
        return x * (x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep) / keep)


def multiscale_center_pool(fmap):
    c_mid = fmap[:, :, 10, 10]
    core = fmap[:, :, 8:13, 8:13]
    core_mean = core.mean((2, 3))
    core_max = core.amax((2, 3))
    mid_mean = fmap[:, :, 5:16, 5:16].mean((2, 3))
    full_mean = fmap.mean((2, 3))
    ring_mean = (fmap.sum((2, 3)) - core.sum((2, 3))) / float(21 * 21 - 25)
    return torch.cat([c_mid, core_mean, core_max, mid_mean, full_mean, core_mean - ring_mean], dim=1)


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
        return x + self.dp(self.gamma * self.se(self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))))


class CenterConvNeXtSE(nn.Module):
    def __init__(self, in_ch=92, c=160, n_classes=10, ch_drop=0.06):
        super().__init__()
        self.ch_drop = nn.Dropout2d(ch_drop)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.GELU(),
        )
        ks = [3, 7, 3, 7, 5, 7]
        dps = np.linspace(0.0, 0.14, len(ks)).tolist()
        self.blocks = nn.Sequential(*[ConvNeXtSEBlock(c, k=k, dp=dp) for k, dp in zip(ks, dps)])
        self.head = nn.Sequential(
            nn.LayerNorm(c * 6), nn.Dropout(0.32), nn.Linear(c * 6, 256), nn.GELU(), nn.Dropout(0.20), nn.Linear(256, n_classes)
        )

    def forward(self, x):
        return self.head(multiscale_center_pool(self.blocks(self.stem(self.ch_drop(x)))))


class LocalFilter(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weights = nn.Sequential(nn.Conv2d(c, c, 5, padding=2, groups=c), nn.BatchNorm2d(c), nn.GELU(), nn.Conv2d(c, 4 * 9, 1))

    def forward(self, x):
        b, c, h, w = x.shape
        att = self.weights(x).reshape(b, 4, 1, 9, h * w).softmax(3)
        tiles = F.unfold(x, 3, padding=1).reshape(b, 4, c // 4, 9, h * w)
        return (att * tiles).sum(3).reshape(b, c, h, w)


class DynResBlock(nn.Module):
    def __init__(self, c, dynamic=False, dp=0.0):
        super().__init__()
        self.mix = LocalFilter(c) if dynamic else nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.norm = nn.GroupNorm(1, c)
        self.ff = nn.Sequential(nn.Conv2d(c, c * 3, 1), nn.GELU(), GRN(c * 3), nn.Conv2d(c * 3, c, 1), SEBlock(c))
        self.gamma = nn.Parameter(1e-2 * torch.ones(1, c, 1, 1))
        self.dp = DropPath(dp)

    def forward(self, x):
        return x + self.dp(self.gamma * self.ff(self.norm(self.mix(x))))


class DynamicLocalV21(nn.Module):
    def __init__(self, in_ch=92, c=128, n_classes=10, ch_drop=0.06):
        super().__init__()
        self.ch_drop = nn.Dropout2d(ch_drop)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.GELU(),
        )
        dps = np.linspace(0.0, 0.12, 5).tolist()
        self.blocks = nn.Sequential(*[DynResBlock(c, dynamic=(i % 2 == 0), dp=dps[i]) for i in range(5)])
        self.head = nn.Sequential(
            nn.LayerNorm(c * 6), nn.Dropout(0.32), nn.Linear(c * 6, 256), nn.GELU(), nn.Dropout(0.20), nn.Linear(256, n_classes)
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
            x = F.pad(x, (1, 1, 1, 1), mode="replicate")[:, :, 1 + sy:22 + sy, 1 + sx:22 + sx]
    if rng.random() < 0.5:
        x = x + 0.03 * torch.randn_like(x)
    return x


@torch.no_grad()
def predict_tta(model, A, idx, device, tta=8, bs=256):
    model.eval()
    views = [(0, False)] if tta == 1 else [(k, f) for k in range(4) for f in (False, True)]
    chunks = []
    for s in range(0, len(idx), bs):
        xb = A[idx[s:s + bs]].to(device, dtype=torch.float32, non_blocking=True)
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


def run_3seed(prefix, model_fn, A, B, data, device, epochs=38, patience=11, bs=128):
    tr, va, cal, te = data["tr"], data["va"], data["cal"], data["te"]
    y, bl = data["y"], data["blind"]
    Y = torch.from_numpy(y).to(device)
    cnts = np.bincount(y[tr], minlength=10).astype(np.float64)
    w = torch.tensor((cnts.mean() / cnts) ** 0.50, dtype=torch.float32, device=device)
    bl_idx = np.arange(len(bl["y"]))

    s_va = torch.zeros((len(va), 10), dtype=torch.float32)
    s_cal = torch.zeros((len(cal), 10), dtype=torch.float32)
    s_te = torch.zeros((len(te), 10), dtype=torch.float32)
    s_bl = torch.zeros((len(bl["y"]), 10), dtype=torch.float32)
    seed_stats = {}

    for seed in (42, 43, 44):
        seed_all(seed)
        tag = f"{prefix}_s{seed}"
        model = model_fn().to(device)
        ema = copy.deepcopy(model).eval()
        opt = torch.optim.AdamW(model.parameters(), lr=9e-4, weight_decay=0.05)
        scaler = torch.amp.GradScaler("cuda")
        rng = np.random.default_rng(seed)
        ckpt = OUT / f"{tag}.pt"
        best_f1, best_ep, best_tag = -1.0, 0, "raw"

        for ep in range(1, epochs + 1):
            t0 = time.monotonic()
            lr = 9e-4 * (ep / 3) if ep <= 3 else 9e-4 * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * (ep - 3) / max(1, epochs - 3))))
            for g in opt.param_groups:
                g["lr"] = lr

            model.train()
            perm = rng.permutation(tr)
            for s in range(0, len(perm), bs):
                ix = perm[s:s + bs]
                xb = augment(A[ix].to(device, dtype=torch.float32, non_blocking=True), rng)
                yb = Y[ix]
                opt.zero_grad(set_to_none=True)
                use_mix = (ep <= epochs - 6) and (rng.random() < 0.25)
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

            zr = predict_tta(model, A, va, device, tta=1)
            f1r = float(f1_score(y[va], zr.argmax(1).numpy(), average="macro", zero_division=0))
            ze = predict_tta(ema, A, va, device, tta=1)
            f1e = float(f1_score(y[va], ze.argmax(1).numpy(), average="macro", zero_division=0))
            cf1, cmod, ctag = (f1e, ema, "ema") if f1e >= f1r else (f1r, model, "raw")
            if cf1 > best_f1:
                best_f1, best_ep, best_tag = cf1, ep, ctag
                torch.save(cmod.state_dict(), ckpt)
            if ep in (1, 5, 10, 15, 20, 25, 30, epochs) or cf1 == best_f1:
                log(tag, f"ep={ep:02d} raw={f1r:.4f} ema={f1e:.4f} best={best_f1:.4f}({best_tag}@{best_ep}) {time.monotonic()-t0:.1f}s")
            if ep - best_ep >= patience and ep >= 18:
                log(f"EARLY_STOP {tag} ep={ep} best_ep={best_ep} best={best_f1:.4f}")
                break

        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        zv = predict_tta(model, A, va, device, tta=8)
        rep = val_report_only(y[va], zv.softmax(1).numpy(), label=f"{tag}_TTA8")
        seed_stats[str(seed)] = dict(best_ep=best_ep, best_tag=best_tag, val=rep)
        s_va += zv
        s_cal += predict_tta(model, A, cal, device, tta=8)
        s_te += predict_tta(model, A, te, device, tta=8)
        s_bl += predict_tta(model, B, bl_idx, device, tta=8)
        del model, ema
        torch.cuda.empty_cache()

    zv_e, zc_e, zt_e, zb_e = s_va / 3.0, s_cal / 3.0, s_te / 3.0, s_bl / 3.0
    rep_e = val_report_only(y[va], zv_e.softmax(1).numpy(), label=f"{prefix.upper()}_ENS_TTA8")
    save_split_npz(OUT, f"{prefix}_validation", data["ids"][va], y[va], data["xy"][va], data["blocks"][va], zv_e.numpy(), zv_e.softmax(1).numpy())
    save_split_npz(OUT, f"{prefix}_calibration", data["ids"][cal], y[cal], data["xy"][cal], data["blocks"][cal], zc_e.numpy(), zc_e.softmax(1).numpy())
    save_split_npz(OUT, f"{prefix}_test", data["ids"][te], y[te], data["xy"][te], data["blocks"][te], zt_e.numpy(), zt_e.softmax(1).numpy())
    save_split_npz(OUT, f"{prefix}_blind", bl["id"], bl["y"], bl["xy"], bl["block_id"], zb_e.numpy(), zb_e.softmax(1).numpy(),
                   extra=dict(conf=bl["conf"], weights=bl["weights"]))
    return dict(seeds=seed_stats, val_ens=rep_e), zv_e.softmax(1).numpy()


def main():
    assert torch.cuda.is_available()
    device = "cuda"
    log("GPU", torch.cuda.get_device_name(), "torch", torch.__version__)
    root = Path("/kaggle/input")
    data = load_v2_21x21(root, load_blind=True)
    save_roles(OUT, data)
    extra = load_v21_extra(root)
    bl = data["blind"]

    A_np, B_np, _, _ = build_fp16_stack(
        data["X21"], extra["t6_s"], extra["re9_s"], extra["rad8_s"],
        data["tr"], mode="full56", out_dir=OUT,
        x33_b=bl["X21"], t6_b=extra["t6_b"], re9_b=extra["re9_b"], rad8_b=extra["rad8_b"],
    )
    A, B = torch.from_numpy(A_np), torch.from_numpy(B_np)
    data["X21"] = None
    data["blind"]["X21"] = None
    extra.clear()

    summary = {"channels": 92, "split_fingerprint": data["fingerprint"]}
    r_c, p_c = run_3seed("conv56_3s", lambda: CenterConvNeXtSE(92, 160, 10, 0.06), A, B, data, device)
    summary["conv56_3s"] = r_c
    r_d, p_d = run_3seed("dynlocal56_3s", lambda: DynamicLocalV21(92, 128, 10, 0.06), A, B, data, device)
    summary["dynlocal56_3s"] = r_d

    rep_b = val_report_only(data["y"][data["va"]], 0.5 * (p_c + p_d), label="C3_BLEND_50_50")
    summary["blend_50_50_val"] = rep_b
    (OUT / "val_summary.json").write_text(json.dumps(summary, indent=2))
    log("FINISHED c3_full163", round(r_c["val_ens"]["macro_f1"], 4), round(r_d["val_ens"]["macro_f1"], 4), round(rep_b["macro_f1"], 4))


if __name__ == "__main__":
    main()
