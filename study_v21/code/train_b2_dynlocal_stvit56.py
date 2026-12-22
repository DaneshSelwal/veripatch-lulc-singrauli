"""Job B2: Full 56-band / 92-ch DynamicLocalV21 (5-fold train-CV) + STFactorViT56 (3-fold train-CV).

Attaches daneshselwal/singrauli-v21-extra-terrain & daneshjangra/singrauli-v21-extra-stac.
Uses weight_pow=0.50 (1/sqrt(n)), Dropout2d(0.08), wd=0.05, EMA, D4 + ±1 px shift + MixUp, TTAx8.
STRICT ANTI-LEAKAGE: Zero outer validation early stopping; logs ONLY outer validation metrics.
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
        return x * (x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep) / keep)


class LocalFilter(nn.Module):
    """V2 DynamicLocal content-adaptive 3x3 spatial filter, upgraded to full 21x21 resolution."""
    def __init__(self, c):
        super().__init__()
        self.weights = nn.Sequential(
            nn.Conv2d(c, c, 5, padding=2, groups=c),
            nn.BatchNorm2d(c),
            nn.GELU(),
            nn.Conv2d(c, 4 * 9, 1),
        )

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
        self.ff = nn.Sequential(
            nn.Conv2d(c, c * 3, 1), nn.GELU(), GRN(c * 3), nn.Conv2d(c * 3, c, 1), SEBlock(c)
        )
        self.gamma = nn.Parameter(1e-2 * torch.ones(1, c, 1, 1))
        self.dp = DropPath(dp)

    def forward(self, x):
        return x + self.dp(self.gamma * self.ff(self.norm(self.mix(x))))


def multiscale_center_pool(fmap):
    c_mid = fmap[:, :, 10, 10]
    core = fmap[:, :, 8:13, 8:13]
    core_mean = core.mean((2, 3))
    core_max = core.amax((2, 3))
    mid_mean = fmap[:, :, 5:16, 5:16].mean((2, 3))
    full_mean = fmap.mean((2, 3))
    ring_mean = (fmap.sum((2, 3)) - core.sum((2, 3))) / float(21 * 21 - 25)
    return torch.cat([c_mid, core_mean, core_max, mid_mean, full_mean, core_mean - ring_mean], dim=1)


class DynamicLocalV21(nn.Module):
    def __init__(self, in_ch=92, c=128, n_classes=10, ch_drop=0.08):
        super().__init__()
        self.ch_drop = nn.Dropout2d(ch_drop)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.GELU(),
        )
        dps = np.linspace(0.0, 0.12, 5).tolist()
        self.blocks = nn.Sequential(*[DynResBlock(c, dynamic=(i % 2 == 0), dp=dps[i]) for i in range(5)])
        self.head = nn.Sequential(
            nn.LayerNorm(c * 6), nn.Dropout(0.32),
            nn.Linear(c * 6, 256), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.head(multiscale_center_pool(self.blocks(self.stem(self.ch_drop(x)))))


class TxBlock(nn.Module):
    def __init__(self, dim, heads=4, mlp_r=3, dp=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.heads = heads
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_r), nn.GELU(), nn.Dropout(0.1), nn.Linear(dim * mlp_r, dim))
        self.dp = DropPath(dp)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind()
        z = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        x = x + self.dp(self.proj(z))
        return x + self.dp(self.mlp(self.n2(x)))


class STFactorViT56(nn.Module):
    """3-season x 20ch Temporal Attention + 32ch static/DEM/delta/SAR branch + odd 11x11 ViT."""
    def __init__(self, n_classes=10, ch_drop=0.08):
        super().__init__()
        pm_list = list(range(0, 10)) + [54, 55, 56, 81, 82, 42, 63, 66, 69, 45]
        rb_list = list(range(10, 20)) + [57, 58, 59, 83, 84, 43, 64, 67, 70, 46]
        sm_list = list(range(20, 30)) + [60, 61, 62, 85, 86, 44, 65, 68, 71, 47]
        st_list = [30, 31, 32] + list(range(33, 42)) + [48, 49, 50, 51, 52, 53, 72, 73, 74] + list(range(75, 81)) + [87, 88, 89, 90, 91]
        assert len(pm_list) == 20 and len(rb_list) == 20 and len(sm_list) == 20 and len(st_list) == 32
        assert sorted(pm_list + rb_list + sm_list + st_list) == list(range(92))

        self.register_buffer("pm_idx", torch.tensor(pm_list))
        self.register_buffer("rb_idx", torch.tensor(rb_list))
        self.register_buffer("sm_idx", torch.tensor(sm_list))
        self.register_buffer("st_idx", torch.tensor(st_list))
        self.ch_drop = nn.Dropout2d(ch_drop)

        self.s_stem = nn.Sequential(
            nn.Conv2d(20, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
        )
        self.t_pos = nn.Parameter(0.02 * torch.randn(1, 3, 64))
        self.t_attn = TxBlock(64, heads=4, mlp_r=2, dp=0.05)

        self.st_stem = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
            DynResBlock(64, dynamic=False, dp=0.05),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(64 * 4, 128, 1, bias=False), nn.BatchNorm2d(128), nn.GELU(),
            DynResBlock(128, dynamic=False, dp=0.05),
        )
        self.down = nn.Sequential(nn.Conv2d(128, 128, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(128), nn.GELU())
        self.pos11 = nn.Parameter(0.02 * torch.randn(1, 121, 128))
        self.vit = nn.Sequential(*[TxBlock(128, heads=4, mlp_r=3, dp=float(d)) for d in np.linspace(0.02, 0.14, 4)])
        self.head = nn.Sequential(
            nn.LayerNorm(128 * 6), nn.Dropout(0.32),
            nn.Linear(128 * 6, 256), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        x = self.ch_drop(x)
        b = x.shape[0]
        seasons = torch.stack([
            self.s_stem(x.index_select(1, self.pm_idx)),
            self.s_stem(x.index_select(1, self.rb_idx)),
            self.s_stem(x.index_select(1, self.sm_idx)),
        ], dim=1)
        seq = seasons.permute(0, 3, 4, 1, 2).reshape(b * 441, 3, 64) + self.t_pos
        s_flat = self.t_attn(seq).reshape(b, 21, 21, 3, 64).permute(0, 3, 4, 1, 2).reshape(b, 192, 21, 21)
        fmap = self.fuse(torch.cat([s_flat, self.st_stem(x.index_select(1, self.st_idx))], dim=1))
        c_mid = fmap[:, :, 10, 10]
        core = fmap[:, :, 8:13, 8:13]
        core_mean = core.mean((2, 3))
        core_max = core.amax((2, 3))
        tok = self.vit(self.down(fmap).flatten(2).transpose(1, 2) + self.pos11)
        return self.head(torch.cat([c_mid, core_mean, core_max, tok[:, 60], tok.mean(1), core_mean - tok.mean(1)], dim=1))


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


def fit_fold(tag, model_fn, A, f_tr, f_va, y, seed, device, epochs=36, patience=10, bs=128, wd=0.05):
    seed_all(seed)
    Y = torch.from_numpy(y).to(device)
    cnts = np.bincount(y[f_tr], minlength=10).astype(np.float64)
    w = torch.tensor((cnts.mean() / cnts) ** 0.50, dtype=torch.float32, device=device)

    model = model_fn().to(device)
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
        if ep in (1, 5, 10, 15, 20, 25, 30, epochs) or cf1 == best_f1:
            log(tag, f"ep={ep:02d} raw={f1r:.4f} ema={f1e:.4f} best={best_f1:.4f}({best_tag}@{best_ep}) {time.monotonic()-t0:.1f}s")
        if ep - best_ep >= patience and ep >= 18:
            log(f"EARLY_STOP {tag} ep={ep} best_ep={best_ep} best={best_f1:.4f}")
            break

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    return model, best_ep, best_tag, best_f1


def run_cv_family(prefix, model_fn, folds, A, B, data, device, epochs, patience, bs=128):
    va, cal, te = data["va"], data["cal"], data["te"]
    y, bl = data["y"], data["blind"]
    bl_idx = np.arange(len(bl["y"]))
    s_va = torch.zeros((len(va), 10), dtype=torch.float32)
    s_cal = torch.zeros((len(cal), 10), dtype=torch.float32)
    s_te = torch.zeros((len(te), 10), dtype=torch.float32)
    s_bl = torch.zeros((len(bl["y"]), 10), dtype=torch.float32)
    fstats = []
    for fi, (f_tr, f_va) in enumerate(folds):
        ftag = f"{prefix}_f{fi}"
        mod, bep, btag, bf1_in = fit_fold(ftag, model_fn, A, f_tr, f_va, y, SEED + 200 + fi, device, epochs=epochs, patience=patience, bs=bs)
        zv = predict_tta(mod, A, va, device, tta=8)
        frep = val_report_only(y[va], zv.softmax(1).numpy(), label=f"{ftag}_OUTER_VAL")
        s_va += zv
        s_cal += predict_tta(mod, A, cal, device, tta=8)
        s_te += predict_tta(mod, A, te, device, tta=8)
        s_bl += predict_tta(mod, B, bl_idx, device, tta=8)
        fstats.append(dict(fold=fi, inner_f1=round(bf1_in, 4), best_ep=bep, best_tag=btag, outer_val=frep))
        del mod
        torch.cuda.empty_cache()

    n_f = float(len(folds))
    zv_e, zc_e, zt_e, zb_e = s_va / n_f, s_cal / n_f, s_te / n_f, s_bl / n_f
    rep = val_report_only(y[va], zv_e.softmax(1).numpy(), label=f"{prefix.upper()}_ENS_TTA8")
    save_split_npz(OUT, f"{prefix}_validation", data["ids"][va], y[va], data["xy"][va], data["blocks"][va], zv_e.numpy(), zv_e.softmax(1).numpy())
    save_split_npz(OUT, f"{prefix}_calibration", data["ids"][cal], y[cal], data["xy"][cal], data["blocks"][cal], zc_e.numpy(), zc_e.softmax(1).numpy())
    save_split_npz(OUT, f"{prefix}_test", data["ids"][te], y[te], data["xy"][te], data["blocks"][te], zt_e.numpy(), zt_e.softmax(1).numpy())
    save_split_npz(OUT, f"{prefix}_blind", bl["id"], bl["y"], bl["xy"], bl["block_id"], zb_e.numpy(), zb_e.softmax(1).numpy(),
                   extra=dict(conf=bl["conf"], weights=bl["weights"]))
    return dict(folds=fstats, val_ens=rep), zv_e.softmax(1).numpy()


def main():
    assert torch.cuda.is_available()
    device = "cuda"
    log("GPU", torch.cuda.get_device_name(), "torch", torch.__version__)
    root = Path("/kaggle/input")
    data = load_v2_21x21(root, load_blind=True)
    save_roles(OUT, data)
    extra = load_v21_extra(root)
    tr, va = data["tr"], data["va"]
    bl = data["blind"]

    A_np, B_np, _, _ = build_fp16_stack(
        data["X21"], extra["t6_s"], extra["re9_s"], extra["rad8_s"],
        tr, mode="full56", out_dir=OUT,
        x33_b=bl["X21"], t6_b=extra["t6_b"], re9_b=extra["re9_b"], rad8_b=extra["rad8_b"],
    )
    A = torch.from_numpy(A_np)
    B = torch.from_numpy(B_np)
    data["X21"] = None
    data["blind"]["X21"] = None
    extra.clear()

    folds5 = make_block_kfold(data["blocks"], data["y"], tr, n_splits=5, seed=SEED)
    folds3 = make_block_kfold(data["blocks"], data["y"], tr, n_splits=3, seed=SEED + 1)

    summary = {"channels": 92, "split_fingerprint": data["fingerprint"]}
    r_dyn, p_dyn = run_cv_family("cv5_dynlocal56", lambda: DynamicLocalV21(92, 128, 10, 0.08), folds5, A, B, data, device, epochs=36, patience=10, bs=128)
    summary["cv5_dynlocal56"] = r_dyn
    r_vit, p_vit = run_cv_family("cv3_stvit56", lambda: STFactorViT56(10, 0.08), folds3, A, B, data, device, epochs=34, patience=9, bs=128)
    summary["cv3_stvit56"] = r_vit

    blend_rep = val_report_only(data["y"][va], 0.5 * (p_dyn + p_vit), label="B2_BLEND_50_50")
    summary["blend_50_50_val"] = blend_rep
    (OUT / "val_summary.json").write_text(json.dumps(summary, indent=2))
    log("FINISHED b2_dynvit56",
        round(r_dyn["val_ens"]["macro_f1"], 4),
        round(r_vit["val_ens"]["macro_f1"], 4),
        round(blend_rep["macro_f1"], 4))


if __name__ == "__main__":
    main()
