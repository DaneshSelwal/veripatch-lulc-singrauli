"""Job C5: Full-163-block 3-seed ensembles (42, 43, 44) on pure GEE V2 + DEM 60 ch (NO STAC bias!), TTAx8.

Direct multi-seed upgrade of centerconv39 (our #1 single Macro F1 model: 81.20% F1, OB 85.6%, Ash 72.4%!)
and stvit39 (80.61% OA, now with weight_pow=0.50 to protect rare classes!):
  1. CenterConvNeXtSE (in_ch=60, c=128, w=0.50, 3 seeds 42/43/44, EMA, TTAx8)
  2. STFactorViT39    (in_ch=60, w=0.50, 3 seeds 42/43/44, EMA, TTAx8)
STRICT ANTI-LEAKAGE: Logs ONLY validation metrics; exports centerconv39_3s_* and stvit39_3s_* .npz silently.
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
    EXPECTED_FP,
    compute_phys21_chunk,
    load_v2_21x21,
    log,
    one,
    save_roles,
    save_split_npz,
    seed_all,
    val_report_only,
)

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
IN_CH = 60  # 33 base + 21 physical + 6 DEM terrain


class SEBlock(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c // r, 1), nn.GELU(), nn.Conv2d(c // r, c, 1), nn.Sigmoid(),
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
    def __init__(self, in_ch=IN_CH, c=128, n_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.GELU(),
        )
        ks = [3, 7, 3, 7, 5, 7]
        dps = np.linspace(0.0, 0.12, len(ks)).tolist()
        self.blocks = nn.Sequential(*[ConvNeXtSEBlock(c, k=k, dp=dp) for k, dp in zip(ks, dps)])
        self.head = nn.Sequential(
            nn.LayerNorm(c * 6), nn.Dropout(0.30), nn.Linear(c * 6, 256), nn.GELU(), nn.Dropout(0.20), nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.head(multiscale_center_pool(self.blocks(self.stem(x))))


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


class STFactorViT39(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.register_buffer("pm_idx", torch.tensor(list(range(0, 10)) + [42, 45, 48]))
        self.register_buffer("rb_idx", torch.tensor(list(range(10, 20)) + [43, 46, 49]))
        self.register_buffer("sm_idx", torch.tensor(list(range(20, 30)) + [44, 47, 50]))
        self.register_buffer("st_idx", torch.tensor([30, 31, 32] + list(range(33, 42)) + [51, 52, 53] + list(range(54, 60))))

        self.s_stem = nn.Sequential(
            nn.Conv2d(13, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
        )
        self.t_pos = nn.Parameter(0.02 * torch.randn(1, 3, 64))
        self.t_attn = TxBlock(64, heads=4, mlp_r=2, dp=0.05)
        self.st_stem = nn.Sequential(
            nn.Conv2d(21, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
            ConvNeXtSEBlock(64, k=5, dp=0.05),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(64 * 4, 128, 1, bias=False), nn.BatchNorm2d(128), nn.GELU(),
            ConvNeXtSEBlock(128, k=3, dp=0.05),
        )
        self.down = nn.Sequential(nn.Conv2d(128, 128, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(128), nn.GELU())
        self.pos11 = nn.Parameter(0.02 * torch.randn(1, 121, 128))
        self.vit = nn.Sequential(*[TxBlock(128, heads=4, mlp_r=3, dp=float(d)) for d in np.linspace(0.02, 0.12, 4)])
        self.head = nn.Sequential(
            nn.LayerNorm(128 * 6), nn.Dropout(0.30), nn.Linear(128 * 6, 256), nn.GELU(), nn.Dropout(0.20), nn.Linear(256, n_classes),
        )

    def forward(self, x):
        b = x.shape[0]
        seasons = torch.stack([
            self.s_stem(x.index_select(1, self.pm_idx)),
            self.s_stem(x.index_select(1, self.rb_idx)),
            self.s_stem(x.index_select(1, self.sm_idx)),
        ], dim=1)
        seq = seasons.permute(0, 3, 4, 1, 2).reshape(b * 441, 3, 64) + self.t_pos
        s_flat = self.t_attn(seq).reshape(b, 21, 21, 3, 64).permute(0, 3, 4, 1, 2).reshape(b, 192, 21, 21)
        st = self.st_stem(x.index_select(1, self.st_idx))
        fmap = self.fuse(torch.cat([s_flat, st], dim=1))
        c_mid = fmap[:, :, 10, 10]
        core = fmap[:, :, 8:13, 8:13]
        core_mean = core.mean((2, 3))
        core_max = core.amax((2, 3))
        tok = self.vit(self.down(fmap).flatten(2).transpose(1, 2) + self.pos11)
        vit_center = tok[:, 60]
        vit_mean = tok.mean(1)
        return self.head(torch.cat([c_mid, core_mean, core_max, vit_center, vit_mean, core_mean - vit_mean], dim=1))


def fit_scaler_60(X21, T6, tr_idx, out_dir, chunk=4096):
    cnt = np.zeros(IN_CH, dtype=np.float64)
    s1 = np.zeros(IN_CH, dtype=np.float64)
    s2 = np.zeros(IN_CH, dtype=np.float64)
    for s in range(0, len(tr_idx), chunk):
        ix = tr_idx[s:s + chunk]
        b33 = X21[ix].astype(np.float32)
        p21 = compute_phys21_chunk(b33)
        t6 = T6[ix].astype(np.float32)
        blk = np.concatenate([b33, p21, t6], axis=-1).reshape(-1, IN_CH).astype(np.float64)
        valid = np.isfinite(blk)
        cnt += valid.sum(axis=0)
        z = np.where(valid, blk, 0.0)
        s1 += z.sum(axis=0)
        s2 += (z * z).sum(axis=0)
    mu = s1 / np.maximum(cnt, 1.0)
    sd = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1.0) - mu * mu, 0.0))
    assert np.isfinite(mu).all() and np.isfinite(sd).all()
    sd = np.where(sd < 1e-6, 1.0, sd)
    np.savez(Path(out_dir) / "scaler60.npz", mean=mu, std=sd, valid_count=cnt)
    return mu.astype(np.float32), sd.astype(np.float32)


def build_fp16_60(X21, T6, mu, sd, chunk=4096):
    n = len(X21)
    out = np.empty((n, IN_CH, 21, 21), dtype=np.float16)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        b33 = X21[s:e].astype(np.float32)
        p21 = compute_phys21_chunk(b33)
        t6 = T6[s:e].astype(np.float32)
        full = np.concatenate([b33, p21, t6], axis=-1)
        full -= mu
        full /= sd
        np.nan_to_num(full, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(full, -10.0, 10.0, out=full)
        out[s:e] = full.transpose(0, 3, 1, 2).astype(np.float16)
    return torch.from_numpy(out)


def augment_d4_and_shift(x, rng):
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


def run_3seed(prefix, model_fn, A, B, data, device, epochs=45, patience=12, bs=128):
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
        opt = torch.optim.AdamW(model.parameters(), lr=9e-4, weight_decay=0.04)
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
                xb = augment_d4_and_shift(A[ix].to(device, dtype=torch.float32, non_blocking=True), rng)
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

            zr = predict_tta(model, A, va, device, tta=1)
            f1r = float(f1_score(y[va], zr.argmax(1).numpy(), average="macro", zero_division=0))
            ze = predict_tta(ema, A, va, device, tta=1)
            f1e = float(f1_score(y[va], ze.argmax(1).numpy(), average="macro", zero_division=0))
            cf1, cmod, ctag = (f1e, ema, "ema") if f1e >= f1r else (f1r, model, "raw")
            if cf1 > best_f1:
                best_f1, best_ep, best_tag = cf1, ep, ctag
                torch.save(cmod.state_dict(), ckpt)
            if ep in (1, 5, 10, 15, 20, 25, 30, 35, epochs) or cf1 == best_f1:
                log(tag, f"ep={ep:02d} raw={f1r:.4f} ema={f1e:.4f} best={best_f1:.4f}({best_tag}@{best_ep}) {time.monotonic()-t0:.1f}s")
            if ep - best_ep >= patience and ep >= 20:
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

    tmeta = json.loads(one(root, "terrain6_meta.json").read_text())
    assert tmeta["split_fingerprint"] == EXPECTED_FP
    T6_sites = np.load(one(root, "terrain6_sites.npy"))
    T6_blind = np.load(one(root, "terrain6_blind.npy"))
    assert T6_sites.shape == (46114, 21, 21, 6) and T6_blind.shape == (510, 21, 21, 6)
    assert np.isfinite(T6_sites).all() and np.isfinite(T6_blind).all()
    log("TERRAIN6_VERIFIED", T6_sites.shape, T6_blind.shape)

    mu, sd = fit_scaler_60(data["X21"], T6_sites, data["tr"], OUT)
    A = build_fp16_60(data["X21"], T6_sites, mu, sd)
    B = build_fp16_60(data["blind"]["X21"], T6_blind, mu, sd)
    data["X21"] = None
    data["blind"]["X21"] = None
    del T6_sites, T6_blind
    log("TENSORS_60CH_READY", tuple(A.shape), tuple(B.shape))

    summary = {"channels": IN_CH, "split_fingerprint": data["fingerprint"]}
    r_c, p_c = run_3seed("centerconv39_3s", lambda: CenterConvNeXtSE(IN_CH, 128, 10), A, B, data, device)
    summary["centerconv39_3s"] = r_c
    r_v, p_v = run_3seed("stvit39_3s", lambda: STFactorViT39(10), A, B, data, device)
    summary["stvit39_3s"] = r_v

    rep_b = val_report_only(data["y"][data["va"]], 0.5 * (p_c + p_v), label="C5_MS39_3S_BLEND_50_50")
    summary["blend_50_50_val"] = rep_b
    (OUT / "val_summary.json").write_text(json.dumps(summary, indent=2))
    log("FINISHED c5_ms39_3s", round(r_c["val_ens"]["macro_f1"], 4), round(r_v["val_ens"]["macro_f1"], 4), round(rep_b["macro_f1"], 4))


if __name__ == "__main__":
    main()
