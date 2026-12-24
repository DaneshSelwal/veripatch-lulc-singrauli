"""V2.3 Method 1A: Seed-42 screen of CB-Focal, Confused-Pair Margin & Semi-Hard OHEM on DynamicLocalV21 (92 ch).

2x T4 GPU parallel (falls back to sequential on 1 GPU):
  GPU 0: ce_base, cb_focal_g15, focal_pair_margin
  GPU 1: ohem_pair_mine, focal_ohem_paste50

STRICT ANTI-LEAKAGE: load_v2_21x21(root, load_blind=False); ZERO test/blind/calibration touched!
Evaluates strictly on val (4,399), val_gold (84), val_pasted (4,399), and 3 confused-pair F1s.
"""
import argparse
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from v21_common import EXPECTED_FP, NAMES, load_v2_21x21, log, one, save_split_npz, seed_all
from v21_features56 import build_fp16_stack, load_v21_extra

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path("/tmp/v23_m1_dyn_mmap")
SEED = 42
TERRAIN_SLICE = slice(75, 81)
PARTNER = {1: 2, 2: 1, 3: 4, 4: 3, 7: 8, 8: 7}  # Dense<->Open, Crop<->Fallow, Mining<->OB

CONFIGS = {
    "ce_base":            dict(loss="ce",         p_paste=0.0, ohem=False),
    "cb_focal_g15":       dict(loss="cb_focal",   p_paste=0.0, ohem=False),
    "focal_pair_margin":  dict(loss="focal_pair", p_paste=0.0, ohem=False),
    "ohem_pair_mine":     dict(loss="ohem_pair",  p_paste=0.0, ohem=True),
    "focal_ohem_paste50": dict(loss="ohem_pair",  p_paste=0.5, ohem=True),
}
GPU_ASSIGN = [
    ["ce_base", "cb_focal_g15", "focal_pair_margin"],
    ["ohem_pair_mine", "focal_ohem_paste50"],
]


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


def make_context_paste_mask(rng):
    yy, xx = np.mgrid[0:21, 0:21]
    dy = np.maximum(0, np.maximum(8 - yy, yy - 12)).astype(np.float32)
    dx = np.maximum(0, np.maximum(8 - xx, xx - 12)).astype(np.float32)
    bt, bb, bl, br = [float(rng.uniform(0.0, 2.0)) for _ in range(4)]
    ang = np.arctan2(yy - 10.0, xx - 10.0)
    wob = float(rng.uniform(0.0, 0.55)) * np.sin(2 * ang + float(rng.uniform(0, 2 * np.pi)))
    rad = np.sqrt((dy / np.where(yy < 8, bt + 0.5, bb + 0.5)) ** 2 +
                  (dx / np.where(xx < 8, bl + 0.5, br + 0.5)) ** 2)
    inner = (rad <= (1.0 + 0.25 * wob)) | ((yy >= 8) & (yy <= 12) & (xx >= 8) & (xx <= 12))
    inner &= (dy <= 2) & (dx <= 2)
    dil = inner.copy()
    dil[1:, :] |= inner[:-1, :]
    dil[:-1, :] |= inner[1:, :]
    dil[:, 1:] |= inner[:, :-1]
    dil[:, :-1] |= inner[:, 1:]
    alpha = np.zeros((21, 21), dtype=np.float32)
    alpha[dil] = 0.5
    alpha[inner] = 1.0
    alpha[8:13, 8:13] = 1.0
    return alpha


def build_class_pools(idx, y):
    return {c: idx[y[idx] != c] for c in range(10)}


def paste_sanity_gate(A_np, y, tr_idx, by_cls_tr):
    rng = np.random.default_rng(SEED + 101)
    picks = rng.choice(tr_idx, size=8, replace=False)
    non_terr = [c for c in range(A_np.shape[1]) if c < 75 or c >= 81]
    for idx in picks:
        orig = A_np[idx].astype(np.float32)
        yi = int(y[idx])
        di = int(rng.choice(by_cls_tr[yi]))
        yd = int(y[di])
        donor = A_np[di].astype(np.float32)
        a = make_context_paste_mask(rng)
        pasted = a[None] * orig + (1.0 - a[None]) * donor
        pasted[TERRAIN_SLICE] = 0.0
        cd = float(np.max(np.abs(pasted[non_terr, 8:13, 8:13] - orig[non_terr, 8:13, 8:13])))
        ta = float(np.max(np.abs(pasted[TERRAIN_SLICE])))
        od = float(np.mean(np.abs(pasted[non_terr, 0:3, 0:3] - orig[non_terr, 0:3, 0:3])))
        assert cd == 0.0 and ta == 0.0 and yd != yi and od > 0.02, f"SANITY FAIL cd={cd} ta={ta} yd={yd} od={od}"
    (OUT / "paste_sanity_report.json").write_text(json.dumps({"status": "PASS", "n_checked": 8}, indent=2))
    log("PASTE_SANITY_GATE PASS (8/8 checked, core_diff=0.0, terr_abs=0.0)")


def augment_d4_and_noise(x, rng):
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


def apply_paste_batch(xb, yb_np, A_cpu, by_cls_tr, rng, p_paste):
    if p_paste <= 0.0:
        return xb
    sel = np.flatnonzero(rng.random(len(xb)) < p_paste)
    if len(sel) == 0:
        return xb
    donors = np.array([int(rng.choice(by_cls_tr[int(yb_np[i])])) for i in sel], dtype=np.int64)
    masks = np.stack([make_context_paste_mask(rng) for _ in sel], axis=0)
    dx = A_cpu[donors].to(xb.device, dtype=xb.dtype, non_blocking=True)
    am = torch.from_numpy(masks).to(xb.device, dtype=xb.dtype).unsqueeze(1)
    st = torch.from_numpy(sel).to(xb.device)
    mixed = am * xb[st] + (1.0 - am) * dx
    mixed[:, TERRAIN_SLICE] = 0.0
    xb = xb.clone()
    xb[st] = mixed
    return xb


def compute_cb_weights(cnts, beta=0.999, device="cuda"):
    eff = 1.0 - np.power(beta, cnts.astype(np.float64))
    w = (1.0 - beta) / np.maximum(eff, 1e-12)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=device)


def make_partner_tensors(device):
    p_idx = torch.tensor([PARTNER.get(c, c) for c in range(10)], dtype=torch.long, device=device)
    p_msk = torch.tensor([1.0 if c in PARTNER else 0.0 for c in range(10)], dtype=torch.float32, device=device)
    return p_idx, p_msk


def loss_fn(logits, yb, mode, w_ce, w_cb, p_idx, p_msk, sample_w=None):
    z = logits.float()
    if mode == "ce":
        return F.cross_entropy(z, yb, weight=w_ce, label_smoothing=0.02)
    gamma = 1.5 if mode in ("cb_focal", "focal_pair") else 1.0
    ce_raw = F.cross_entropy(z, yb, weight=w_cb, label_smoothing=0.02, reduction="none")
    with torch.no_grad():
        probs = F.softmax(z, dim=1)
        pt = probs.gather(1, yb.unsqueeze(1)).squeeze(1).clamp(1e-4, 1.0)
        mod = (1.0 - pt).pow(gamma)
    l_vec = mod * ce_raw
    if mode in ("focal_pair", "ohem_pair"):
        alpha_p = 0.35 if mode == "focal_pair" else 0.25
        py = p_idx[yb]
        pm = p_msk[yb]
        zy = z.gather(1, yb.unsqueeze(1)).squeeze(1)
        zp = z.gather(1, py.unsqueeze(1)).squeeze(1)
        l_pair = F.softplus(zp - zy + 0.5) * pm
        l_vec = l_vec + alpha_p * l_pair
    if sample_w is not None:
        sw = sample_w / sample_w.mean().clamp(min=1e-6)
        l_vec = l_vec * sw
    return l_vec.mean()


@torch.no_grad()
def predict_tta(model, tensor, idx, device, tta=8, bs=256):
    model.eval()
    views = [(0, False)] if tta == 1 else [(k, f) for k in range(4) for f in (False, True)]
    chunks = []
    for s in range(0, len(idx), bs):
        xb = tensor[idx[s:s + bs]].to(device, dtype=torch.float32, non_blocking=True)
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


@torch.no_grad()
def compute_ohem_weights(model, A_cpu, tr_idx, y_np, device, p_idx, bs=256):
    z = predict_tta(model, A_cpu, tr_idx, device, tta=1, bs=bs)
    probs = F.softmax(z, dim=1).numpy()
    yt = y_np[tr_idx]
    ar = np.arange(len(yt))
    p_true = probs[ar, yt]
    p_idx_np = p_idx.cpu().numpy()
    p_part = np.where([c in PARTNER for c in yt], probs[ar, p_idx_np[yt]], 0.0)
    # Semi-hard guard: down-weight ultra-low p_true (<0.03) likely label noise
    mw = np.where(p_true >= 0.03, np.clip(1.0 + 1.2 * (1.0 - p_true) + 2.0 * p_part, 0.6, 3.2), 0.7).astype(np.float64)
    mw /= mw.mean()
    return mw


def update_ema(ema, model, decay=0.995):
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm, alpha=1.0 - decay)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)


def eval_metrics(logits, y_true):
    probs = logits.softmax(1).numpy()
    pred = probs.argmax(1)
    nll = float(-np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)).mean())
    f1c = f1_score(y_true, pred, labels=list(range(10)), average=None, zero_division=0)
    cm = confusion_matrix(y_true, pred, labels=list(range(10)))
    return dict(
        n=int(len(y_true)),
        oa=round(float(accuracy_score(y_true, pred)), 5),
        macro_f1=round(float(f1c.mean()), 5),
        nll=round(nll, 5),
        pair_forest_f1=round(float(0.5 * (f1c[1] + f1c[2])), 5),
        pair_mining_f1=round(float(0.5 * (f1c[7] + f1c[8])), 5),
        pair_crop_f1=round(float(0.5 * (f1c[3] + f1c[4])), 5),
        pair_err_forest=int(cm[1, 2] + cm[2, 1]),
        pair_err_mining=int(cm[7, 8] + cm[8, 7]),
        pair_err_crop=int(cm[3, 4] + cm[4, 3]),
    )


def run_worker(cnames):
    device = "cuda"
    A = torch.from_numpy(np.load(CACHE / "A.npy"))
    V_pasted = torch.from_numpy(np.load(CACHE / "V_pasted.npy"))
    meta = json.loads((CACHE / "meta.json").read_text())
    tr = np.load(CACHE / "tr.npy")
    va = np.load(CACHE / "va.npy")
    y = np.load(CACHE / "y.npy")
    ids_va = np.load(CACHE / "ids_va.npy")
    xy_va = np.load(CACHE / "xy_va.npy")
    blk_va = np.load(CACHE / "blk_va.npy")
    va_gold_mask = np.char.startswith(ids_va.astype(str), "gold:")
    by_cls_tr = build_class_pools(tr, y)

    Y = torch.from_numpy(y).to(device)
    cnts = np.bincount(y[tr], minlength=10).astype(np.float64)
    w_ce = torch.tensor((cnts.mean() / cnts) ** 0.50, dtype=torch.float32, device=device)
    w_cb = compute_cb_weights(cnts, beta=0.999, device=device)
    p_idx, p_msk = make_partner_tensors(device)
    log(f"WORKER {cnames} | w_cb={[round(float(x), 3) for x in w_cb.cpu()]} | dev={torch.cuda.get_device_name()}")

    epochs, patience, bs = 38, 11, 128
    va_all_idx = np.arange(len(va))

    for cname in cnames:
        cfg = CONFIGS[cname]
        mode, p_paste, use_ohem = cfg["loss"], cfg["p_paste"], cfg["ohem"]
        seed_all(SEED)
        model = DynamicLocalV21(92, 128, 10, 0.06).to(device)
        ema = copy.deepcopy(model).eval()
        opt = torch.optim.AdamW(model.parameters(), lr=9e-4, weight_decay=0.05)
        scaler = torch.amp.GradScaler("cuda")
        rng = np.random.default_rng(SEED)
        ckpt = OUT / f"{cname}_s42.pt"
        best_f1, best_ep, best_tag = -1.0, 0, "raw"
        mine_w = np.ones(len(tr), dtype=np.float64)

        for ep in range(1, epochs + 1):
            t0 = time.monotonic()
            lr = 9e-4 * (ep / 3) if ep <= 3 else 9e-4 * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * (ep - 3) / max(1, epochs - 3))))
            for g in opt.param_groups:
                g["lr"] = lr

            if use_ohem and ep >= 5:
                mine_w = compute_ohem_weights(model, A, tr, y, device, p_idx)
                probs_s = 0.75 * np.full(len(tr), 1.0 / len(tr)) + 0.25 * (mine_w / mine_w.sum())
                order_pos = rng.choice(len(tr), size=len(tr), replace=True, p=probs_s)
            else:
                order_pos = rng.permutation(len(tr))

            model.train()
            for s in range(0, len(order_pos), bs):
                pos = order_pos[s:s + bs]
                ix = tr[pos]
                xb = A[ix].to(device, dtype=torch.float32, non_blocking=True)
                xb = apply_paste_batch(xb, y[ix], A, by_cls_tr, rng, p_paste)
                xb = augment_d4_and_noise(xb, rng)
                yb = Y[ix]
                sw = torch.tensor(mine_w[pos] ** 0.35, dtype=torch.float32, device=device) if (use_ohem and ep >= 5) else None

                opt.zero_grad(set_to_none=True)
                use_mix = (mode == "ce") and (ep <= epochs - 6) and (rng.random() < 0.25)
                with torch.autocast("cuda", dtype=torch.float16):
                    if use_mix:
                        lam = float(rng.beta(0.2, 0.2))
                        p2 = torch.randperm(len(xb), device=device)
                        z = model(lam * xb + (1.0 - lam) * xb[p2])
                        loss = lam * loss_fn(z, yb, mode, w_ce, w_cb, p_idx, p_msk) + (1.0 - lam) * loss_fn(z, yb[p2], mode, w_ce, w_cb, p_idx, p_msk)
                    else:
                        loss = loss_fn(model(xb), yb, mode, w_ce, w_cb, p_idx, p_msk, sample_w=sw)
                assert torch.isfinite(loss), f"NaN/Inf loss in {cname} ep={ep}"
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
            if ep in (1, 10, 20, 30, epochs) or cf1 == best_f1:
                log(f"{cname} ep={ep:02d} raw={f1r:.4f} ema={f1e:.4f} best={best_f1:.4f}({best_tag}@{best_ep}) {time.monotonic()-t0:.1f}s")
            if ep - best_ep >= patience and ep >= 18:
                log(f"EARLY_STOP {cname} ep={ep} best_ep={best_ep}")
                break

        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        zv = predict_tta(model, A, va, device, tta=8)
        zp = predict_tta(model, V_pasted, va_all_idx, device, tta=8)
        mv = eval_metrics(zv, y[va])
        mg = eval_metrics(zv[va_gold_mask], y[va][va_gold_mask])
        mp = eval_metrics(zp, y[va])
        save_split_npz(OUT, f"{cname}_s42_validation", ids_va, y[va], xy_va, blk_va, zv.numpy(), zv.softmax(1).numpy())
        save_split_npz(OUT, f"{cname}_s42_val_pasted", ids_va, y[va], xy_va, blk_va, zp.numpy(), zp.softmax(1).numpy())
        res = dict(
            config=cname, arch="DynamicLocalV21", seed=SEED,
            best_ep=best_ep, best_tag=best_tag,
            val=mv, val_gold=mg, val_pasted=mp,
            mean_3nll=round((mv["nll"] + mg["nll"] + mp["nll"]) / 3.0, 5),
        )
        (OUT / f"{cname}_s42_val_metrics.json").write_text(json.dumps(res, indent=2))
        log(f"DONE {cname:20s} | val={mv['oa']:.4f}/{mv['macro_f1']:.4f}(nll={mv['nll']:.4f}) | gold={mg['oa']:.4f} | past={mp['oa']:.4f} | F={mv['pair_forest_f1']:.3f} M={mv['pair_mining_f1']:.3f} C={mv['pair_crop_f1']:.3f}")
        del model, ema
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs="+", default=None)
    args = ap.parse_args()
    if args.worker is not None:
        run_worker(args.worker)
        return

    t_start = time.monotonic()
    assert torch.cuda.is_available()
    n_gpu = torch.cuda.device_count()
    log(f"PARENT v23_m1_dynlocal_s42 | gpus={n_gpu} | {torch.cuda.get_device_name(0)}")

    root = Path("/kaggle/input")
    data = load_v2_21x21(root, load_blind=False)
    assert data["fingerprint"] == EXPECTED_FP
    extra = load_v21_extra(root)
    tr, va, y = data["tr"], data["va"], data["y"]

    A_np, _, _, _ = build_fp16_stack(
        data["X21"], extra["t6_s"], extra["re9_s"], extra["rad8_s"],
        tr, mode="full56", out_dir=OUT, x33_b=None,
    )
    data["X21"] = None
    extra.clear()

    by_cls_tr = build_class_pools(tr, y)
    paste_sanity_gate(A_np, y, tr, by_cls_tr)

    # Deterministic val_pasted strictly from va + va donors
    rng_p = np.random.default_rng(SEED + 777)
    by_cls_va = build_class_pools(va, y)
    V_pasted = np.empty((len(va), A_np.shape[1], 21, 21), dtype=np.float16)
    for k, idx in enumerate(va):
        di = int(rng_p.choice(by_cls_va[int(y[idx])]))
        a = make_context_paste_mask(rng_p)
        px = a[None] * A_np[idx].astype(np.float32) + (1.0 - a[None]) * A_np[di].astype(np.float32)
        px[TERRAIN_SLICE] = 0.0
        V_pasted[k] = px.astype(np.float16)

    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / "A.npy", A_np)
    np.save(CACHE / "V_pasted.npy", V_pasted)
    np.save(CACHE / "tr.npy", tr)
    np.save(CACHE / "va.npy", va)
    np.save(CACHE / "y.npy", y)
    np.save(CACHE / "ids_va.npy", data["ids"][va])
    np.save(CACHE / "xy_va.npy", data["xy"][va])
    np.save(CACHE / "blk_va.npy", data["blocks"][va])
    (CACHE / "meta.json").write_text(json.dumps({"fp": EXPECTED_FP}))
    del A_np, V_pasted

    if n_gpu >= 2:
        procs = []
        for gi, cnames in enumerate(GPU_ASSIGN):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gi)
            log(f"LAUNCH GPU{gi}: {cnames}")
            procs.append((gi, subprocess.Popen([sys.executable, __file__, "--worker"] + cnames, env=env)))
        for gi, p in procs:
            rc = p.wait()
            assert rc == 0, f"Worker GPU{gi} failed with rc={rc}"
    else:
        log("SINGLE_GPU fallback: running all 5 configs sequentially")
        run_worker(list(CONFIGS.keys()))

    rows, cfgs = [], {}
    for cname in CONFIGS:
        d = json.loads((OUT / f"{cname}_s42_val_metrics.json").read_text())
        cfgs[cname] = d
        mv, mg, mp = d["val"], d["val_gold"], d["val_pasted"]
        rows.append(dict(
            config=cname, best_ep=d["best_ep"],
            val_oa=mv["oa"], val_f1=mv["macro_f1"], val_nll=mv["nll"],
            gold_oa=mg["oa"], gold_f1=mg["macro_f1"], gold_nll=mg["nll"],
            pasted_oa=mp["oa"], pasted_f1=mp["macro_f1"], pasted_nll=mp["nll"],
            mean_3nll=d["mean_3nll"],
            pair_forest_f1=mv["pair_forest_f1"], pair_mining_f1=mv["pair_mining_f1"], pair_crop_f1=mv["pair_crop_f1"],
            pair_err_forest=mv["pair_err_forest"], pair_err_mining=mv["pair_err_mining"], pair_err_crop=mv["pair_err_crop"],
        ))
    pd.DataFrame(rows).to_csv(OUT / "m1_dynlocal_s42_table.csv", index=False)
    summary = dict(
        status="COMPLETE_VAL_ONLY",
        arch="DynamicLocalV21",
        split_fingerprint=EXPECTED_FP,
        holdout_touched=False,
        configs=cfgs,
        elapsed_sec=round(time.monotonic() - t_start, 1),
    )
    (OUT / "m1_dynlocal_s42_summary.json").write_text(json.dumps(summary, indent=2))
    shutil.rmtree(CACHE, ignore_errors=True)
    log(f"FINISHED v23_m1_dynlocal_s42 in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
