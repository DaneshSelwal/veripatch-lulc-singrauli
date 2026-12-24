"""V2.3 Method 1B: Seed-42 screen of CB-Focal, Confused-Pair Margin & Semi-Hard OHEM on TerraMind v1 Base.

2x T4 GPU parallel (falls back to sequential on 1 GPU):
  GPU 0: cb_focal_g15, focal_pair_margin
  GPU 1: ohem_pair_mine, focal_ohem_paste50

STRICT ANTI-LEAKAGE: load_v2_21x21(root, load_blind=False); ZERO test/blind/calibration touched!
Evaluates strictly on val (4,399), val_gold (84), val_pasted (4,399), and 3 confused-pair F1s.
"""
import argparse
import importlib.metadata as md
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

if not importlib.util.find_spec("terratorch"):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "terratorch==1.2.17"])

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from terratorch.registry import BACKBONE_REGISTRY

from v21_common import EXPECTED_FP, compute_phys21_chunk, load_v2_21x21, log, save_split_npz, seed_all
from v21_features56 import compute_re_idx12_chunk, load_v21_extra

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path("/tmp/v23_m1_tm_mmap")
SEED = 42
AUX_CH = 27
S2_BAND_NAMES = [
    "BLUE", "GREEN", "RED", "RED_EDGE_1", "RED_EDGE_2",
    "RED_EDGE_3", "NIR_BROAD", "NIR_NARROW", "SWIR_1", "SWIR_2",
]
S2_MEAN = [1503.317, 1718.197, 1853.910, 2199.100, 2779.975, 2987.011, 3083.234, 3132.220, 2424.884, 1857.648]
S2_STD = [2141.107, 2038.973, 2134.138, 2085.321, 1889.926, 1820.257, 1871.918, 1753.829, 1434.261, 1334.311]
S1_MEAN = [-12.599, -20.293]
S1_STD = [5.195, 5.890]
PARTNER = {1: 2, 2: 1, 3: 4, 4: 3, 7: 8, 8: 7}

CONFIGS = {
    "cb_focal_g15":       dict(loss="cb_focal",   p_paste=0.0, ohem=False),
    "focal_pair_margin":  dict(loss="focal_pair", p_paste=0.0, ohem=False),
    "ohem_pair_mine":     dict(loss="ohem_pair",  p_paste=0.0, ohem=True),
    "focal_ohem_paste50": dict(loss="ohem_pair",  p_paste=0.5, ohem=True),
}
GPU_ASSIGN = [
    ["cb_focal_g15", "focal_pair_margin"],
    ["ohem_pair_mine", "focal_ohem_paste50"],
]


def build_inputs(x33, t6, re9, rad8, tr_idx):
    n = len(x33)
    s2 = np.empty((n, 3, 10, 21, 21), dtype=np.float16)
    s1 = np.empty((n, 3, 2, 21, 21), dtype=np.float16)
    aux = np.empty((n, AUX_CH, 21, 21), dtype=np.float32)
    m2 = np.array(S2_MEAN, np.float32)[None, :, None, None]
    sd2 = np.array(S2_STD, np.float32)[None, :, None, None]
    m1 = np.array(S1_MEAN, np.float32)[None, :, None, None]
    sd1 = np.array(S1_STD, np.float32)[None, :, None, None]
    with np.errstate(all="ignore"):
        for s in range(0, n, 4096):
            e = min(s + 4096, n)
            xb, rb, rdb, tb = x33[s:e].astype(np.float32), re9[s:e].astype(np.float32), rad8[s:e].astype(np.float32), t6[s:e].astype(np.float32)
            p21 = compute_phys21_chunk(xb)
            ri12 = compute_re_idx12_chunk(xb, rb)
            for si, off in enumerate((0, 10, 20)):
                arr = np.stack([
                    xb[..., off + 0], xb[..., off + 1], xb[..., off + 2], xb[..., off + 3],
                    rb[..., si * 3 + 0], rb[..., si * 3 + 1],
                    xb[..., off + 4], rb[..., si * 3 + 2],
                    xb[..., off + 5], xb[..., off + 6],
                ], axis=1) * 1e4
                s2[s:e, si] = np.clip(np.nan_to_num((arr - m2) / sd2, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0).astype(np.float16)
                sar = np.stack([rdb[..., si * 2 + 0], rdb[..., si * 2 + 1]], axis=1)
                s1[s:e, si] = np.clip(np.nan_to_num((sar - m1) / sd1, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0).astype(np.float16)
            aux[s:e] = np.concatenate([tb, rdb[..., 6:8], xb[..., 32:33], p21[..., 0:9], ri12[..., 0:9]], axis=-1).transpose(0, 3, 1, 2)
    fit = np.where(np.isfinite(aux[tr_idx]), aux[tr_idx], np.nan)
    aux_mu = np.nanmean(fit, axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
    aux_sd = np.nanstd(fit, axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
    aux_sd = np.where(aux_sd < 1e-6, 1.0, aux_sd)
    np.savez(OUT / "aux27_scaler.npz", mean=aux_mu, std=aux_sd)
    aux = np.clip(np.nan_to_num((aux - aux_mu[None, :, None, None]) / aux_sd[None, :, None, None], nan=0.0), -10.0, 10.0).astype(np.float16)
    return s2, s1, aux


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


def paste_sanity_gate(s2_np, s1_np, aux_np, y, tr_idx, by_cls_tr):
    rng = np.random.default_rng(SEED + 101)
    picks = rng.choice(tr_idx, size=8, replace=False)
    for idx in picks:
        o2, o1, oa = s2_np[idx].astype(np.float32), s1_np[idx].astype(np.float32), aux_np[idx].astype(np.float32)
        yi = int(y[idx])
        di = int(rng.choice(by_cls_tr[yi]))
        yd = int(y[di])
        a = make_context_paste_mask(rng)
        p2 = a[None, None] * o2 + (1.0 - a[None, None]) * s2_np[di].astype(np.float32)
        p1 = a[None, None] * o1 + (1.0 - a[None, None]) * s1_np[di].astype(np.float32)
        pa = a[None] * oa + (1.0 - a[None]) * aux_np[di].astype(np.float32)
        pa[0:6] = 0.0
        assert float(np.max(np.abs(p2[:, :, 8:13, 8:13] - o2[:, :, 8:13, 8:13]))) == 0.0
        assert float(np.max(np.abs(p1[:, :, 8:13, 8:13] - o1[:, :, 8:13, 8:13]))) == 0.0
        assert float(np.max(np.abs(pa[6:, 8:13, 8:13] - oa[6:, 8:13, 8:13]))) == 0.0
        assert float(np.max(np.abs(pa[0:6]))) == 0.0
        assert yd != yi and float(np.mean(np.abs(p2[:, :, 0:3, 0:3] - o2[:, :, 0:3, 0:3]))) > 0.02
    (OUT / "paste_sanity_report.json").write_text(json.dumps({"status": "PASS", "n_checked": 8}, indent=2))
    log("PASTE_SANITY_GATE PASS (8/8 checked, s2/s1/aux core_diff=0.0, terr_abs=0.0)")


class TerrainAuxCNN27(nn.Module):
    def __init__(self, in_ch=AUX_CH, out_dim=192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 96, 3, padding=1, bias=False), nn.BatchNorm2d(96), nn.GELU(),
            nn.Conv2d(96, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.GELU(),
        )
        self.proj = nn.Sequential(nn.LayerNorm(128 * 3), nn.Dropout(0.25), nn.Linear(128 * 3, out_dim), nn.GELU())

    def forward(self, x):
        z = self.net(x)
        return self.proj(torch.cat([z[:, :, 10, 10], z[:, :, 8:13, 8:13].mean((2, 3)), z.mean((2, 3))], dim=1))


class TerraMindHead(nn.Module):
    def __init__(self, encoder, aux_dim=192, n_classes=10):
        super().__init__()
        self.encoder = encoder
        self.registers = getattr(encoder, "num_register_tokens", 0) or 0
        self.aux_cnn = TerrainAuxCNN27(AUX_CH, aux_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(2304 + aux_dim), nn.Dropout(0.30),
            nn.Linear(2304 + aux_dim, 512), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(512, n_classes),
        )
        w4 = torch.ones(4, 4, dtype=torch.float32)
        w4[1:3, 1:3] = 2.0
        self.register_buffer("pool_w16", (w4 / w4.sum()).reshape(1, 16, 1))

    def pool_tokens(self, z):
        if isinstance(z, (tuple, list)):
            z = z[-1]
        if z.ndim == 4:
            z = z.flatten(2).transpose(1, 2)
        elif z.ndim == 3:
            z = z[:, self.registers:]
        z = z.float()
        if z.shape[1] == 16:
            return (z * self.pool_w16).sum(1)
        return z.mean(1)

    def forward(self, s2, s1, aux):
        b = s2.shape[0]
        s2r = F.interpolate(s2.flatten(0, 1), size=(64, 64), mode="bilinear", align_corners=False)
        s1r = F.interpolate(s1.flatten(0, 1), size=(64, 64), mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.float16):
            v_tm = self.pool_tokens(self.encoder({"S2L2A": s2r, "S1GRD": s1r})).reshape(b, -1)
            v_aux = self.aux_cnn(aux)
            return self.head(torch.cat([v_tm, v_aux], dim=1))


def aug_tuple(s2, s1, aux, rng):
    k = int(rng.integers(4))
    if k:
        s2, s1, aux = torch.rot90(s2, k, (3, 4)), torch.rot90(s1, k, (3, 4)), torch.rot90(aux, k, (2, 3))
    if rng.random() < 0.5:
        s2, s1, aux = s2.flip(4), s1.flip(4), aux.flip(3)
    return s2, s1, aux


def apply_paste_batch(b2, b1, ba, yb_np, s2_t, s1_t, aux_t, by_cls_tr, rng, p_paste):
    if p_paste <= 0.0:
        return b2, b1, ba
    sel = np.flatnonzero(rng.random(len(b2)) < p_paste)
    if len(sel) == 0:
        return b2, b1, ba
    donors = np.array([int(rng.choice(by_cls_tr[int(yb_np[i])])) for i in sel], dtype=np.int64)
    masks = np.stack([make_context_paste_mask(rng) for _ in sel], axis=0)
    st = torch.from_numpy(sel).to(b2.device)
    am4 = torch.from_numpy(masks).to(b2.device, dtype=b2.dtype).unsqueeze(1)
    am5 = am4.unsqueeze(1)
    d2 = s2_t[donors].to(b2.device, dtype=b2.dtype, non_blocking=True)
    d1 = s1_t[donors].to(b1.device, dtype=b1.dtype, non_blocking=True)
    da = aux_t[donors].to(ba.device, dtype=ba.dtype, non_blocking=True)
    b2, b1, ba = b2.clone(), b1.clone(), ba.clone()
    b2[st] = am5 * b2[st] + (1.0 - am5) * d2
    b1[st] = am5 * b1[st] + (1.0 - am5) * d1
    ma = am4 * ba[st] + (1.0 - am4) * da
    ma[:, 0:6] = 0.0
    ba[st] = ma
    return b2, b1, ba


def compute_cb_weights(cnts, beta=0.999, device="cuda"):
    eff = 1.0 - np.power(beta, cnts.astype(np.float64))
    w = (1.0 - beta) / np.maximum(eff, 1e-12)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=device)


def make_partner_tensors(device):
    p_idx = torch.tensor([PARTNER.get(c, c) for c in range(10)], dtype=torch.long, device=device)
    p_msk = torch.tensor([1.0 if c in PARTNER else 0.0 for c in range(10)], dtype=torch.float32, device=device)
    return p_idx, p_msk


def loss_fn(logits, yb, mode, w_cb, p_idx, p_msk, sample_w=None):
    z = logits.float()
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
        l_vec = l_vec + alpha_p * F.softplus(zp - zy + 0.5) * pm
    if sample_w is not None:
        l_vec = l_vec * (sample_w / sample_w.mean().clamp(min=1e-6))
    return l_vec.mean()


def update_trainable_ema(ema_state, model, keys, decay=0.992):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in keys:
                ema_state[name].mul_(decay).add_(p.detach(), alpha=1.0 - decay)


@torch.no_grad()
def predict_tta(model, s2_t, s1_t, aux_t, idx, device, tta=8, bs=96):
    model.eval()
    views = [(0, False)] if tta == 1 else [(k, f) for k in range(4) for f in (False, True)]
    chunks = []
    for s in range(0, len(idx), bs):
        ix = idx[s:s + bs]
        b2 = s2_t[ix].to(device, dtype=torch.float32, non_blocking=True)
        b1 = s1_t[ix].to(device, dtype=torch.float32, non_blocking=True)
        ba = aux_t[ix].to(device, dtype=torch.float32, non_blocking=True)
        lsum = None
        for k, fl in views:
            v2 = torch.rot90(b2, k, (3, 4)) if k else b2
            v1 = torch.rot90(b1, k, (3, 4)) if k else b1
            va = torch.rot90(ba, k, (2, 3)) if k else ba
            if fl:
                v2, v1, va = v2.flip(4), v1.flip(4), va.flip(3)
            with torch.autocast("cuda", dtype=torch.float16):
                z = model(v2, v1, va).float()
            lsum = z if lsum is None else lsum + z
        chunks.append((lsum / len(views)).cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def compute_ohem_weights(model, s2_t, s1_t, aux_t, tr_idx, y_np, device, p_idx):
    z = predict_tta(model, s2_t, s1_t, aux_t, tr_idx, device, tta=1, bs=128)
    probs = F.softmax(z, dim=1).numpy()
    yt = y_np[tr_idx]
    ar = np.arange(len(yt))
    p_true = probs[ar, yt]
    p_idx_np = p_idx.cpu().numpy()
    p_part = np.where([c in PARTNER for c in yt], probs[ar, p_idx_np[yt]], 0.0)
    mw = np.where(p_true >= 0.03, np.clip(1.0 + 1.2 * (1.0 - p_true) + 2.0 * p_part, 0.6, 3.2), 0.7).astype(np.float64)
    mw /= mw.mean()
    return mw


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


def build_model(device):
    enc = BACKBONE_REGISTRY.build("terramind_v1_base", pretrained=True, modalities=["S2L2A", "S1GRD"], bands={"S2L2A": S2_BAND_NAMES})
    for p in enc.parameters():
        p.requires_grad_(False)
    for blk in enc.encoder[-3:]:
        for p in blk.parameters():
            p.requires_grad_(True)
    if hasattr(enc, "encoder_norm"):
        for p in enc.encoder_norm.parameters():
            p.requires_grad_(True)
    return TerraMindHead(enc, aux_dim=192, n_classes=10).to(device)


def run_worker(cnames):
    device = "cuda"
    s2_t = torch.from_numpy(np.load(CACHE / "s2.npy"))
    s1_t = torch.from_numpy(np.load(CACHE / "s1.npy"))
    aux_t = torch.from_numpy(np.load(CACHE / "aux.npy"))
    vp2 = torch.from_numpy(np.load(CACHE / "vp2.npy"))
    vp1 = torch.from_numpy(np.load(CACHE / "vp1.npy"))
    vpa = torch.from_numpy(np.load(CACHE / "vpa.npy"))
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
    w_cb = compute_cb_weights(cnts, beta=0.999, device=device)
    p_idx, p_msk = make_partner_tensors(device)
    log(f"WORKER {cnames} | dev={torch.cuda.get_device_name()} | terratorch={md.version('terratorch')}")

    max_epochs, patience = 14, 4
    va_all_idx = np.arange(len(va))

    for cname in cnames:
        cfg = CONFIGS[cname]
        mode, p_paste, use_ohem = cfg["loss"], cfg["p_paste"], cfg["ohem"]
        seed_all(SEED)
        model = build_model(device)
        ft_params = list(model.encoder.encoder[-3:].parameters())
        if hasattr(model.encoder, "encoder_norm"):
            ft_params += list(model.encoder.encoder_norm.parameters())
        hd_params = list(model.aux_cnn.parameters()) + list(model.head.parameters())
        save_keys = {n for n, p in model.named_parameters() if p.requires_grad}
        ema_params = {n: p.detach().clone() for n, p in model.named_parameters() if n in save_keys}
        opt = torch.optim.AdamW([
            {"params": hd_params, "lr": 5e-4, "weight_decay": 0.03},
            {"params": ft_params, "lr": 1.5e-5, "weight_decay": 0.03},
        ])
        scaler = torch.amp.GradScaler("cuda")
        rng = np.random.default_rng(SEED)
        ckpt = OUT / f"{cname}_s42.pt"
        best_f1, best_ep, best_tag = -1.0, 0, "raw"
        mine_w = np.ones(len(tr), dtype=np.float64)

        for ep in range(1, max_epochs + 1):
            t0 = time.monotonic()
            mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, max_epochs)))
            opt.param_groups[0]["lr"] = 5e-4 * mult
            opt.param_groups[1]["lr"] = 1.5e-5 * mult

            if use_ohem and ep >= 3 and (ep % 2 == 1):
                mine_w = compute_ohem_weights(model, s2_t, s1_t, aux_t, tr, y, device, p_idx)
            if use_ohem and ep >= 3:
                probs_s = 0.75 * np.full(len(tr), 1.0 / len(tr)) + 0.25 * (mine_w / mine_w.sum())
                order_pos = rng.choice(len(tr), size=len(tr), replace=True, p=probs_s)
            else:
                order_pos = rng.permutation(len(tr))

            model.train()
            for s in range(0, len(order_pos), 64):
                pos = order_pos[s:s + 64]
                ix = tr[pos]
                b2 = s2_t[ix].to(device, dtype=torch.float32, non_blocking=True)
                b1 = s1_t[ix].to(device, dtype=torch.float32, non_blocking=True)
                ba = aux_t[ix].to(device, dtype=torch.float32, non_blocking=True)
                b2, b1, ba = apply_paste_batch(b2, b1, ba, y[ix], s2_t, s1_t, aux_t, by_cls_tr, rng, p_paste)
                b2, b1, ba = aug_tuple(b2, b1, ba, rng)
                sw = torch.tensor(mine_w[pos] ** 0.35, dtype=torch.float32, device=device) if (use_ohem and ep >= 3) else None

                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = loss_fn(model(b2, b1, ba), Y[ix], mode, w_cb, p_idx, p_msk, sample_w=sw)
                assert torch.isfinite(loss), f"NaN/Inf loss in {cname} ep={ep}"
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(hd_params + ft_params, 1.0)
                scaler.step(opt)
                scaler.update()
                update_trainable_ema(ema_params, model, save_keys, decay=0.992)

            zv_r = predict_tta(model, s2_t, s1_t, aux_t, va, device, tta=1, bs=96)
            f1r = float(f1_score(y[va], zv_r.argmax(1).numpy(), average="macro", zero_division=0))
            raw_backup = {n: p.detach().clone() for n, p in model.named_parameters() if n in save_keys}
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in save_keys:
                        p.copy_(ema_params[n])
            zv_e = predict_tta(model, s2_t, s1_t, aux_t, va, device, tta=1, bs=96)
            f1e = float(f1_score(y[va], zv_e.argmax(1).numpy(), average="macro", zero_division=0))
            cf1, ctag = (f1e, "ema") if f1e >= f1r else (f1r, "raw")
            if cf1 > best_f1:
                best_f1, best_ep, best_tag = cf1, ep, ctag
                if ctag == "raw":
                    with torch.no_grad():
                        for n, p in model.named_parameters():
                            if n in save_keys:
                                p.copy_(raw_backup[n])
                torch.save({k: v.cpu() for k, v in model.state_dict().items() if k in save_keys or k.startswith(("aux_cnn", "head"))}, ckpt)
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in save_keys:
                        p.copy_(raw_backup[n])
            del raw_backup
            log(f"{cname} ep={ep:02d} raw={f1r:.4f} ema={f1e:.4f} best={best_f1:.4f}({best_tag}@{best_ep}) {time.monotonic()-t0:.1f}s")
            if ep - best_ep >= patience and ep >= 8:
                log(f"EARLY_STOP {cname} ep={ep} best_ep={best_ep}")
                break

        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True), strict=False)
        zv = predict_tta(model, s2_t, s1_t, aux_t, va, device, tta=8, bs=96)
        zp = predict_tta(model, vp2, vp1, vpa, va_all_idx, device, tta=8, bs=96)
        mv = eval_metrics(zv, y[va])
        mg = eval_metrics(zv[va_gold_mask], y[va][va_gold_mask])
        mp = eval_metrics(zp, y[va])
        save_split_npz(OUT, f"{cname}_s42_validation", ids_va, y[va], xy_va, blk_va, zv.numpy(), zv.softmax(1).numpy())
        save_split_npz(OUT, f"{cname}_s42_val_pasted", ids_va, y[va], xy_va, blk_va, zp.numpy(), zp.softmax(1).numpy())
        res = dict(
            config=cname, arch="TerraMindBase", seed=SEED,
            best_ep=best_ep, best_tag=best_tag,
            val=mv, val_gold=mg, val_pasted=mp,
            mean_3nll=round((mv["nll"] + mg["nll"] + mp["nll"]) / 3.0, 5),
        )
        (OUT / f"{cname}_s42_val_metrics.json").write_text(json.dumps(res, indent=2))
        log(f"DONE {cname:20s} | val={mv['oa']:.4f}/{mv['macro_f1']:.4f}(nll={mv['nll']:.4f}) | gold={mg['oa']:.4f} | past={mp['oa']:.4f} | F={mv['pair_forest_f1']:.3f} M={mv['pair_mining_f1']:.3f} C={mv['pair_crop_f1']:.3f}")
        del model, opt, ema_params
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
    log(f"PARENT v23_m1_tm56_s42 | gpus={n_gpu} | {torch.cuda.get_device_name(0)}")

    root = Path("/kaggle/input")
    data = load_v2_21x21(root, load_blind=False)
    assert data["fingerprint"] == EXPECTED_FP
    extra = load_v21_extra(root)
    tr, va, y = data["tr"], data["va"], data["y"]

    s2_np, s1_np, aux_np = build_inputs(data["X21"], extra["t6_s"], extra["re9_s"], extra["rad8_s"], tr)
    data["X21"] = None
    extra.clear()

    by_cls_tr = build_class_pools(tr, y)
    paste_sanity_gate(s2_np, s1_np, aux_np, y, tr, by_cls_tr)

    # Pre-warm HF weights once in parent before spawning 2 workers
    log("PREWARM terramind_v1_base...")
    _e = BACKBONE_REGISTRY.build("terramind_v1_base", pretrained=True, modalities=["S2L2A", "S1GRD"], bands={"S2L2A": S2_BAND_NAMES})
    del _e

    # Build val_pasted strictly from va + va donors
    rng_p = np.random.default_rng(SEED + 777)
    by_cls_va = build_class_pools(va, y)
    nv = len(va)
    vp2 = np.empty((nv, 3, 10, 21, 21), dtype=np.float16)
    vp1 = np.empty((nv, 3, 2, 21, 21), dtype=np.float16)
    vpa = np.empty((nv, AUX_CH, 21, 21), dtype=np.float16)
    for k, idx in enumerate(va):
        di = int(rng_p.choice(by_cls_va[int(y[idx])]))
        a = make_context_paste_mask(rng_p)
        vp2[k] = (a[None, None] * s2_np[idx].astype(np.float32) + (1.0 - a[None, None]) * s2_np[di].astype(np.float32)).astype(np.float16)
        vp1[k] = (a[None, None] * s1_np[idx].astype(np.float32) + (1.0 - a[None, None]) * s1_np[di].astype(np.float32)).astype(np.float16)
        ax = a[None] * aux_np[idx].astype(np.float32) + (1.0 - a[None]) * aux_np[di].astype(np.float32)
        ax[0:6] = 0.0
        vpa[k] = ax.astype(np.float16)

    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / "s2.npy", s2_np); np.save(CACHE / "s1.npy", s1_np); np.save(CACHE / "aux.npy", aux_np)
    np.save(CACHE / "vp2.npy", vp2); np.save(CACHE / "vp1.npy", vp1); np.save(CACHE / "vpa.npy", vpa)
    np.save(CACHE / "tr.npy", tr); np.save(CACHE / "va.npy", va); np.save(CACHE / "y.npy", y)
    np.save(CACHE / "ids_va.npy", data["ids"][va]); np.save(CACHE / "xy_va.npy", data["xy"][va]); np.save(CACHE / "blk_va.npy", data["blocks"][va])
    del s2_np, s1_np, aux_np, vp2, vp1, vpa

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
        log("SINGLE_GPU fallback: running all 4 configs sequentially")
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
    pd.DataFrame(rows).to_csv(OUT / "m1_tm56_s42_table.csv", index=False)
    summary = dict(
        status="COMPLETE_VAL_ONLY",
        arch="TerraMindBase",
        split_fingerprint=EXPECTED_FP,
        holdout_touched=False,
        configs=cfgs,
        elapsed_sec=round(time.monotonic() - t_start, 1),
    )
    (OUT / "m1_tm56_s42_summary.json").write_text(json.dumps(summary, indent=2))
    shutil.rmtree(CACHE, ignore_errors=True)
    log(f"FINISHED v23_m1_tm56_s42 in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
