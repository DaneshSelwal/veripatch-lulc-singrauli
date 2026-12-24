"""V2.3 Method 3: Beyond-D4 TTA Evaluation on Saved V2.2 Neural Checkpoints (VAL ONLY, GPU).

Key audit finding: ALL 5 neural members of V22_ENS_PRIMARY already applied 8-view D4
dihedral TTA (4 rotations x 2 flips) when producing their locked *_validation.npz logits,
and catboost56 concentric-ring features are D4-invariant.

This script:
  1. Loads ONLY validation (4,399 pts, 27 blocks; ZERO test/blind/calibration touched!).
  2. Verifies exact D4-8 parity against each member's saved *_validation.npz logits.
  3. Quantifies TTA-1 vs D4-8 (logit-avg) vs D4-8 (prob-avg) vs +-1px cardinal shifts x D4
     (32 views) vs central 19x19->21x21 zoom x D4 (8 views) and combined blends.
  4. Evaluates exact 9-fold whole-block CV across the 27 validation blocks with 5,000-draw
     paired block-bootstrap 95% CIs vs locked V22_ENS_PRIMARY.
"""
import importlib.metadata as md
import importlib.util
import json
import math
import os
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
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from terratorch.registry import BACKBONE_REGISTRY

from v21_common import EXPECTED_FP, compute_phys21_chunk, load_v2_21x21, log
from v21_features56 import compute_re_idx12_chunk, compute_sar_idx3_chunk, concat_chunk

ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
NUM_CLASSES = 10
N_BOOT = 5000

S2_BAND_NAMES = [
    "BLUE", "GREEN", "RED", "RED_EDGE_1", "RED_EDGE_2",
    "RED_EDGE_3", "NIR_BROAD", "NIR_NARROW", "SWIR_1", "SWIR_2",
]
S2_MEAN = [1503.317, 1718.197, 1853.910, 2199.100, 2779.975, 2987.011, 3083.234, 3132.220, 2424.884, 1857.648]
S2_STD = [2141.107, 2038.973, 2134.138, 2085.321, 1889.926, 1820.257, 1871.918, 1753.829, 1434.261, 1334.311]
S1_MEAN = [-12.599, -20.293]
S1_STD = [5.195, 5.890]

P_BANDS = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
P_MEAN = [1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0]
P_STD = [2248.0, 2179.0, 2178.0, 2167.0, 1242.0, 1049.0]

SHIFTS_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
D4_VIEWS = [(k, f) for k in range(4) for f in (False, True)]


def find_one(slug_frag, filename):
    assert "test" not in filename and "blind" not in filename and "calibration" not in filename, (
        f"FORBIDDEN holdout file blocked: {filename}"
    )
    hits = [p for p in ROOT.rglob(filename) if slug_frag in str(p.parent)]
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 {filename} under *{slug_frag}*, got {len(hits)}: {hits}")
    return hits[0]


# -----------------------------------------------------------------------------
# Exact V2.1 / V2.2 model definitions
# -----------------------------------------------------------------------------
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
    def __init__(self, c, dynamic=False):
        super().__init__()
        self.mix = LocalFilter(c) if dynamic else nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.norm = nn.GroupNorm(1, c)
        self.ff = nn.Sequential(nn.Conv2d(c, c * 3, 1), nn.GELU(), GRN(c * 3), nn.Conv2d(c * 3, c, 1), SEBlock(c))
        self.gamma = nn.Parameter(1e-2 * torch.ones(1, c, 1, 1))

    def forward(self, x):
        return x + self.gamma * self.ff(self.norm(self.mix(x)))


class DynamicLocalV21(nn.Module):
    def __init__(self, in_ch=92, c=128, n_classes=10, ch_drop=0.0):
        super().__init__()
        self.ch_drop = nn.Dropout2d(ch_drop)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.GELU(),
        )
        self.blocks = nn.Sequential(*[DynResBlock(c, dynamic=(i % 2 == 0)) for i in range(5)])
        self.head = nn.Sequential(
            nn.LayerNorm(c * 6), nn.Dropout(0.32), nn.Linear(c * 6, 256), nn.GELU(), nn.Dropout(0.20), nn.Linear(256, n_classes)
        )

    def forward(self, x):
        return self.head(multiscale_center_pool(self.blocks(self.stem(self.ch_drop(x)))))


class AuxCNN(nn.Module):
    def __init__(self, in_ch, out_dim=192):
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
    def __init__(self, encoder, tm_dim=2304, aux_ch=27, aux_dim=192, n_classes=10):
        super().__init__()
        self.encoder = encoder
        self.registers = getattr(encoder, "num_register_tokens", 0) or 0
        self.aux_cnn = AuxCNN(aux_ch, aux_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(tm_dim + aux_dim), nn.Dropout(0.30),
            nn.Linear(tm_dim + aux_dim, 512), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(512, n_classes),
        )
        w4 = torch.ones(4, 4, dtype=torch.float32)
        w4[1:3, 1:3] = 2.0
        self.register_buffer("pool_w16", (w4 / w4.sum()).reshape(1, 16, 1))

    def pool_tokens(self, z):
        if isinstance(z, (tuple, list)):
            z = z[-1]
        if z.ndim == 4:
            if z.shape[2] == 4 and z.shape[3] == 4:
                return (z.flatten(2).transpose(1, 2) * self.pool_w16).sum(1)
            return z.mean((2, 3))
        if z.ndim == 3:
            z = z[:, self.registers:]
            if z.shape[1] == 16:
                return (z.float() * self.pool_w16).sum(1)
            return z.float().mean(1)
        return z.float()

    def forward(self, s2, s1, aux):
        b = s2.shape[0]
        s2r = F.interpolate(s2.flatten(0, 1), size=(64, 64), mode="bilinear", align_corners=False)
        s1r = F.interpolate(s1.flatten(0, 1), size=(64, 64), mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.float16):
            v_tm = self.pool_tokens(self.encoder({"S2L2A": s2r, "S1GRD": s1r})).reshape(b, -1)
            v_aux = self.aux_cnn(aux)
            return self.head(torch.cat([v_tm, v_aux], dim=1))


def pool_prithvi(z):
    if isinstance(z, (tuple, list)):
        z = z[-1]
    if z.ndim == 5:
        return z.float().mean((2, 3, 4))
    if z.ndim == 4:
        return z.float().mean((2, 3))
    if z.ndim == 3:
        return z.float().mean(1)
    return z.float()


class PrithviFusionHead(nn.Module):
    def __init__(self, encoder, feat_dim, aux_dim=192, n_classes=10):
        super().__init__()
        self.encoder = encoder
        self.aux_cnn = AuxCNN(30, aux_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim + aux_dim), nn.Dropout(0.30),
            nn.Linear(feat_dim + aux_dim, 512), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(512, n_classes),
        )

    def forward(self, opt, aux):
        b, c, t, h, w = opt.shape
        x = F.interpolate(opt.reshape(b * c, t, h, w), size=(64, 64), mode="bilinear", align_corners=False).reshape(b, c, t, 64, 64)
        with torch.autocast("cuda", dtype=torch.float16):
            vp = pool_prithvi(self.encoder(x))
            va = self.aux_cnn(aux)
            return self.head(torch.cat([vp, va], dim=1))


# -----------------------------------------------------------------------------
# Spatial transforms (4D/5D safe via flatten->transform->reshape)
# -----------------------------------------------------------------------------
def shift_spatial(x, dy, dx):
    if dy == 0 and dx == 0:
        return x
    orig = x.shape
    h, w = orig[-2], orig[-1]
    x4 = x.reshape(-1, orig[-3], h, w)
    xp = F.pad(x4, (1, 1, 1, 1), mode="replicate")[:, :, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return xp.reshape(orig)


def zoom19_spatial(x):
    orig = x.shape
    h, w = orig[-2], orig[-1]
    x4 = x.reshape(-1, orig[-3], h, w)
    xz = F.interpolate(x4[:, :, 1:20, 1:20], size=(h, w), mode="bilinear", align_corners=False)
    return xz.reshape(orig)


def d4_spatial(x, k, fl):
    if k:
        x = torch.rot90(x, k, (-2, -1))
    if fl:
        x = x.flip(-1)
    return x


# -----------------------------------------------------------------------------
# Validation-only input builders using saved scalers
# -----------------------------------------------------------------------------
def build_dyn_val(x33, t6, re9, rad8, scaler_path):
    sc = np.load(scaler_path)
    mu, sd = sc["mean"].astype(np.float32), sc["std"].astype(np.float32)
    with np.errstate(all="ignore"):
        blk = concat_chunk(x33.astype(np.float32), t6.astype(np.float32), re9.astype(np.float32), rad8.astype(np.float32), mode="full56")
        blk = (blk - mu) / sd
        np.nan_to_num(blk, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(blk, -10.0, 10.0, out=blk)
    return torch.from_numpy(blk.transpose(0, 3, 1, 2).astype(np.float16))


def build_tm_val(x33, t6, re9, rad8, aux_mode, scaler_path):
    n = len(x33)
    aux_ch = 27 if aux_mode == "aux27" else 30
    s2 = np.empty((n, 3, 10, 21, 21), dtype=np.float16)
    s1 = np.empty((n, 3, 2, 21, 21), dtype=np.float16)
    aux = np.empty((n, aux_ch, 21, 21), dtype=np.float32)
    m2 = np.array(S2_MEAN, np.float32)[None, :, None, None]
    sd2 = np.array(S2_STD, np.float32)[None, :, None, None]
    m1 = np.array(S1_MEAN, np.float32)[None, :, None, None]
    sd1 = np.array(S1_STD, np.float32)[None, :, None, None]
    with np.errstate(all="ignore"):
        xb, rb, rdb, tb = x33.astype(np.float32), re9.astype(np.float32), rad8.astype(np.float32), t6.astype(np.float32)
        p21 = compute_phys21_chunk(xb)
        ri12 = compute_re_idx12_chunk(xb, rb)
        for si, off in enumerate((0, 10, 20)):
            arr = np.stack([
                xb[..., off + 0], xb[..., off + 1], xb[..., off + 2], xb[..., off + 3],
                rb[..., si * 3 + 0], rb[..., si * 3 + 1],
                xb[..., off + 4], rb[..., si * 3 + 2],
                xb[..., off + 5], xb[..., off + 6],
            ], axis=1) * 1e4
            s2[:, si] = np.clip(np.nan_to_num((arr - m2) / sd2, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0).astype(np.float16)
            sar = np.stack([rdb[..., si * 2 + 0], rdb[..., si * 2 + 1]], axis=1)
            s1[:, si] = np.clip(np.nan_to_num((sar - m1) / sd1, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0).astype(np.float16)
        if aux_mode == "aux27":
            aux[:] = np.concatenate([tb, rdb[..., 6:8], xb[..., 32:33], p21[..., 0:9], ri12[..., 0:9]], axis=-1).transpose(0, 3, 1, 2)
        else:
            si3 = compute_sar_idx3_chunk(rdb)
            aux[:] = np.concatenate([tb, rdb, si3, xb[..., 32:33], p21[..., 0:9], ri12[..., 6:9]], axis=-1).transpose(0, 3, 1, 2)
    sc = np.load(scaler_path)
    amu, asd = sc["mean"].astype(np.float32), sc["std"].astype(np.float32)
    aux = np.clip(np.nan_to_num((aux - amu[None, :, None, None]) / asd[None, :, None, None], nan=0.0), -10.0, 10.0).astype(np.float16)
    return torch.from_numpy(s2), torch.from_numpy(s1), torch.from_numpy(aux)


def build_prithvi_val(x33, t6, re9, rad8, scaler_path):
    n = len(x33)
    opt = np.empty((n, 6, 3, 21, 21), dtype=np.float16)
    m = np.array(P_MEAN, np.float32)[None, :, None, None]
    sd = np.array(P_STD, np.float32)[None, :, None, None]
    with np.errstate(all="ignore"):
        xb, rb, rdb, tb = x33.astype(np.float32), re9.astype(np.float32), rad8.astype(np.float32), t6.astype(np.float32)
        p21 = compute_phys21_chunk(xb)
        ri12 = compute_re_idx12_chunk(xb, rb)
        si3 = compute_sar_idx3_chunk(rdb)
        for si, off in enumerate((0, 10, 20)):
            arr = np.stack([
                xb[..., off + 0], xb[..., off + 1], xb[..., off + 2],
                rb[..., si * 3 + 2], xb[..., off + 5], xb[..., off + 6],
            ], axis=1) * 1e4
            opt[:, :, si] = np.clip(np.nan_to_num((arr - m) / sd, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0).astype(np.float16)
        aux = np.concatenate([tb, rdb, si3, xb[..., 32:33], p21[..., 0:9], ri12[..., 6:9]], axis=-1).transpose(0, 3, 1, 2)
    sc = np.load(scaler_path)
    amu, asd = sc["mean"].astype(np.float32), sc["std"].astype(np.float32)
    aux = np.clip(np.nan_to_num((aux - amu[None, :, None, None]) / asd[None, :, None, None], nan=0.0), -10.0, 10.0).astype(np.float16)
    return torch.from_numpy(opt), torch.from_numpy(aux)


@torch.no_grad()
def run_tta_groups(fwd_fn, inputs_cpu, n_pts, device, bs=96):
    """Returns dict of (N, 10) float32 tensors for one seed checkpoint."""
    z_raw = torch.zeros((n_pts, NUM_CLASSES), dtype=torch.float32)
    z_d4 = torch.zeros((n_pts, NUM_CLASSES), dtype=torch.float32)
    p_d4 = torch.zeros((n_pts, NUM_CLASSES), dtype=torch.float32)
    z_s4 = torch.zeros((n_pts, NUM_CLASSES), dtype=torch.float32)
    z_zm = torch.zeros((n_pts, NUM_CLASSES), dtype=torch.float32)

    for s in range(0, n_pts, bs):
        e = min(s + bs, n_pts)
        batch = [t[s:e].to(device, dtype=torch.float32, non_blocking=True) for t in inputs_cpu]

        # 1. D4 (8 views) -> gives tta1_raw, tta8_d4, tta8_d4_prob
        d4_sum = None
        pd4_sum = None
        for k, fl in D4_VIEWS:
            vb = [d4_spatial(t, k, fl) for t in batch]
            with torch.autocast("cuda", dtype=torch.float16):
                z = fwd_fn(*vb).float()
            if k == 0 and not fl:
                z_raw[s:e] = z.cpu()
            d4_sum = z if d4_sum is None else d4_sum + z
            zp = F.softmax(z, dim=1)
            pd4_sum = zp if pd4_sum is None else pd4_sum + zp
        z_d4[s:e] = (d4_sum / 8.0).cpu()
        p_d4[s:e] = (pd4_sum / 8.0).cpu()

        # 2. Shift-4 cardinal +-1px x D4 (32 views)
        s4_sum = None
        for dy, dx in SHIFTS_4:
            sb = [shift_spatial(t, dy, dx) for t in batch]
            for k, fl in D4_VIEWS:
                vb = [d4_spatial(t, k, fl) for t in sb]
                with torch.autocast("cuda", dtype=torch.float16):
                    z = fwd_fn(*vb).float()
                s4_sum = z if s4_sum is None else s4_sum + z
        z_s4[s:e] = (s4_sum / 32.0).cpu()

        # 3. Central 19x19 -> 21x21 zoom x D4 (8 views)
        zb = [zoom19_spatial(t) for t in batch]
        zm_sum = None
        for k, fl in D4_VIEWS:
            vb = [d4_spatial(t, k, fl) for t in zb]
            with torch.autocast("cuda", dtype=torch.float16):
                z = fwd_fn(*vb).float()
            zm_sum = z if zm_sum is None else zm_sum + z
        z_zm[s:e] = (zm_sum / 8.0).cpu()

    return dict(
        tta1_raw=z_raw.numpy(),
        tta8_d4=z_d4.numpy(),
        tta8_d4_prob=p_d4.numpy(),
        tta_shift4_d4=z_s4.numpy(),
        tta_zoom19_d4=z_zm.numpy(),
    )


def derive_variants(grp):
    d4 = grp["tta8_d4"]
    s4 = grp["tta_shift4_d4"]
    zm = grp["tta_zoom19_d4"]
    return {
        "TTA1_RAW":        grp["tta1_raw"],
        "TTA8_D4":         d4,
        "TTA8_D4_PROB":    np.log(np.clip(grp["tta8_d4_prob"], 1e-8, 1.0)),
        "TTA_SHIFT4_ONLY": s4,
        "TTA_SHIFT5_EQ":   0.20 * d4 + 0.80 * s4,
        "TTA_SHIFT5_WTD":  0.50 * d4 + 0.50 * s4,
        "TTA_ZOOM19_ONLY": zm,
        "TTA_ZOOM19_WTD":  0.65 * d4 + 0.35 * zm,
        "TTA_FULL_48":     0.45 * d4 + 0.35 * s4 + 0.20 * zm,
    }


def fit_temp(z_np, y_true):
    z = z_np.astype(np.float64)
    idx = np.arange(len(y_true))
    res = minimize_scalar(
        lambda lt: float(-log_softmax(z / math.exp(lt), axis=1)[idx, y_true].mean()),
        bounds=(math.log(0.25), math.log(4.0)),
        method="bounded",
    )
    return float(math.exp(res.x))


def eval_m(z, y_true, T=1.0):
    p = softmax(z.astype(np.float64) / T, axis=1)
    pred = p.argmax(1)
    nll = float(-np.log(np.clip(p[np.arange(len(y_true)), y_true], 1e-12, 1.0)).mean())
    f1c = f1_score(y_true, pred, labels=list(range(NUM_CLASSES)), average=None, zero_division=0)
    return dict(
        oa=float(accuracy_score(y_true, pred)),
        f1=float(f1c.mean()),
        nll=nll,
        pair_forest_f1=float(0.5 * (f1c[1] + f1c[2])),
        pair_mining_f1=float(0.5 * (f1c[7] + f1c[8])),
        pair_crop_f1=float(0.5 * (f1c[3] + f1c[4])),
    )


def eval_blockcv(logits_dict, members, y_va, b_va, va_gold_mask, folds):
    oof = np.zeros((len(y_va), NUM_CLASSES), dtype=np.float64)
    for hb in folds:
        mv = np.isin(b_va, hb)
        mt = ~mv
        zt = np.zeros((int(mt.sum()), NUM_CLASSES), dtype=np.float64)
        zv = np.zeros((int(mv.sum()), NUM_CLASSES), dtype=np.float64)
        for mn in members:
            Tm = fit_temp(logits_dict[mn][mt], y_va[mt])
            zt += logits_dict[mn][mt] / Tm
            zv += logits_dict[mn][mv] / Tm
        zt /= len(members)
        zv /= len(members)
        Te = fit_temp(zt, y_va[mt])
        oof[mv] = zv / Te
    return oof, eval_m(oof, y_va), eval_m(oof[va_gold_mask], y_va[va_gold_mask])


def paired_boot(zc, zr, y_true, blocks, n_boot=N_BOOT):
    ub = np.unique(blocks)
    by_b = [np.flatnonzero(blocks == b) for b in ub]
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(ub), size=(n_boot, len(ub)))
    pc, pr = softmax(zc.astype(np.float64), axis=1), softmax(zr.astype(np.float64), axis=1)
    ar = np.arange(len(y_true))
    yc, yr = pc.argmax(1), pr.argmax(1)
    dc = (yc == y_true).astype(np.float64) - (yr == y_true).astype(np.float64)
    dn = -np.log(np.clip(pc[ar, y_true], 1e-12, 1.0)) + np.log(np.clip(pr[ar, y_true], 1e-12, 1.0))
    nb = len(ub)
    b_n = np.array([len(ix) for ix in by_b], dtype=np.float64)
    b_dc = np.array([dc[ix].sum() for ix in by_b], dtype=np.float64)
    b_dn = np.array([dn[ix].sum() for ix in by_b], dtype=np.float64)
    b_tr = np.zeros((nb, NUM_CLASSES))
    b_tpc = np.zeros((nb, NUM_CLASSES)); b_ppc = np.zeros((nb, NUM_CLASSES))
    b_tpr = np.zeros((nb, NUM_CLASSES)); b_ppr = np.zeros((nb, NUM_CLASSES))
    for bi, ix in enumerate(by_b):
        yt = y_true[ix]
        np.add.at(b_tr[bi], yt, 1.0)
        np.add.at(b_ppc[bi], yc[ix], 1.0); np.add.at(b_ppr[bi], yr[ix], 1.0)
        np.add.at(b_tpc[bi], yt[yc[ix] == yt], 1.0); np.add.at(b_tpr[bi], yt[yr[ix] == yt], 1.0)
    doa, dnll, df1 = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for s in range(0, n_boot, 500):
        d = draws[s:s + 500]
        w = np.zeros((len(d), nb))
        for i in range(len(d)):
            np.add.at(w[i], d[i], 1.0)
        tn = np.maximum(w @ b_n, 1.0)
        doa[s:s + 500] = (w @ b_dc) / tn
        dnll[s:s + 500] = (w @ b_dn) / tn
        trs = w @ b_tr
        fc = np.where((trs + w @ b_ppc) > 0, 2 * (w @ b_tpc) / np.maximum(trs + w @ b_ppc, 1e-12), 0.0)
        fr = np.where((trs + w @ b_ppr) > 0, 2 * (w @ b_tpr) / np.maximum(trs + w @ b_ppr, 1e-12), 0.0)
        df1[s:s + 500] = np.nanmean(np.where(trs > 0, fc - fr, np.nan), axis=1)
    return dict(
        d_oa_lo=float(np.percentile(doa, 2.5)), d_oa_hi=float(np.percentile(doa, 97.5)),
        d_f1_lo=float(np.percentile(df1, 2.5)), d_f1_hi=float(np.percentile(df1, 97.5)),
        d_nll_lo=float(np.percentile(dnll, 2.5)), d_nll_hi=float(np.percentile(dnll, 97.5)),
    )


def main():
    t_start = time.monotonic()
    assert torch.cuda.is_available()
    device = "cuda"
    log("START V2.3 Method 3: Beyond-D4 TTA (VAL ONLY) | GPU:", torch.cuda.get_device_name(), "terratorch:", md.version("terratorch"))

    # Load ONLY train/val/cal/test roles — ZERO blind, and immediately slice to VALIDATION ONLY!
    data = load_v2_21x21(ROOT, load_blind=False)
    assert data["fingerprint"] == EXPECTED_FP
    va = data["va"]
    x33_va = data["X21"][va].copy()
    ids_va = data["ids"][va].copy()
    y_va = data["y"][va].copy()
    b_va = data["blocks"][va].copy()
    va_gold_mask = np.char.startswith(ids_va.astype(str), "gold:")
    assert len(y_va) == 4399 and int(va_gold_mask.sum()) == 84 and len(np.unique(b_va)) == 27
    del data

    t6_va = np.load(find_one("v21-extra-terrain", "terrain6_sites.npy"), mmap_mode="r")[va].copy()
    re9_va = np.load(find_one("v21-extra-stac", "rededge9_sites.npy"), mmap_mode="r")[va].copy()
    rad8_va = np.load(find_one("v21-extra-stac", "radar8_sites.npy"), mmap_mode="r")[va].copy()
    log("VAL_ONLY_SLICED", x33_va.shape, t6_va.shape, re9_va.shape, rad8_va.shape)

    # Load saved validation logits for all 6 V2.2 members (parity check + fixed catboost56)
    saved_val = {}
    specs = [
        ("tm56_3s",          "v21-c1-tm56-3s",    "tm56_3s_validation.npz"),
        ("prithvi56",        "v21-c2-prithvi56",  "prithvi56_validation.npz"),
        ("dynlocal56_3s",    "v21-c3-full163-3s", "dynlocal56_3s_validation.npz"),
        ("tm_large56",       "v21-c4-tm-large56", "tm_large56_validation.npz"),
        ("catboost56",       "v21-b3-gbdt56",     "catboost56_validation.npz"),
        ("v22_a2_winner_3s", "v22-a2-select-val", "a2_final_winner_3s_validation.npz"),
    ]
    for mn, slug, fn in specs:
        with np.load(find_one(slug, fn), allow_pickle=False) as z:
            assert np.array_equal(z["id"].astype(str), ids_va)
            assert np.array_equal(z["y"].astype(int), y_va)
            saved_val[mn] = z["logits"].astype(np.float32)

    member_variants = {}
    member_rows = []
    parity_report = {}

    def record_member(mn, grp, elapsed):
        # Average parity check vs saved validation logits
        d4 = grp["tta8_d4"]
        ref = saved_val[mn]
        max_abs = float(np.max(np.abs(d4 - ref)))
        r = float(np.corrcoef(d4.ravel(), ref.ravel())[0, 1])
        agree = float((d4.argmax(1) == ref.argmax(1)).mean())
        ok = (max_abs < 0.08) and (r > 0.9999) and (agree > 0.998)
        parity_report[mn] = dict(max_abs_diff=round(max_abs, 5), pearson_r=round(r, 7), pred_agree=round(agree, 6), ok=bool(ok))
        log(f"PARITY {mn:18s} | max_abs={max_abs:.5f} r={r:.7f} agree={agree:.6f} ok={ok} ({elapsed:.1f}s)")

        vmap = derive_variants(grp)
        member_variants[mn] = vmap
        for vname, zl in vmap.items():
            mv = eval_m(zl, y_va)
            mg = eval_m(zl[va_gold_mask], y_va[va_gold_mask])
            member_rows.append(dict(
                member=mn, tta_variant=vname,
                oa=round(mv["oa"], 5), macro_f1=round(mv["f1"], 5), nll=round(mv["nll"], 5),
                gold_oa=round(mg["oa"], 5), gold_f1=round(mg["f1"], 5),
                pair_forest_f1=round(mv["pair_forest_f1"], 5),
                pair_mining_f1=round(mv["pair_mining_f1"], 5),
                pair_crop_f1=round(mv["pair_crop_f1"], 5),
            ))
            log(f"  {mn:18s} {vname:16s} | OA={mv['oa']:.4f} F1={mv['f1']:.4f} NLL={mv['nll']:.4f} | gold={mg['oa']:.4f}")

    # --- 1. dynlocal56_3s (fast CNN, 3 seeds) ---
    tm0 = time.monotonic()
    dyn_x = build_dyn_val(x33_va, t6_va, re9_va, rad8_va, find_one("v21-c3-full163-3s", "scaler_full56.npz"))
    acc = None
    ckpts = [find_one("v21-c3-full163-3s", f"dynlocal56_3s_s{s}.pt") for s in (42, 43, 44)]
    for cp in ckpts:
        m = DynamicLocalV21(92, 128, 10, 0.0).to(device).eval()
        m.load_state_dict(torch.load(cp, map_location=device, weights_only=True))
        g = run_tta_groups(lambda x: m(x), [dyn_x], len(y_va), device, bs=128)
        acc = g if acc is None else {k: acc[k] + g[k] for k in g}
        del m
        torch.cuda.empty_cache()
    grp_dyn = {k: v / len(ckpts) for k, v in acc.items()}
    # For prob-space average, keep prob in linear domain (already averaged linearly across seeds)
    record_member("dynlocal56_3s", grp_dyn, time.monotonic() - tm0)
    del dyn_x

    # --- 2. tm56_3s (TerraMind v1 Base, 3 seeds) ---
    tm0 = time.monotonic()
    s2_27, s1_27, aux_27 = build_tm_val(x33_va, t6_va, re9_va, rad8_va, "aux27", find_one("v21-c1-tm56-3s", "aux27_scaler.npz"))
    enc_tm = BACKBONE_REGISTRY.build("terramind_v1_base", pretrained=True, modalities=["S2L2A", "S1GRD"], bands={"S2L2A": S2_BAND_NAMES})
    m_tm = TerraMindHead(enc_tm, tm_dim=2304, aux_ch=27).to(device).eval()
    acc = None
    ckpts = [find_one("v21-c1-tm56-3s", f"tm56_s{s}.pt") for s in (43, 44, 45)]
    for cp in ckpts:
        m_tm.load_state_dict(torch.load(cp, map_location=device, weights_only=True), strict=False)
        g = run_tta_groups(lambda a, b, c: m_tm(a, b, c), [s2_27, s1_27, aux_27], len(y_va), device, bs=96)
        acc = g if acc is None else {k: acc[k] + g[k] for k in g}
    record_member("tm56_3s", {k: v / len(ckpts) for k, v in acc.items()}, time.monotonic() - tm0)
    del s2_27, s1_27, aux_27

    # --- 3. v22_a2_winner_3s (p50_g1_base, same TerraMind Base arch, 3 seeds) ---
    tm0 = time.monotonic()
    s2_a2, s1_a2, aux_a2 = build_tm_val(x33_va, t6_va, re9_va, rad8_va, "aux27", find_one("v22-a2-tm56-seeds", "aux27_scaler.npz"))
    ckpts = [
        find_one("v22-a2-tm56-screen", "p50_g1_base.pt"),
        find_one("v22-a2-tm56-seeds",  "p50_g1_base_s43.pt"),
        find_one("v22-a2-tm56-seeds",  "p50_g1_base_s44.pt"),
    ]
    acc = None
    for cp in ckpts:
        m_tm.load_state_dict(torch.load(cp, map_location=device, weights_only=True), strict=False)
        g = run_tta_groups(lambda a, b, c: m_tm(a, b, c), [s2_a2, s1_a2, aux_a2], len(y_va), device, bs=96)
        acc = g if acc is None else {k: acc[k] + g[k] for k in g}
    record_member("v22_a2_winner_3s", {k: v / len(ckpts) for k, v in acc.items()}, time.monotonic() - tm0)
    del s2_a2, s1_a2, aux_a2, m_tm, enc_tm
    torch.cuda.empty_cache()

    # --- 4. prithvi56 (Prithvi-EO 2.0 300M, 2 seeds) ---
    tm0 = time.monotonic()
    opt_p, aux_p = build_prithvi_val(x33_va, t6_va, re9_va, rad8_va, find_one("v21-c2-prithvi56", "prithvi_aux30_scaler.npz"))
    enc_p = BACKBONE_REGISTRY.build("prithvi_eo_v2_300", pretrained=True, num_frames=3, img_size=64, bands=P_BANDS).to(device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        feat_dim = int(pool_prithvi(enc_p(torch.zeros(2, 6, 3, 64, 64, device=device))).shape[1])
    m_p = PrithviFusionHead(enc_p, feat_dim=feat_dim, aux_dim=192).to(device).eval()
    ckpts = [find_one("v21-c2-prithvi56", f"prithvi56_s{s}.pt") for s in (42, 43)]
    acc = None
    for cp in ckpts:
        m_p.load_state_dict(torch.load(cp, map_location=device, weights_only=True), strict=False)
        g = run_tta_groups(lambda a, b: m_p(a, b), [opt_p, aux_p], len(y_va), device, bs=64)
        acc = g if acc is None else {k: acc[k] + g[k] for k in g}
    record_member("prithvi56", {k: v / len(ckpts) for k, v in acc.items()}, time.monotonic() - tm0)
    del opt_p, aux_p, m_p, enc_p
    torch.cuda.empty_cache()

    # --- 5. tm_large56 (TerraMind v1 Large 300M, 2 seeds) ---
    tm0 = time.monotonic()
    s2_30, s1_30, aux_30 = build_tm_val(x33_va, t6_va, re9_va, rad8_va, "aux30", find_one("v21-c4-tm-large56", "tm_large_aux30_scaler.npz"))
    enc_l = BACKBONE_REGISTRY.build("terramind_v1_large", pretrained=True, modalities=["S2L2A", "S1GRD"], bands={"S2L2A": S2_BAND_NAMES}).to(device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        raw = enc_l({"S2L2A": torch.zeros(6, 10, 64, 64, device=device), "S1GRD": torch.zeros(6, 2, 64, 64, device=device)})
        if isinstance(raw, (tuple, list)):
            raw = raw[-1]
        d_tok = raw.shape[-1] if raw.ndim in (2, 3) else raw.shape[1]
    tm_dim = int(3 * d_tok)
    m_l = TerraMindHead(enc_l, tm_dim=tm_dim, aux_ch=30).to(device).eval()
    ckpts = [find_one("v21-c4-tm-large56", f"tm_large56_s{s}.pt") for s in (42, 43)]
    acc = None
    for cp in ckpts:
        m_l.load_state_dict(torch.load(cp, map_location=device, weights_only=True), strict=False)
        g = run_tta_groups(lambda a, b, c: m_l(a, b, c), [s2_30, s1_30, aux_30], len(y_va), device, bs=48)
        acc = g if acc is None else {k: acc[k] + g[k] for k in g}
    record_member("tm_large56", {k: v / len(ckpts) for k, v in acc.items()}, time.monotonic() - tm0)
    del s2_30, s1_30, aux_30, m_l, enc_l
    torch.cuda.empty_cache()

    # --- 6. Evaluate 9-fold whole-block CV ensembles across 27 validation blocks ---
    ub = np.unique(b_va)
    perm = np.random.default_rng(SEED).permutation(ub)
    folds = [perm[i::9] for i in range(9)]
    members = ["tm56_3s", "prithvi56", "dynlocal56_3s", "tm_large56", "catboost56", "v22_a2_winner_3s"]
    neural_members = [m for m in members if m != "catboost56"]

    oof_ref, m_ref, mg_ref = eval_blockcv(saved_val, members, y_va, b_va, va_gold_mask, folds)
    log(f"\nREF V22_ENS_PRIMARY (saved D4-8) | OA={m_ref['oa']:.5f} F1={m_ref['f1']:.5f} NLL={m_ref['nll']:.5f} | gold={mg_ref['oa']:.4f}")

    ens_rows = [dict(
        strategy="V22_SAVED_D4_8", scope="saved_ref",
        oa=round(m_ref["oa"], 5), macro_f1=round(m_ref["f1"], 5), nll=round(m_ref["nll"], 5),
        d_oa=0.0, d_oa_lo=0.0, d_oa_hi=0.0, d_f1=0.0, d_f1_lo=0.0, d_f1_hi=0.0, d_nll=0.0, d_nll_lo=0.0, d_nll_hi=0.0,
        gold_oa=round(mg_ref["oa"], 5), gold_f1=round(mg_ref["f1"], 5),
        pair_forest_f1=round(m_ref["pair_forest_f1"], 5), pair_mining_f1=round(m_ref["pair_mining_f1"], 5), pair_crop_f1=round(m_ref["pair_crop_f1"], 5),
    )]

    vnames = list(next(iter(member_variants.values())).keys())
    best_all_nll, best_all_vname = np.inf, "TTA8_D4"
    for vn in vnames:
        ld = {m: (saved_val[m] if m == "catboost56" else member_variants[m][vn]) for m in members}
        oof_v, mv, mgv = eval_blockcv(ld, members, y_va, b_va, va_gold_mask, folds)
        ci = paired_boot(oof_v, oof_ref, y_va, b_va)
        row = dict(
            strategy=f"ALL5_{vn}", scope="all_5_neural",
            oa=round(mv["oa"], 5), macro_f1=round(mv["f1"], 5), nll=round(mv["nll"], 5),
            d_oa=round(mv["oa"] - m_ref["oa"], 5), d_oa_lo=round(ci["d_oa_lo"], 5), d_oa_hi=round(ci["d_oa_hi"], 5),
            d_f1=round(mv["f1"] - m_ref["f1"], 5), d_f1_lo=round(ci["d_f1_lo"], 5), d_f1_hi=round(ci["d_f1_hi"], 5),
            d_nll=round(mv["nll"] - m_ref["nll"], 5), d_nll_lo=round(ci["d_nll_lo"], 5), d_nll_hi=round(ci["d_nll_hi"], 5),
            gold_oa=round(mgv["oa"], 5), gold_f1=round(mgv["f1"], 5),
            pair_forest_f1=round(mv["pair_forest_f1"], 5), pair_mining_f1=round(mv["pair_mining_f1"], 5), pair_crop_f1=round(mv["pair_crop_f1"], 5),
        )
        ens_rows.append(row)
        log(f"ENS ALL5_{vn:16s} | OA={mv['oa']:.4f} F1={mv['f1']:.4f} NLL={mv['nll']:.4f} | ΔNLL=[{ci['d_nll_lo']:+.4f},{ci['d_nll_hi']:+.4f}] | gold={mgv['oa']:.4f}")
        if mv["nll"] < best_all_nll:
            best_all_nll, best_all_vname = mv["nll"], vn

    # Also test per-member best TTA swapped individually (single-member sanity)
    for mn in neural_members:
        best_mv = min(vnames, key=lambda vn: eval_m(member_variants[mn][vn], y_va)["nll"])
        ld = dict(saved_val)
        ld[mn] = member_variants[mn][best_mv]
        oof_v, mv, mgv = eval_blockcv(ld, members, y_va, b_va, va_gold_mask, folds)
        ci = paired_boot(oof_v, oof_ref, y_va, b_va)
        ens_rows.append(dict(
            strategy=f"ONE_{mn}_{best_mv}", scope=f"single_{mn}",
            oa=round(mv["oa"], 5), macro_f1=round(mv["f1"], 5), nll=round(mv["nll"], 5),
            d_oa=round(mv["oa"] - m_ref["oa"], 5), d_oa_lo=round(ci["d_oa_lo"], 5), d_oa_hi=round(ci["d_oa_hi"], 5),
            d_f1=round(mv["f1"] - m_ref["f1"], 5), d_f1_lo=round(ci["d_f1_lo"], 5), d_f1_hi=round(ci["d_f1_hi"], 5),
            d_nll=round(mv["nll"] - m_ref["nll"], 5), d_nll_lo=round(ci["d_nll_lo"], 5), d_nll_hi=round(ci["d_nll_hi"], 5),
            gold_oa=round(mgv["oa"], 5), gold_f1=round(mgv["f1"], 5),
            pair_forest_f1=round(mv["pair_forest_f1"], 5), pair_mining_f1=round(mv["pair_mining_f1"], 5), pair_crop_f1=round(mv["pair_crop_f1"], 5),
        ))

    # Save best TTA validation logits for all 5 neural members (for Step 4 consolidation)
    save_dict = dict(id=ids_va, y=y_va, block_id=b_va, best_all_variant=np.array(best_all_vname))
    for mn in neural_members:
        save_dict[f"{mn}_best_all"] = member_variants[mn][best_all_vname].astype(np.float32)
        save_dict[f"{mn}_TTA_SHIFT5_WTD"] = member_variants[mn]["TTA_SHIFT5_WTD"].astype(np.float32)
        save_dict[f"{mn}_TTA_FULL_48"] = member_variants[mn]["TTA_FULL_48"].astype(np.float32)
    np.savez_compressed(OUT / "m3_best_tta_val_logits.npz", **save_dict)

    pd.DataFrame(member_rows).to_csv(OUT / "m3_tta_member_results.csv", index=False)
    df_ens = pd.DataFrame(ens_rows).sort_values("nll").reset_index(drop=True)
    df_ens.to_csv(OUT / "m3_tta_ensemble_results.csv", index=False)

    summary = dict(
        status="COMPLETE_VAL_ONLY",
        split_fingerprint=EXPECTED_FP,
        holdout_touched=False,
        note_d4_already_in_v22=True,
        parity_checks=parity_report,
        best_all5_variant=best_all_vname,
        best_ensemble_row=df_ens.iloc[0].to_dict(),
        v22_saved_ref=dict(oa=round(m_ref["oa"], 5), macro_f1=round(m_ref["f1"], 5), nll=round(m_ref["nll"], 5), gold_oa=round(mg_ref["oa"], 5)),
        elapsed_sec=round(time.monotonic() - t_start, 1),
    )
    (OUT / "m3_tta_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"DONE v23_m3_tta_val | best_all5={best_all_vname} | elapsed={summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
