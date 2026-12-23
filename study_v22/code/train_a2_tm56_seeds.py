"""V2.2 Task A2 Multi-Seed: Locked 3-seed (42, 43, 44) evaluation & val-only V2.1 ensemble check on TerraMind v1 Base.

Candidates (locked in study_v22/PLAN.md commit b560937):
  - p00_g1_base   (p=0.0, g=1.0, split_pool=False)  [reuse seed 42, train 43, 44]
  - p50_g1_base   (p=0.5, g=1.0, split_pool=False)  [reuse seed 42, train 43, 44]
  - p30_g3_ctrmix (p=0.3, g=3.0, split_pool=True)   [reuse seed 42, train 43, 44]
  - p50_g3_ctrmix (p=0.5, g=3.0, split_pool=True)   [train 42, 43, 44]

Locked selection rule:
  1. Gate: mean val macro F1 (seeds 42, 43, 44) >= p00_g1_base mean val macro F1 - 0.005.
  2. Rank: lowest mean_s[(val_NLL + val_gold_NLL + val_pasted_NLL) / 3] across seeds 42, 43, 44.
  Also logs 3-seed logit-averaged metrics and val-temperature-scaled 3-NLL for transparency.

STRICT HOLDOUT:
  - Saves a2_final_winner_3s_{calibration,test,blind}.npz SILENTLY (ZERO metrics computed/printed on cal/test/blind).
  - V2.1 ensemble add/swap check reads ONLY *_validation.npz across the 27 validation blocks (9-fold block CV).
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import accuracy_score, f1_score
from terratorch.registry import BACKBONE_REGISTRY

from v21_common import EXPECTED_FP, NAMES, compute_phys21_chunk, load_v2_21x21, log, one, save_roles, save_split_npz, seed_all
from v21_features56 import compute_re_idx12_chunk, load_v21_extra

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
BASE_SEED = 42
SEEDS = (42, 43, 44)
WALLCLOCK_GUARD_SEC = 36000.0  # 10 h safety margin inside Kaggle 12 h limit

S2_BAND_NAMES = [
    "BLUE", "GREEN", "RED", "RED_EDGE_1", "RED_EDGE_2",
    "RED_EDGE_3", "NIR_BROAD", "NIR_NARROW", "SWIR_1", "SWIR_2",
]
S2_MEAN = [1503.317, 1718.197, 1853.910, 2199.100, 2779.975, 2987.011, 3083.234, 3132.220, 2424.884, 1857.648]
S2_STD = [2141.107, 2038.973, 2134.138, 2085.321, 1889.926, 1820.257, 1871.918, 1753.829, 1434.311, 1334.311]
S1_MEAN = [-12.599, -20.293]
S1_STD = [5.195, 5.890]
AUX_CH = 27


def find_one_in(root, slug_frag, filename):
    hits = [p for p in Path(root).rglob(filename) if slug_frag in str(p.parent)]
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 {filename} under *{slug_frag}*, got {len(hits)}: {hits}")
    return hits[0]


def build_inputs(x33, t6, re9, rad8, tr_idx=None, aux_mu=None, aux_sd=None):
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
            xb = x33[s:e].astype(np.float32)
            rb = re9[s:e].astype(np.float32)
            rdb = rad8[s:e].astype(np.float32)
            tb = t6[s:e].astype(np.float32)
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
            aux[s:e] = np.concatenate([
                tb, rdb[..., 6:8], xb[..., 32:33], p21[..., 0:9], ri12[..., 0:9],
            ], axis=-1).transpose(0, 3, 1, 2)

    if aux_mu is None:
        assert tr_idx is not None
        fit = np.where(np.isfinite(aux[tr_idx]), aux[tr_idx], np.nan)
        aux_mu = np.nanmean(fit, axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
        aux_sd = np.nanstd(fit, axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
        aux_sd = np.where(aux_sd < 1e-6, 1.0, aux_sd)
        np.savez(OUT / "aux27_scaler.npz", mean=aux_mu, std=aux_sd)
    aux = np.clip(np.nan_to_num((aux - aux_mu[None, :, None, None]) / aux_sd[None, :, None, None], nan=0.0), -10.0, 10.0).astype(np.float16)
    return s2, s1, aux, aux_mu, aux_sd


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


def load_gold_conf(root, n_total):
    with np.load(one(root, "site_windows.npz"), allow_pickle=False) as z:
        gconf = z["conf"].reshape(-1).astype(int)
    gold_conf = np.zeros(n_total, dtype=int)
    gold_conf[:len(gconf)] = gconf
    is_gold = np.zeros(n_total, dtype=bool)
    is_gold[:len(gconf)] = True
    return is_gold, gold_conf


def build_class_pools(idx, y):
    return {c: idx[y[idx] != c] for c in range(10)}


def build_val_pasted(s2_np, s1_np, aux_np, y, va_idx):
    # Exact same seed as screen (42 + 777) for 100% comparable val_pasted proxy!
    rng = np.random.default_rng(BASE_SEED + 777)
    by_cls_va = build_class_pools(va_idx, y)
    n = len(va_idx)
    p2 = np.empty((n, 3, 10, 21, 21), dtype=np.float16)
    p1 = np.empty((n, 3, 2, 21, 21), dtype=np.float16)
    pa = np.empty((n, AUX_CH, 21, 21), dtype=np.float16)
    for k, idx in enumerate(va_idx):
        di = int(rng.choice(by_cls_va[int(y[idx])]))
        a = make_context_paste_mask(rng)
        p2[k] = (a[None, None] * s2_np[idx].astype(np.float32) + (1.0 - a[None, None]) * s2_np[di].astype(np.float32)).astype(np.float16)
        p1[k] = (a[None, None] * s1_np[idx].astype(np.float32) + (1.0 - a[None, None]) * s1_np[di].astype(np.float32)).astype(np.float16)
        ax = a[None] * aux_np[idx].astype(np.float32) + (1.0 - a[None]) * aux_np[di].astype(np.float32)
        ax[0:6] = 0.0
        pa[k] = ax.astype(np.float16)
    log("VAL_PASTED_READY", p2.shape)
    return torch.from_numpy(p2), torch.from_numpy(p1), torch.from_numpy(pa)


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
    def __init__(self, encoder, aux_dim=192, n_classes=10, split_pool=False):
        super().__init__()
        self.encoder = encoder
        self.split_pool = split_pool
        self.registers = getattr(encoder, "num_register_tokens", 0) or 0
        self.aux_cnn = TerrainAuxCNN27(AUX_CH, aux_dim)
        tm_dim = 4608 if split_pool else 2304
        self.head = nn.Sequential(
            nn.LayerNorm(tm_dim + aux_dim), nn.Dropout(0.30),
            nn.Linear(tm_dim + aux_dim, 512), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(512, n_classes),
        )
        w4 = torch.ones(4, 4, dtype=torch.float32)
        w4[1:3, 1:3] = 2.0
        self.register_buffer("pool_w16", (w4 / w4.sum()).reshape(1, 16, 1))
        self.register_buffer("inner_idx", torch.tensor([5, 6, 9, 10], dtype=torch.long))
        self.register_buffer("outer_idx", torch.tensor([0, 1, 2, 3, 4, 7, 8, 11, 12, 13, 14, 15], dtype=torch.long))

    def pool_tokens(self, z):
        if isinstance(z, (tuple, list)):
            z = z[-1]
        if z.ndim == 4:
            z = z.flatten(2).transpose(1, 2)
        elif z.ndim == 3:
            z = z[:, self.registers:]
        z = z.float()
        if z.shape[1] == 16:
            if self.split_pool:
                return torch.cat([z.index_select(1, self.inner_idx).mean(1), z.index_select(1, self.outer_idx).mean(1)], dim=1)
            return (z * self.pool_w16).sum(1)
        return torch.cat([z.mean(1), z.mean(1)], dim=1) if self.split_pool else z.mean(1)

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


def fit_temp(logits_np, y_true):
    z = logits_np.astype(np.float64)
    def obj(log_t):
        t = math.exp(log_t)
        lsm = log_softmax(z / t, axis=1)
        return float(-lsm[np.arange(len(y_true)), y_true].mean())
    res = minimize_scalar(obj, bounds=(math.log(0.25), math.log(4.0)), method="bounded")
    return float(math.exp(res.x))


def eval_metrics_dict(logits_np, y_true, T=1.0):
    probs = softmax(logits_np.astype(np.float64) / T, axis=1)
    pred = probs.argmax(1)
    nll = float(-np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)).mean())
    return dict(
        n=int(len(y_true)),
        oa=round(float(accuracy_score(y_true, pred)), 4),
        macro_f1=round(float(f1_score(y_true, pred, average="macro", zero_division=0)), 4),
        nll=round(nll, 4),
    )


def val_only_ensemble_check(root, data, va_gold_mask, cand_3s_val_logits, winner_name):
    """Strict validation-only 9-fold whole-block CV across the 27 val blocks (ZERO test/blind loaded!)."""
    va = data["va"]
    y_va = data["y"][va]
    b_va = data["blocks"][va]
    ids_va = data["ids"][va]

    v21_specs = [
        ("tm56_3s",       "v21-c1-tm56-3s",    "tm56_3s_validation.npz"),
        ("prithvi56",     "v21-c2-prithvi56",  "prithvi56_validation.npz"),
        ("dynlocal56_3s", "v21-c3-full163-3s", "dynlocal56_3s_validation.npz"),
        ("tm_large56",    "v21-c4-tm-large56", "tm_large56_validation.npz"),
        ("catboost56",    "v21-b3-gbdt56",     "catboost56_validation.npz"),
    ]
    v21_logits = {}
    for mname, slug, fn in v21_specs:
        p = find_one_in(root, slug, fn)
        with np.load(p, allow_pickle=False) as z:
            assert np.array_equal(z["id"].astype(str), ids_va), f"{mname}: val id mismatch"
            assert np.array_equal(z["y"].astype(int), y_va), f"{mname}: val y mismatch"
            v21_logits[mname] = z["logits"].astype(np.float64)

    # Deterministic 9-fold whole-block partition of the 27 validation blocks (3 blocks/fold)
    ub = np.unique(b_va)
    assert len(ub) == 27
    perm = np.random.default_rng(BASE_SEED).permutation(ub)
    folds = [perm[i::9] for i in range(9)]

    def eval_ens_cv(member_dict):
        names = list(member_dict.keys())
        oof_z = np.zeros((len(y_va), 10), dtype=np.float64)
        for hb in folds:
            m_val = np.isin(b_va, hb)
            m_trn = ~m_val
            z_trn_ens = np.zeros((int(m_trn.sum()), 10), dtype=np.float64)
            z_val_ens = np.zeros((int(m_val.sum()), 10), dtype=np.float64)
            for mn in names:
                Tm = fit_temp(member_dict[mn][m_trn], y_va[m_trn])
                z_trn_ens += member_dict[mn][m_trn] / Tm
                z_val_ens += member_dict[mn][m_val] / Tm
            z_trn_ens /= len(names)
            z_val_ens /= len(names)
            Te = fit_temp(z_trn_ens, y_va[m_trn])
            oof_z[m_val] = z_val_ens / Te
        m_all = eval_metrics_dict(oof_z, y_va)
        m_gld = eval_metrics_dict(oof_z[va_gold_mask], y_va[va_gold_mask])
        return dict(val=m_all, val_gold=m_gld)

    base_members = dict(v21_logits)
    out = {"V21_ENS_PRIMARY": eval_ens_cv(base_members)}
    log(f"VAL_ENS V21_ENS_PRIMARY | val={out['V21_ENS_PRIMARY']['val']} | gold={out['V21_ENS_PRIMARY']['val_gold']}")

    for cname, zc in cand_3s_val_logits.items():
        swap_m = {k: v for k, v in base_members.items() if k != "tm56_3s"}
        swap_m[f"a2_{cname}"] = zc.astype(np.float64)
        add_m = dict(base_members)
        add_m[f"a2_{cname}"] = zc.astype(np.float64)
        out[f"SWAP_{cname}"] = eval_ens_cv(swap_m)
        out[f"ADD_{cname}"] = eval_ens_cv(add_m)
        tag = " [WINNER]" if cname == winner_name else ""
        log(f"VAL_ENS SWAP_{cname}{tag} | val={out[f'SWAP_{cname}']['val']} | gold={out[f'SWAP_{cname}']['val_gold']}")
        log(f"VAL_ENS ADD_{cname}{tag}  | val={out[f'ADD_{cname}']['val']} | gold={out[f'ADD_{cname}']['val_gold']}")

    out["winner"] = winner_name
    out["winner_swap"] = out[f"SWAP_{winner_name}"]
    out["winner_add"] = out[f"ADD_{winner_name}"]
    (OUT / "a2_val_ensemble_check.json").write_text(json.dumps(out, indent=2))
    log("SAVED a2_val_ensemble_check.json (STRICTLY validation-only)")
    return out


def main():
    t_start = time.monotonic()
    assert torch.cuda.is_available()
    device = "cuda"
    log("GPU", torch.cuda.get_device_name(), "torch", torch.__version__, "terratorch", md.version("terratorch"))
    root = Path("/kaggle/input")
    data = load_v2_21x21(root, load_blind=True)
    save_roles(OUT, data)
    is_gold, gold_conf = load_gold_conf(root, len(data["y"]))
    tr, va, cal, te = data["tr"], data["va"], data["cal"], data["te"]
    y, bl = data["y"], data["blind"]
    va_gold_mask = is_gold[va]
    bl_idx = np.arange(len(bl["y"]))

    extra = load_v21_extra(root)
    s2_np, s1_np, aux_np, amu, asd = build_inputs(data["X21"], extra["t6_s"], extra["re9_s"], extra["rad8_s"], tr_idx=tr)
    s2_b_np, s1_b_np, aux_b_np, _, _ = build_inputs(bl["X21"], extra["t6_b"], extra["re9_b"], extra["rad8_b"], aux_mu=amu, aux_sd=asd)
    data["X21"] = None
    data["blind"]["X21"] = None
    extra.clear()

    # Verify aux27_scaler parity against a2-tm56-screen BEFORE reusing any seed-42 .pt checkpoint!
    scr_scaler_p = find_one_in(root, "v22-a2-tm56-screen", "aux27_scaler.npz")
    with np.load(scr_scaler_p, allow_pickle=False) as sz:
        d_mu = float(np.max(np.abs(sz["mean"] - amu)))
        d_sd = float(np.max(np.abs(sz["std"] - asd)))
    log(f"SCALER_PARITY vs a2-tm56-screen: max|d_mu|={d_mu:.2e} max|d_sd|={d_sd:.2e}")
    assert d_mu < 1e-4 and d_sd < 1e-4, f"Scaler mismatch: {d_mu}/{d_sd}"

    scr_sum_p = find_one_in(root, "v22-a2-tm56-screen", "screen_summary.json")
    scr_sum = json.loads(scr_sum_p.read_text())

    by_cls_tr = build_class_pools(tr, y)
    vp2, vp1, vpa = build_val_pasted(s2_np, s1_np, aux_np, y, va)

    s2_t, s1_t, aux_t = torch.from_numpy(s2_np), torch.from_numpy(s1_np), torch.from_numpy(aux_np)
    s2_b, s1_b, aux_b = torch.from_numpy(s2_b_np), torch.from_numpy(s1_b_np), torch.from_numpy(aux_b_np)

    def build_model(split_pool):
        enc = BACKBONE_REGISTRY.build("terramind_v1_base", pretrained=True, modalities=["S2L2A", "S1GRD"], bands={"S2L2A": S2_BAND_NAMES})
        for p in enc.parameters():
            p.requires_grad_(False)
        for blk in enc.encoder[-3:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        if hasattr(enc, "encoder_norm"):
            for p in enc.encoder_norm.parameters():
                p.requires_grad_(True)
        return TerraMindHead(enc, aux_dim=192, n_classes=10, split_pool=split_pool).to(device)

    Y = torch.from_numpy(y).to(device)
    cnts = np.bincount(y[tr], minlength=10).astype(np.float64)
    cls_w = torch.tensor((cnts.mean() / cnts) ** 0.50, dtype=torch.float32, device=device)

    candidates = [
        ("p00_g1_base",   0.0, 1.0, False, True),
        ("p50_g1_base",   0.5, 1.0, False, True),
        ("p30_g3_ctrmix", 0.3, 3.0, True,  True),
        ("p50_g3_ctrmix", 0.5, 3.0, True,  False),
    ]
    max_epochs, patience = 14, 4
    va_all_idx = np.arange(len(va))

    all_res = {}
    cand_3s_val_logits = {}
    ckpt_paths = {}  # (cname, seed) -> Path

    for cname, p_paste, g_mult, split_pool, reuse_s42 in candidates:
        all_res[cname] = {"p_paste": p_paste, "gold_w": g_mult, "split_pool": split_pool, "seeds": {}}
        zv_list, zp_list = [], []
        for seed in SEEDS:
            if time.monotonic() - t_start > WALLCLOCK_GUARD_SEC:
                raise RuntimeError(f"WALLCLOCK_GUARD triggered before {cname} s{seed}")
            tag = f"{cname}_s{seed}"
            seed_all(seed)
            model = build_model(split_pool)

            if seed == 42 and reuse_s42:
                src_ckpt = find_one_in(root, "v22-a2-tm56-screen", f"{cname}.pt")
                saved_sd = torch.load(src_ckpt, map_location=device, weights_only=True)
                model.load_state_dict(saved_sd, strict=False)
                ckpt_paths[(cname, seed)] = src_ckpt
                zv = predict_tta(model, s2_t, s1_t, aux_t, va, device, tta=8, bs=96)
                zp = predict_tta(model, vp2, vp1, vpa, va_all_idx, device, tta=8, bs=96)
                zv_np, zp_np = zv.numpy(), zp.numpy()
                m_val = eval_metrics_dict(zv_np, y[va])
                ref = scr_sum["configs"][cname]["val"]
                assert abs(m_val["oa"] - ref["oa"]) <= 0.002 and abs(m_val["macro_f1"] - ref["macro_f1"]) <= 0.002, (m_val, ref)
                log(f"REUSED_S42_VERIFIED {tag} | val={m_val} vs screen={ref}")
                best_ep, best_tag = scr_sum["configs"][cname]["best_ep"], scr_sum["configs"][cname]["best_tag"]
                reused_flag = True
                del saved_sd
            else:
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
                rng = np.random.default_rng(seed)
                ckpt = OUT / f"{tag}.pt"
                best_f1, best_ep, best_tag = -1.0, 0, "raw"
                samp_w_all = np.where(is_gold & (gold_conf >= 2), g_mult, 1.0).astype(np.float32)

                for ep in range(1, max_epochs + 1):
                    t0 = time.monotonic()
                    mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, max_epochs)))
                    opt.param_groups[0]["lr"] = 5e-4 * mult
                    opt.param_groups[1]["lr"] = 1.5e-5 * mult
                    model.train()
                    perm = rng.permutation(tr)
                    for s in range(0, len(perm), 64):
                        ix = perm[s:s + 64]
                        b2 = s2_t[ix].to(device, dtype=torch.float32, non_blocking=True)
                        b1 = s1_t[ix].to(device, dtype=torch.float32, non_blocking=True)
                        ba = aux_t[ix].to(device, dtype=torch.float32, non_blocking=True)
                        b2, b1, ba = apply_paste_batch(b2, b1, ba, y[ix], s2_t, s1_t, aux_t, by_cls_tr, rng, p_paste)
                        b2, b1, ba = aug_tuple(b2, b1, ba, rng)
                        sw = torch.from_numpy(samp_w_all[ix]).to(device)
                        sw = sw / sw.mean()
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast("cuda", dtype=torch.float16):
                            l = F.cross_entropy(model(b2, b1, ba), Y[ix], weight=cls_w, label_smoothing=0.02, reduction="none") * sw
                            loss = l.mean()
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
                    log(f"{tag} ep={ep:02d} raw={f1r:.4f} ema={f1e:.4f} best={best_f1:.4f}({best_tag}@{best_ep}) {time.monotonic()-t0:.1f}s")
                    if ep - best_ep >= patience and ep >= 8:
                        log(f"EARLY_STOP {tag} ep={ep} best_ep={best_ep}")
                        break

                saved_sd = torch.load(ckpt, map_location=device, weights_only=True)
                model.load_state_dict(saved_sd, strict=False)
                ckpt_paths[(cname, seed)] = ckpt
                zv = predict_tta(model, s2_t, s1_t, aux_t, va, device, tta=8, bs=96)
                zp = predict_tta(model, vp2, vp1, vpa, va_all_idx, device, tta=8, bs=96)
                zv_np, zp_np = zv.numpy(), zp.numpy()
                m_val = eval_metrics_dict(zv_np, y[va])
                reused_flag = False
                del opt, ema_params, saved_sd

            m_gold = eval_metrics_dict(zv_np[va_gold_mask], y[va][va_gold_mask])
            m_past = eval_metrics_dict(zp_np, y[va])
            t_val = fit_temp(zv_np, y[va])
            m_val_cal = eval_metrics_dict(zv_np, y[va], T=t_val)
            m_gold_cal = eval_metrics_dict(zv_np[va_gold_mask], y[va][va_gold_mask], T=t_val)
            m_past_cal = eval_metrics_dict(zp_np, y[va], T=t_val)
            avg3_nll = (m_val["nll"] + m_gold["nll"] + m_past["nll"]) / 3.0
            avg3_nll_cal = (m_val_cal["nll"] + m_gold_cal["nll"] + m_past_cal["nll"]) / 3.0

            save_split_npz(OUT, f"{tag}_validation", data["ids"][va], y[va], data["xy"][va], data["blocks"][va], zv_np, softmax(zv_np.astype(np.float64), axis=1))
            np.savez_compressed(OUT / f"{tag}_val_pasted.npz", id=data["ids"][va], y=y[va], logits=zp_np.astype(np.float32), probs=softmax(zp_np.astype(np.float64), axis=1).astype(np.float32))

            all_res[cname]["seeds"][str(seed)] = dict(
                reused=reused_flag, best_ep=best_ep, best_tag=best_tag, val_T=round(t_val, 4),
                val=m_val, val_gold=m_gold, val_pasted=m_past,
                val_cal_nll=m_val_cal["nll"], gold_cal_nll=m_gold_cal["nll"], pasted_cal_nll=m_past_cal["nll"],
                avg3_nll=round(avg3_nll, 5), avg3_nll_cal=round(avg3_nll_cal, 5),
            )
            zv_list.append(zv_np)
            zp_list.append(zp_np)
            log(f"SEED_RES {tag:18s} | val={m_val['oa']:.4f}/{m_val['macro_f1']:.4f}(nll={m_val['nll']:.4f}) | gold={m_gold['oa']:.4f}/{m_gold['macro_f1']:.4f}(nll={m_gold['nll']:.4f}) | pasted={m_past['oa']:.4f}/{m_past['macro_f1']:.4f}(nll={m_past['nll']:.4f}) | 3nll={avg3_nll:.4f}")
            del model
            torch.cuda.empty_cache()

        # Candidate aggregates across seeds 42, 43, 44
        sd_objs = [all_res[cname]["seeds"][str(s)] for s in SEEDS]
        all_res[cname]["mean_3s"] = dict(
            val_oa=round(float(np.mean([o["val"]["oa"] for o in sd_objs])), 5),
            val_f1=round(float(np.mean([o["val"]["macro_f1"] for o in sd_objs])), 5),
            val_nll=round(float(np.mean([o["val"]["nll"] for o in sd_objs])), 5),
            gold_oa=round(float(np.mean([o["val_gold"]["oa"] for o in sd_objs])), 5),
            gold_f1=round(float(np.mean([o["val_gold"]["macro_f1"] for o in sd_objs])), 5),
            gold_nll=round(float(np.mean([o["val_gold"]["nll"] for o in sd_objs])), 5),
            pasted_oa=round(float(np.mean([o["val_pasted"]["oa"] for o in sd_objs])), 5),
            pasted_f1=round(float(np.mean([o["val_pasted"]["macro_f1"] for o in sd_objs])), 5),
            pasted_nll=round(float(np.mean([o["val_pasted"]["nll"] for o in sd_objs])), 5),
            mean_3nll=round(float(np.mean([o["avg3_nll"] for o in sd_objs])), 5),
            mean_3nll_cal=round(float(np.mean([o["avg3_nll_cal"] for o in sd_objs])), 5),
        )
        z3v = np.mean(zv_list, axis=0)
        z3p = np.mean(zp_list, axis=0)
        cand_3s_val_logits[cname] = z3v
        t3 = fit_temp(z3v, y[va])
        e_val = eval_metrics_dict(z3v, y[va])
        e_gld = eval_metrics_dict(z3v[va_gold_mask], y[va][va_gold_mask])
        e_pst = eval_metrics_dict(z3p, y[va])
        e_3nll = (e_val["nll"] + e_gld["nll"] + e_pst["nll"]) / 3.0
        e_3nll_cal = (eval_metrics_dict(z3v, y[va], T=t3)["nll"] + eval_metrics_dict(z3v[va_gold_mask], y[va][va_gold_mask], T=t3)["nll"] + eval_metrics_dict(z3p, y[va], T=t3)["nll"]) / 3.0
        all_res[cname]["ens_3s_logit"] = dict(
            val_T=round(t3, 4), val=e_val, val_gold=e_gld, val_pasted=e_pst,
            avg3_nll=round(e_3nll, 5), avg3_nll_cal=round(e_3nll_cal, 5),
        )
        save_split_npz(OUT, f"{cname}_3s_validation", data["ids"][va], y[va], data["xy"][va], data["blocks"][va], z3v, softmax(z3v.astype(np.float64), axis=1))
        np.savez_compressed(OUT / f"{cname}_3s_val_pasted.npz", id=data["ids"][va], y=y[va], logits=z3p.astype(np.float32), probs=softmax(z3p.astype(np.float64), axis=1).astype(np.float32))
        log(f"CAND_3S {cname:14s} | mean_val_f1={all_res[cname]['mean_3s']['val_f1']:.4f} | mean_3nll={all_res[cname]['mean_3s']['mean_3nll']:.4f} (cal={all_res[cname]['mean_3s']['mean_3nll_cal']:.4f}) | ens_3nll={e_3nll:.4f}")

    # Apply LOCKED selection rule (mean val macro F1 >= p00 - 0.005, then lowest mean_3nll)
    p00_f1 = all_res["p00_g1_base"]["mean_3s"]["val_f1"]
    passing = []
    for cname, _, _, _, _ in candidates:
        mf1 = all_res[cname]["mean_3s"]["val_f1"]
        m3 = all_res[cname]["mean_3s"]["mean_3nll"]
        ok = mf1 >= (p00_f1 - 0.005)
        all_res[cname]["passes_f1_gate"] = bool(ok)
        if ok:
            passing.append((m3, cname))
    passing.sort()
    winner_name = passing[0][1]
    winner_split_pool = all_res[winner_name]["split_pool"]
    log(f"LOCKED_RULE_WINNER: {winner_name} | p00_mean_val_f1={p00_f1:.4f} | winner_mean_val_f1={all_res[winner_name]['mean_3s']['val_f1']:.4f} | winner_mean_3nll={all_res[winner_name]['mean_3s']['mean_3nll']:.5f}")

    # Silent holdout inference for WINNING 3-seed candidate ONLY (ZERO metrics printed/computed on cal/test/blind!)
    zc_list, zt_list, zb_list, zv_chk = [], [], [], []
    for seed in SEEDS:
        model = build_model(winner_split_pool)
        sd = torch.load(ckpt_paths[(winner_name, seed)], map_location=device, weights_only=True)
        model.load_state_dict(sd, strict=False)
        zv_chk.append(predict_tta(model, s2_t, s1_t, aux_t, va, device, tta=8, bs=96).numpy())
        zc_list.append(predict_tta(model, s2_t, s1_t, aux_t, cal, device, tta=8, bs=96).numpy())
        zt_list.append(predict_tta(model, s2_t, s1_t, aux_t, te, device, tta=8, bs=96).numpy())
        zb_list.append(predict_tta(model, s2_b, s1_b, aux_b, bl_idx, device, tta=8, bs=96).numpy())
        del model, sd
        torch.cuda.empty_cache()

    zv_w = np.mean(zv_chk, axis=0)
    zc_w = np.mean(zc_list, axis=0)
    zt_w = np.mean(zt_list, axis=0)
    zb_w = np.mean(zb_list, axis=0)
    save_split_npz(OUT, "a2_final_winner_3s_validation", data["ids"][va], y[va], data["xy"][va], data["blocks"][va], zv_w, softmax(zv_w.astype(np.float64), axis=1))
    save_split_npz(OUT, "a2_final_winner_3s_calibration", data["ids"][cal], y[cal], data["xy"][cal], data["blocks"][cal], zc_w, softmax(zc_w.astype(np.float64), axis=1))
    save_split_npz(OUT, "a2_final_winner_3s_test", data["ids"][te], y[te], data["xy"][te], data["blocks"][te], zt_w, softmax(zt_w.astype(np.float64), axis=1))
    save_split_npz(OUT, "a2_final_winner_3s_blind", bl["id"], bl["y"], bl["xy"], bl["block_id"], zb_w, softmax(zb_w.astype(np.float64), axis=1),
                   extra=dict(conf=bl["conf"], weights=bl["weights"]))
    log("SAVED a2_final_winner_3s_{validation,calibration,test,blind}.npz (SILENT holdout — zero test/blind scoring!)")

    # Validation-only V2.1 ensemble check (27 val blocks, 9-fold block CV)
    ens_check = val_only_ensemble_check(root, data, va_gold_mask, cand_3s_val_logits, winner_name)

    summary = dict(
        split_fingerprint=EXPECTED_FP,
        plan_commit="b560937",
        seeds=list(SEEDS),
        selection_rule="mean val macro F1 >= p00_g1_base - 0.005; then lowest mean_s[(val_nll + val_gold_nll + val_pasted_nll)/3]",
        p00_mean_val_f1=p00_f1,
        winner=winner_name,
        total_sec=round(time.monotonic() - t_start, 1),
        candidates=all_res,
        val_only_v21_ensemble_check=ens_check,
    )
    (OUT / "a2_seeds_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"FINISHED a2_tm56_seeds | winner={winner_name} | total_sec={time.monotonic() - t_start:.1f}")


if __name__ == "__main__":
    main()
