"""V2.2 Task A1 Multi-Seed (2x T4 Parallel): Locked 3-seed (42, 43, 44) evaluation on CenterConvNeXtSE (92 ch).

Applies the EXACT locked selection rule from study_v22/PLAN.md (commit b560937):
  - Candidates: p00_g1, p50_g1, p30_g3, p50_g3 (mirroring A2: baseline + p50_g1 + p30_g3 + p50_g3).
  - Reuses verified seed-42 .pt checkpoints from sujalml/singrauli-v22-a1-conv56-screen (scaler parity asserted).
  - Trains seeds 43 & 44 (8 fast CNN runs, split 4 per GPU on 2x T4).
  - Gate: mean val macro F1 >= p00_g1 mean val macro F1 - 0.005.
  - Rank: lowest mean_s[(val_NLL + val_gold_NLL + val_pasted_NLL) / 3] across seeds 42, 43, 44.
  - Also logs 3-seed logit-averaged metrics and val-temperature-scaled 3-NLL.

STRICT HOLDOUT:
  - Saves a1_final_winner_3s_{validation,calibration,test,blind}.npz SILENTLY (ZERO metrics computed/printed on cal/test/blind!).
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import accuracy_score, f1_score

from v21_common import EXPECTED_FP, load_v2_21x21, log, one, save_roles, save_split_npz, seed_all
from v21_features56 import build_fp16_stack, load_v21_extra

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path("/tmp/a1_mmap_cache")
BASE_SEED = 42
SEEDS = (42, 43, 44)
TERRAIN_SLICE = slice(75, 81)

CONFIGS = {
    "p00_g1": (0.0, 1.0),
    "p50_g1": (0.5, 1.0),
    "p30_g3": (0.3, 3.0),
    "p50_g3": (0.5, 3.0),
}
CAND_ORDER = ("p00_g1", "p50_g1", "p30_g3", "p50_g3")


def find_one_in(root, slug_frag, filename):
    hits = [p for p in Path(root).rglob(filename) if slug_frag in str(p.parent)]
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 {filename} under *{slug_frag}*, got {len(hits)}: {hits}")
    return hits[0]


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


def build_val_pasted(A_np, y, va_idx):
    rng = np.random.default_rng(BASE_SEED + 777)
    by_cls_va = build_class_pools(va_idx, y)
    out = np.empty((len(va_idx), A_np.shape[1], 21, 21), dtype=np.float16)
    for k, idx in enumerate(va_idx):
        di = int(rng.choice(by_cls_va[int(y[idx])]))
        a = make_context_paste_mask(rng)
        p = a[None] * A_np[idx].astype(np.float32) + (1.0 - a[None]) * A_np[di].astype(np.float32)
        p[TERRAIN_SLICE] = 0.0
        out[k] = p.astype(np.float16)
    return out


def apply_context_paste_batch(xb, yb_np, A_cpu, by_cls_tr, rng, p_paste):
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


def update_ema(ema, model, decay=0.995):
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm, alpha=1.0 - decay)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)


def fit_temp(logits_np, y_true):
    z = logits_np.astype(np.float64)
    def obj(log_t):
        t = math.exp(log_t)
        return float(-log_softmax(z / t, axis=1)[np.arange(len(y_true)), y_true].mean())
    res = minimize_scalar(obj, bounds=(math.log(0.25), math.log(4.0)), method="bounded")
    return float(math.exp(res.x))


def eval_m(logits_np, y_true, T=1.0):
    probs = softmax(logits_np.astype(np.float64) / T, axis=1)
    pred = probs.argmax(1)
    nll = float(-np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)).mean())
    return dict(
        n=int(len(y_true)),
        oa=round(float(accuracy_score(y_true, pred)), 4),
        macro_f1=round(float(f1_score(y_true, pred, average="macro", zero_division=0)), 4),
        nll=round(nll, 4),
    )


def run_worker(gpu_label, tasks):
    device = "cuda:0"
    torch.cuda.set_device(0)
    log(f"[GPU{gpu_label}] START A1 worker | tasks={tasks}")
    root = Path("/kaggle/input")

    A_np = np.load(CACHE / "A.npy")
    B_np = np.load(CACHE / "B.npy")
    Vp_np = np.load(CACHE / "Vp.npy")
    A = torch.from_numpy(A_np)
    B = torch.from_numpy(B_np)
    Vp = torch.from_numpy(Vp_np)
    meta = np.load(CACHE / "meta.npz", allow_pickle=False)
    tr, va, cal, te = meta["tr"], meta["va"], meta["cal"], meta["te"]
    y, ids, xy, blocks = meta["y"], meta["ids"].astype(str), meta["xy"], meta["blocks"]
    is_gold, gold_conf = meta["is_gold"], meta["gold_conf"]
    bl_id, bl_y, bl_xy, bl_blk, bl_conf, bl_w = (
        meta["bl_id"].astype(str), meta["bl_y"], meta["bl_xy"], meta["bl_blk"], meta["bl_conf"], meta["bl_w"]
    )
    va_gold_mask = is_gold[va]
    va_all_idx = np.arange(len(va))
    bl_idx = np.arange(len(bl_y))
    by_cls_tr = build_class_pools(tr, y)
    Y = torch.from_numpy(y).to(device)
    cnts = np.bincount(y[tr], minlength=10).astype(np.float64)
    cls_w = torch.tensor((cnts.mean() / cnts) ** 0.50, dtype=torch.float32, device=device)

    scr_sum = json.loads(find_one_in(root, "v22-a1-conv56-screen", "screen_summary.json").read_text())
    epochs, patience, bs = 36, 10, 128

    for cname, seed in tasks:
        t_task = time.monotonic()
        p_paste, g_mult = CONFIGS[cname]
        tag = f"{cname}_s{seed}"
        seed_all(seed)
        model = CenterConvNeXtSE(92, 160, 10, 0.06).to(device)

        if seed == 42:
            src_ckpt = find_one_in(root, "v22-a1-conv56-screen", f"{cname}.pt")
            model.load_state_dict(torch.load(src_ckpt, map_location=device, weights_only=True))
            zv_np = predict_tta(model, A, va, device, tta=8).numpy()
            m_val = eval_m(zv_np, y[va])
            ref = scr_sum["configs"][cname]["val"]
            assert abs(m_val["oa"] - ref["oa"]) <= 0.002 and abs(m_val["macro_f1"] - ref["macro_f1"]) <= 0.002, (m_val, ref)
            best_ep, best_tag, reused_flag = scr_sum["configs"][cname]["best_ep"], scr_sum["configs"][cname]["best_tag"], True
            log(f"[GPU{gpu_label}] REUSED_S42_VERIFIED {tag} | val={m_val} vs screen={ref}")
        else:
            ema = copy.deepcopy(model).eval()
            opt = torch.optim.AdamW(model.parameters(), lr=9e-4, weight_decay=0.05)
            scaler = torch.amp.GradScaler("cuda")
            rng = np.random.default_rng(seed)
            ckpt = OUT / f"{tag}.pt"
            best_f1, best_ep, best_tag = -1.0, 0, "raw"
            samp_w_all = np.where(is_gold & (gold_conf >= 2), g_mult, 1.0).astype(np.float32)

            for ep in range(1, epochs + 1):
                lr = 9e-4 * (ep / 3) if ep <= 3 else 9e-4 * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * (ep - 3) / max(1, epochs - 3))))
                for g in opt.param_groups:
                    g["lr"] = lr
                model.train()
                perm = rng.permutation(tr)
                for s in range(0, len(perm), bs):
                    ix = perm[s:s + bs]
                    xb = A[ix].to(device, dtype=torch.float32, non_blocking=True)
                    xb = apply_context_paste_batch(xb, y[ix], A, by_cls_tr, rng, p_paste)
                    xb = augment_d4_and_noise(xb, rng)
                    yb = Y[ix]
                    sw = torch.from_numpy(samp_w_all[ix]).to(device)
                    sw = sw / sw.mean()
                    opt.zero_grad(set_to_none=True)
                    use_mix = (p_paste == 0.0) and (ep <= epochs - 6) and (rng.random() < 0.25)
                    with torch.autocast("cuda", dtype=torch.float16):
                        if use_mix:
                            lam = float(rng.beta(0.2, 0.2))
                            p2 = torch.randperm(len(xb), device=device)
                            z = model(lam * xb + (1.0 - lam) * xb[p2])
                            l1 = F.cross_entropy(z, yb, weight=cls_w, label_smoothing=0.02, reduction="none") * sw
                            l2 = F.cross_entropy(z, yb[p2], weight=cls_w, label_smoothing=0.02, reduction="none") * sw[p2]
                            loss = (lam * l1 + (1.0 - lam) * l2).mean()
                        else:
                            l = F.cross_entropy(model(xb), yb, weight=cls_w, label_smoothing=0.02, reduction="none") * sw
                            loss = l.mean()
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
                if ep in (1, 15, 25, epochs) or cf1 == best_f1:
                    log(f"[GPU{gpu_label}] {tag} ep={ep:02d} raw={f1r:.4f} ema={f1e:.4f} best={best_f1:.4f}({best_tag}@{best_ep})")
                if ep - best_ep >= patience and ep >= 16:
                    log(f"[GPU{gpu_label}] EARLY_STOP {tag} ep={ep} best_ep={best_ep}")
                    break

            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            zv_np = predict_tta(model, A, va, device, tta=8).numpy()
            m_val = eval_m(zv_np, y[va])
            reused_flag = False
            del ema, opt

        zp_np = predict_tta(model, Vp, va_all_idx, device, tta=8).numpy()
        m_gld = eval_m(zv_np[va_gold_mask], y[va][va_gold_mask])
        m_pst = eval_m(zp_np, y[va])
        tv = fit_temp(zv_np, y[va])
        a3 = (m_val["nll"] + m_gld["nll"] + m_pst["nll"]) / 3.0
        a3_cal = (eval_m(zv_np, y[va], tv)["nll"] + eval_m(zv_np[va_gold_mask], y[va][va_gold_mask], tv)["nll"] + eval_m(zp_np, y[va], tv)["nll"]) / 3.0

        save_split_npz(OUT, f"{tag}_validation", ids[va], y[va], xy[va], blocks[va], zv_np, softmax(zv_np.astype(np.float64), axis=1))
        np.savez_compressed(OUT / f"{tag}_val_pasted.npz", id=ids[va], y=y[va], logits=zp_np.astype(np.float32), probs=softmax(zp_np.astype(np.float64), axis=1).astype(np.float32))

        # Silent holdout saves (ZERO metrics computed/printed on cal/test/blind!)
        zc_np = predict_tta(model, A, cal, device, tta=8).numpy()
        zt_np = predict_tta(model, A, te, device, tta=8).numpy()
        zb_np = predict_tta(model, B, bl_idx, device, tta=8).numpy()
        save_split_npz(OUT, f"{tag}_calibration", ids[cal], y[cal], xy[cal], blocks[cal], zc_np, softmax(zc_np.astype(np.float64), axis=1))
        save_split_npz(OUT, f"{tag}_test", ids[te], y[te], xy[te], blocks[te], zt_np, softmax(zt_np.astype(np.float64), axis=1))
        save_split_npz(OUT, f"{tag}_blind", bl_id, bl_y, bl_xy, bl_blk, zb_np, softmax(zb_np.astype(np.float64), axis=1),
                       extra=dict(conf=bl_conf, weights=bl_w))

        rec = dict(
            cname=cname, seed=seed, reused=reused_flag, p_paste=p_paste, gold_w=g_mult,
            best_ep=best_ep, best_tag=best_tag, val_T=round(tv, 4),
            val=m_val, val_gold=m_gld, val_pasted=m_pst,
            avg3_nll=round(a3, 5), avg3_nll_cal=round(a3_cal, 5),
            elapsed_sec=round(time.monotonic() - t_task, 1),
        )
        (OUT / f"{tag}_val_metrics.json").write_text(json.dumps(rec, indent=2))
        log(f"[GPU{gpu_label}] DONE {tag} | val={m_val['oa']:.4f}/{m_val['macro_f1']:.4f}(nll={m_val['nll']:.4f}) | gold={m_gld['oa']:.4f}/{m_gld['macro_f1']:.4f}(nll={m_gld['nll']:.4f}) | pasted={m_pst['oa']:.4f}/{m_pst['macro_f1']:.4f}(nll={m_pst['nll']:.4f}) | 3nll={a3:.4f} | {rec['elapsed_sec']}s")
        del model
        torch.cuda.empty_cache()


def run_parent():
    t0 = time.monotonic()
    assert torch.cuda.is_available()
    n_gpus = torch.cuda.device_count()
    log(f"PARENT START A1 multi-seed | n_gpus={n_gpus}")
    root = Path("/kaggle/input")
    data = load_v2_21x21(root, load_blind=True)
    save_roles(OUT, data)
    with np.load(one(root, "site_windows.npz"), allow_pickle=False) as z:
        gconf = z["conf"].reshape(-1).astype(int)
    gold_conf = np.zeros(len(data["y"]), dtype=int)
    gold_conf[:len(gconf)] = gconf
    is_gold = np.zeros(len(data["y"]), dtype=bool)
    is_gold[:len(gconf)] = True

    tr, va, cal, te = data["tr"], data["va"], data["cal"], data["te"]
    y, bl = data["y"], data["blind"]
    extra = load_v21_extra(root)
    A_np, B_np, mu, sd = build_fp16_stack(
        data["X21"], extra["t6_s"], extra["re9_s"], extra["rad8_s"],
        tr, mode="full56", out_dir=OUT,
        x33_b=bl["X21"], t6_b=extra["t6_b"], re9_b=extra["re9_b"], rad8_b=extra["rad8_b"],
    )
    data["X21"] = None
    data["blind"]["X21"] = None
    extra.clear()

    # Scaler parity check vs a1-conv56-screen
    scr_sc = find_one_in(root, "v22-a1-conv56-screen", "scaler_full56.npz")
    with np.load(scr_sc, allow_pickle=False) as sz:
        d_mu = float(np.max(np.abs(sz["mean"] - mu)))
        d_sd = float(np.max(np.abs(sz["std"] - sd)))
    log(f"SCALER_PARITY vs a1-conv56-screen: max|d_mu|={d_mu:.2e} max|d_sd|={d_sd:.2e}")
    assert d_mu < 1e-4 and d_sd < 1e-4

    Vp_np = build_val_pasted(A_np, y, va)
    if CACHE.exists():
        shutil.rmtree(CACHE, ignore_errors=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / "A.npy", A_np)
    np.save(CACHE / "B.npy", B_np)
    np.save(CACHE / "Vp.npy", Vp_np)
    np.savez(
        CACHE / "meta.npz",
        tr=tr, va=va, cal=cal, te=te, y=y, ids=data["ids"], xy=data["xy"], blocks=data["blocks"],
        is_gold=is_gold, gold_conf=gold_conf,
        bl_id=bl["id"], bl_y=bl["y"], bl_xy=bl["xy"], bl_blk=bl["block_id"], bl_conf=bl["conf"], bl_w=bl["weights"],
    )
    del A_np, B_np, Vp_np, data, bl

    q0 = [("p00_g1", 42), ("p00_g1", 43), ("p00_g1", 44), ("p50_g1", 42), ("p50_g1", 43), ("p50_g1", 44)]
    q1 = [("p30_g3", 42), ("p30_g3", 43), ("p30_g3", 44), ("p50_g3", 42), ("p50_g3", 43), ("p50_g3", 44)]
    queues = [q0, q1] if n_gpus >= 2 else [q0 + q1]
    procs = []
    for g, q in enumerate(queues):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(g)
        procs.append((g, subprocess.Popen([sys.executable, __file__, "--worker", "--gpu", str(g), "--tasks", json.dumps(q)], env=env)))
    for g, p in procs:
        rc = p.wait()
        assert rc == 0, f"Worker GPU {g} failed rc={rc}"

    # Aggregate & apply locked 3-NLL selection rule (b560937)
    meta = np.load(CACHE / "meta.npz", allow_pickle=False)
    va_idx = meta["va"]
    y_va = meta["y"][va_idx]
    va_gold_mask = meta["is_gold"][va_idx]

    all_cands = {}
    for cname in CAND_ORDER:
        sd_objs = {str(s): json.loads((OUT / f"{cname}_s{s}_val_metrics.json").read_text()) for s in SEEDS}
        sl = list(sd_objs.values())
        zv_list = [np.load(OUT / f"{cname}_s{s}_validation.npz")["logits"].astype(np.float64) for s in SEEDS]
        zp_list = [np.load(OUT / f"{cname}_s{s}_val_pasted.npz")["logits"].astype(np.float64) for s in SEEDS]
        z3v, z3p = np.mean(zv_list, axis=0), np.mean(zp_list, axis=0)
        t3 = fit_temp(z3v, y_va)
        ev, eg, ep = eval_m(z3v, y_va), eval_m(z3v[va_gold_mask], y_va[va_gold_mask]), eval_m(z3p, y_va)
        e3 = (ev["nll"] + eg["nll"] + ep["nll"]) / 3.0
        e3_cal = (eval_m(z3v, y_va, t3)["nll"] + eval_m(z3v[va_gold_mask], y_va[va_gold_mask], t3)["nll"] + eval_m(z3p, y_va, t3)["nll"]) / 3.0
        m3 = dict(
            val_oa=round(float(np.mean([o["val"]["oa"] for o in sl])), 5),
            val_f1=round(float(np.mean([o["val"]["macro_f1"] for o in sl])), 5),
            val_nll=round(float(np.mean([o["val"]["nll"] for o in sl])), 5),
            gold_oa=round(float(np.mean([o["val_gold"]["oa"] for o in sl])), 5),
            gold_f1=round(float(np.mean([o["val_gold"]["macro_f1"] for o in sl])), 5),
            gold_nll=round(float(np.mean([o["val_gold"]["nll"] for o in sl])), 5),
            pasted_oa=round(float(np.mean([o["val_pasted"]["oa"] for o in sl])), 5),
            pasted_f1=round(float(np.mean([o["val_pasted"]["macro_f1"] for o in sl])), 5),
            pasted_nll=round(float(np.mean([o["val_pasted"]["nll"] for o in sl])), 5),
            mean_3nll=round(float(np.mean([o["avg3_nll"] for o in sl])), 5),
            mean_3nll_cal=round(float(np.mean([o["avg3_nll_cal"] for o in sl])), 5),
        )
        all_cands[cname] = dict(seeds=sd_objs, mean_3s=m3, ens_3s_logit=dict(val_T=round(t3, 4), val=ev, val_gold=eg, val_pasted=ep, avg3_nll=round(e3, 5), avg3_nll_cal=round(e3_cal, 5)))
        log(f"CAND_3S {cname:8s} | mean_val_f1={m3['val_f1']:.4f} | mean_3nll={m3['mean_3nll']:.5f} (cal={m3['mean_3nll_cal']:.5f}) | ens_3nll={e3:.5f}")

    p00_f1 = all_cands["p00_g1"]["mean_3s"]["val_f1"]
    passing = []
    for cname in CAND_ORDER:
        ok = all_cands[cname]["mean_3s"]["val_f1"] >= (p00_f1 - 0.005)
        all_cands[cname]["passes_f1_gate"] = bool(ok)
        if ok:
            passing.append((all_cands[cname]["mean_3s"]["mean_3nll"], cname))
    passing.sort()
    winner = passing[0][1]
    log(f"LOCKED_WINNER_A1: {winner} | p00_mean_val_f1={p00_f1:.4f} | winner_mean_val_f1={all_cands[winner]['mean_3s']['val_f1']:.4f} | winner_mean_3nll={all_cands[winner]['mean_3s']['mean_3nll']:.5f}")

    # Silently save 3-seed logit average for winning A1 candidate
    for split in ("validation", "calibration", "test", "blind"):
        zlist, ref_extra = [], None
        for seed in SEEDS:
            with np.load(OUT / f"{winner}_s{seed}_{split}.npz", allow_pickle=False) as z:
                zlist.append(z["logits"].astype(np.float64))
                if ref_extra is None:
                    ref_extra = {k: np.array(z[k], copy=True) for k in z.files if k not in ("logits", "probs")}
        zm = np.mean(zlist, axis=0)
        np.savez_compressed(OUT / f"a1_final_winner_3s_{split}.npz", logits=zm.astype(np.float32), probs=softmax(zm, axis=1).astype(np.float32), **ref_extra)
    log("SAVED a1_final_winner_3s_{validation,calibration,test,blind}.npz (SILENT holdout)")

    lock = dict(
        status="LOCKED_VAL_ONLY_BEFORE_TEST_BLIND",
        split_fingerprint=EXPECTED_FP,
        plan_commit="b560937",
        seeds=list(SEEDS),
        selection_rule="mean val macro F1 >= p00_g1 - 0.005; then lowest mean_s[(val_nll + val_gold_nll + val_pasted_nll)/3]",
        p00_mean_val_f1=p00_f1,
        winner=winner,
        candidates=all_cands,
        total_sec=round(time.monotonic() - t0, 1),
    )
    (OUT / "a1_lock.json").write_text(json.dumps(lock, indent=2))
    shutil.rmtree(CACHE, ignore_errors=True)
    log(f"FINISHED a1_conv56_seeds | winner={winner} | total_sec={lock['total_sec']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--tasks", default="[]")
    args = ap.parse_args()
    if args.worker:
        run_worker(args.gpu, [tuple(x) for x in json.loads(args.tasks)])
    else:
        run_parent()


if __name__ == "__main__":
    main()
