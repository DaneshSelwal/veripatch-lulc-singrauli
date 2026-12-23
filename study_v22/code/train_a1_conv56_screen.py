"""V2.2 Task A1: Seed-42 screen of feathered context-paste + gold-site upweighting on CenterConvNeXtSE (92 ch).

Key safeguards:
  - Keeps V2.1 100% locked; writes all outputs to /kaggle/working.
  - Paste donors and targets strictly from train (163 blocks) during training; validation-only donors
    with donor_y != y for fixed-seed val_pasted proxy.
  - Inner 5x5 core ([8:13, 8:13]) strictly alpha=1.0 (zero modification); 1-px feathered transition
    (alpha=0.5) outside random irregular 0..2 px margin; 6 terrain channels (75..80) zeroed on paste.
  - MANDATORY pre-training sanity gate asserts exact preservation, terrain zeroing, label invariance,
    outer-ring replacement, and saves paste_sanity_grid.png + paste_sanity_report.json.
  - Evaluates strictly on val, val_gold, and val_pasted (ZERO test/blind metrics printed).
"""
import copy
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from v21_common import EXPECTED_FP, NAMES, load_v2_21x21, log, one, save_roles, save_split_npz, seed_all
from v21_features56 import build_fp16_stack, load_v21_extra

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
TERRAIN_SLICE = slice(75, 81)  # Copernicus DEM GLO-30 (6 ch) in full56 92-ch stack
RGB_IDX = (22, 21, 20)         # sm_B4, sm_B3, sm_B2 for sanity visualization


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
    """Return (21, 21) float32 alpha mask: inner 5x5=1.0, irregular 0..2 px margin, 1-px feathered 0.5 edge."""
    yy, xx = np.mgrid[0:21, 0:21]
    dy = np.maximum(0, np.maximum(8 - yy, yy - 12)).astype(np.float32)
    dx = np.maximum(0, np.maximum(8 - xx, xx - 12)).astype(np.float32)
    # Random per-side margin (0..2 px) + smooth angular wobble
    base_top = float(rng.uniform(0.0, 2.0))
    base_bot = float(rng.uniform(0.0, 2.0))
    base_lft = float(rng.uniform(0.0, 2.0))
    base_rgt = float(rng.uniform(0.0, 2.0))
    ang = np.arctan2(yy - 10.0, xx - 10.0)
    wob = float(rng.uniform(0.0, 0.55)) * np.sin(2 * ang + float(rng.uniform(0, 2 * np.pi)))
    rad = np.sqrt((dy / np.where(yy < 8, base_top + 0.5, base_bot + 0.5)) ** 2 +
                  (dx / np.where(xx < 8, base_lft + 0.5, base_rgt + 0.5)) ** 2)
    # Binary core + irregular margin (strictly inside ~[6:15, 6:15])
    inner = (rad <= (1.0 + 0.25 * wob)) | ((yy >= 8) & (yy <= 12) & (xx >= 8) & (xx <= 12))
    # Ensure we never leak beyond margin=2 before feather
    inner &= (dy <= 2) & (dx <= 2)
    # 1-px feathered ring outside inner (4-connected dilation)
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
    by_cls = {}
    for c in range(10):
        by_cls[c] = idx[y[idx] != c]
        assert len(by_cls[c]) > 0, f"Empty other-class donor pool for class {c}"
    return by_cls


def paste_sanity_gate(A_np, y, tr_idx, by_cls_tr):
    """Mandatory pre-training check: asserts 5x5 core untouched, terrain zeroed, labels unchanged, ring replaced."""
    rng = np.random.default_rng(SEED + 101)
    picks = rng.choice(tr_idx, size=8, replace=False)
    non_terr = [c for c in range(A_np.shape[1]) if c < 75 or c >= 81]
    report = {"n_checked": 8, "samples": []}

    fig, axes = plt.subplots(6, 4, figsize=(8.8, 12.6))
    cols = ["Original (sm RGB)", "Donor (diff class)", "Alpha Mask", "Pasted (5x5 boxed)"]
    for j, t in enumerate(cols):
        axes[0, j].set_title(t, fontsize=10, fontweight="bold")

    def to_rgb(arr_chw):
        img = np.stack([arr_chw[c] for c in RGB_IDX], axis=-1).astype(np.float32)
        lo, hi = np.percentile(img, [2, 98])
        return np.clip((img - lo) / max(hi - lo, 1e-4), 0.0, 1.0)

    for i, idx in enumerate(picks):
        orig = A_np[idx].astype(np.float32).copy()
        yi = int(y[idx])
        d_idx = int(rng.choice(by_cls_tr[yi]))
        yd = int(y[d_idx])
        donor = A_np[d_idx].astype(np.float32)
        alpha = make_context_paste_mask(rng)
        pasted = alpha[None] * orig + (1.0 - alpha[None]) * donor
        pasted[TERRAIN_SLICE] = 0.0

        core_diff = float(np.max(np.abs(pasted[non_terr, 8:13, 8:13] - orig[non_terr, 8:13, 8:13])))
        terr_abs = float(np.max(np.abs(pasted[TERRAIN_SLICE])))
        outer_diff = float(np.mean(np.abs(pasted[non_terr, 0:3, 0:3] - orig[non_terr, 0:3, 0:3])))
        assert core_diff == 0.0, f"SANITY FAIL core modified: {core_diff}"
        assert terr_abs == 0.0, f"SANITY FAIL terrain not zeroed: {terr_abs}"
        assert yd != yi, f"SANITY FAIL donor class == target class ({yi})"
        assert outer_diff > 0.05, f"SANITY FAIL outer ring barely changed ({outer_diff})"
        report["samples"].append(dict(
            idx=int(idx), y=yi, y_name=NAMES[yi], donor_idx=d_idx, donor_y=yd, donor_name=NAMES[yd],
            core_max_diff=core_diff, terrain_max_abs=terr_abs, outer_mean_diff=round(outer_diff, 4),
            alpha_mean=round(float(alpha.mean()), 4),
        ))
        if i < 6:
            axes[i, 0].imshow(to_rgb(orig))
            axes[i, 0].set_ylabel(f"{NAMES[yi][:10]}\n<- {NAMES[yd][:10]}", fontsize=8)
            axes[i, 1].imshow(to_rgb(donor))
            axes[i, 2].imshow(alpha, vmin=0, vmax=1, cmap="gray")
            axes[i, 3].imshow(to_rgb(pasted))
            for j in range(4):
                axes[i, j].add_patch(plt.Rectangle((7.5, 7.5), 5, 5, fill=False, edgecolor="red", lw=1.2))
                axes[i, j].set_xticks([])
                axes[i, j].set_yticks([])

    fig.tight_layout()
    fig.savefig(OUT / "paste_sanity_grid.png", dpi=140)
    plt.close(fig)
    report["status"] = "PASS"
    (OUT / "paste_sanity_report.json").write_text(json.dumps(report, indent=2))
    log("PASTE_SANITY_GATE PASS (8/8 checked, core_diff=0.0, terr_abs=0.0)")


def build_val_pasted(A_np, y, va_idx):
    """Deterministic mixed-context proxy built STRICTLY from validation samples + validation donors."""
    rng = np.random.default_rng(SEED + 777)
    by_cls_va = build_class_pools(va_idx, y)
    out = np.empty((len(va_idx), A_np.shape[1], 21, 21), dtype=np.float16)
    for k, idx in enumerate(va_idx):
        orig = A_np[idx].astype(np.float32)
        d_idx = int(rng.choice(by_cls_va[int(y[idx])]))
        donor = A_np[d_idx].astype(np.float32)
        alpha = make_context_paste_mask(rng)
        pasted = alpha[None] * orig + (1.0 - alpha[None]) * donor
        pasted[TERRAIN_SLICE] = 0.0
        out[k] = pasted.astype(np.float16)
    log("VAL_PASTED_READY", out.shape)
    return torch.from_numpy(out)


def apply_context_paste_batch(xb, yb_np, A_cpu, by_cls_tr, rng, p_paste):
    if p_paste <= 0.0:
        return xb
    b = xb.shape[0]
    sel = np.flatnonzero(rng.random(b) < p_paste)
    if len(sel) == 0:
        return xb
    donors = np.array([int(rng.choice(by_cls_tr[int(yb_np[i])])) for i in sel], dtype=np.int64)
    masks = np.stack([make_context_paste_mask(rng) for _ in sel], axis=0)  # (M, 21, 21)
    dx = A_cpu[donors].to(xb.device, dtype=xb.dtype, non_blocking=True)
    am = torch.from_numpy(masks).to(xb.device, dtype=xb.dtype).unsqueeze(1)
    sel_t = torch.from_numpy(sel).to(xb.device)
    mixed = am * xb[sel_t] + (1.0 - am) * dx
    mixed[:, TERRAIN_SLICE] = 0.0
    xb = xb.clone()
    xb[sel_t] = mixed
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


def eval_metrics_dict(logits, y_true):
    probs = logits.softmax(1).numpy()
    pred = probs.argmax(1)
    nll = float(-np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)).mean())
    return dict(
        n=int(len(y_true)),
        oa=round(float(accuracy_score(y_true, pred)), 4),
        macro_f1=round(float(f1_score(y_true, pred, average="macro", zero_division=0)), 4),
        nll=round(nll, 4),
    )


def update_ema(ema, model, decay=0.995):
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm, alpha=1.0 - decay)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)


def main():
    t_start = time.monotonic()
    assert torch.cuda.is_available()
    device = "cuda"
    log("GPU", torch.cuda.get_device_name(), "torch", torch.__version__)
    root = Path("/kaggle/input")
    data = load_v2_21x21(root, load_blind=True)
    save_roles(OUT, data)
    is_gold, gold_conf = load_gold_conf(root, len(data["y"]))
    tr, va, cal, te = data["tr"], data["va"], data["cal"], data["te"]
    y, bl = data["y"], data["blind"]
    va_gold_mask = is_gold[va]
    log(f"GOLD_STATS tr_gold={int(is_gold[tr].sum())} tr_gold_c23={int((is_gold[tr] & (gold_conf[tr] >= 2)).sum())} va_gold={int(va_gold_mask.sum())}")

    extra = load_v21_extra(root)
    A_np, B_np, _, _ = build_fp16_stack(
        data["X21"], extra["t6_s"], extra["re9_s"], extra["rad8_s"],
        tr, mode="full56", out_dir=OUT,
        x33_b=bl["X21"], t6_b=extra["t6_b"], re9_b=extra["re9_b"], rad8_b=extra["rad8_b"],
    )
    data["X21"] = None
    data["blind"]["X21"] = None
    extra.clear()

    by_cls_tr = build_class_pools(tr, y)
    paste_sanity_gate(A_np, y, tr, by_cls_tr)
    V_pasted = build_val_pasted(A_np, y, va)
    A = torch.from_numpy(A_np)
    B = torch.from_numpy(B_np)

    Y = torch.from_numpy(y).to(device)
    cnts = np.bincount(y[tr], minlength=10).astype(np.float64)
    cls_w = torch.tensor((cnts.mean() / cnts) ** 0.50, dtype=torch.float32, device=device)

    configs = [
        ("p00_g1", 0.0, 1.0),
        ("p30_g1", 0.3, 1.0),
        ("p50_g1", 0.5, 1.0),
        ("p00_g3", 0.0, 3.0),
        ("p30_g3", 0.3, 3.0),
        ("p50_g3", 0.5, 3.0),
    ]
    epochs, patience, bs = 36, 10, 128
    results = {}
    base_f1 = None
    best_score = -1e9
    winner_name = None
    va_all_idx = np.arange(len(va))

    for cname, p_paste, g_mult in configs:
        if time.monotonic() - t_start > 9000.0:
            log(f"WALLCLOCK_GUARD stopping before {cname}")
            break
        seed_all(SEED)
        model = CenterConvNeXtSE(92, 160, 10, 0.06).to(device)
        ema = copy.deepcopy(model).eval()
        opt = torch.optim.AdamW(model.parameters(), lr=9e-4, weight_decay=0.05)
        scaler = torch.amp.GradScaler("cuda")
        rng = np.random.default_rng(SEED)
        ckpt = OUT / f"{cname}.pt"
        best_f1, best_ep, best_tag = -1.0, 0, "raw"

        samp_w_all = np.where(is_gold & (gold_conf >= 2), g_mult, 1.0).astype(np.float32)

        for ep in range(1, epochs + 1):
            t0 = time.monotonic()
            lr = 9e-4 * (ep / 3) if ep <= 3 else 9e-4 * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * (ep - 3) / max(1, epochs - 3))))
            for g in opt.param_groups:
                g["lr"] = lr

            model.train()
            perm = rng.permutation(tr)
            for s in range(0, len(perm), bs):
                ix = perm[s:s + bs]
                xb = A[ix].to(device, dtype=torch.float32, non_blocking=True)
                yb_np = y[ix]
                xb = apply_context_paste_batch(xb, yb_np, A, by_cls_tr, rng, p_paste)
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
            if ep in (1, 10, 20, 30, epochs) or cf1 == best_f1:
                log(f"{cname} ep={ep:02d} raw={f1r:.4f} ema={f1e:.4f} best={best_f1:.4f}({best_tag}@{best_ep}) {time.monotonic()-t0:.1f}s")
            if ep - best_ep >= patience and ep >= 16:
                log(f"EARLY_STOP {cname} ep={ep} best_ep={best_ep}")
                break

        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        zv = predict_tta(model, A, va, device, tta=8)
        zp = predict_tta(model, V_pasted, va_all_idx, device, tta=8)
        m_val = eval_metrics_dict(zv, y[va])
        m_gold = eval_metrics_dict(zv[va_gold_mask], y[va][va_gold_mask])
        m_past = eval_metrics_dict(zp, y[va])
        if cname == "p00_g1":
            base_f1 = m_val["macro_f1"]
        results[cname] = dict(p_paste=p_paste, gold_w=g_mult, best_ep=best_ep, best_tag=best_tag, val=m_val, val_gold=m_gold, val_pasted=m_past)
        log(f"SCREEN_RES {cname:8s} | val={m_val['oa']:.4f}/{m_val['macro_f1']:.4f}(nll={m_val['nll']:.4f}) | gold={m_gold['oa']:.4f}/{m_gold['macro_f1']:.4f} | pasted={m_past['oa']:.4f}/{m_past['macro_f1']:.4f}")

        # Accept rule: normal val F1 drop <= 0.005 vs baseline; rank by val_pasted F1 + 0.5*val_gold F1
        ok_base = (base_f1 is None) or (m_val["macro_f1"] >= base_f1 - 0.005)
        score = m_past["macro_f1"] + 0.5 * m_gold["macro_f1"] - (10.0 if not ok_base else 0.0)
        if score > best_score:
            best_score = score
            winner_name = cname

        # Keep silent split outputs only for current winner to save disk; overwrite when beaten
        if winner_name == cname:
            save_split_npz(OUT, "a1_winner_validation", data["ids"][va], y[va], data["xy"][va], data["blocks"][va], zv.numpy(), zv.softmax(1).numpy())
            zc = predict_tta(model, A, cal, device, tta=8)
            zt = predict_tta(model, A, te, device, tta=8)
            zb = predict_tta(model, B, np.arange(len(bl["y"])), device, tta=8)
            save_split_npz(OUT, "a1_winner_calibration", data["ids"][cal], y[cal], data["xy"][cal], data["blocks"][cal], zc.numpy(), zc.softmax(1).numpy())
            save_split_npz(OUT, "a1_winner_test", data["ids"][te], y[te], data["xy"][te], data["blocks"][te], zt.numpy(), zt.softmax(1).numpy())
            save_split_npz(OUT, "a1_winner_blind", bl["id"], bl["y"], bl["xy"], bl["block_id"], zb.numpy(), zb.softmax(1).numpy(),
                           extra=dict(conf=bl["conf"], weights=bl["weights"]))
        del model, ema
        torch.cuda.empty_cache()

    summary = dict(split_fingerprint=EXPECTED_FP, seed=SEED, winner=winner_name, base_val_f1=base_f1, configs=results)
    (OUT / "screen_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"FINISHED a1_conv56_screen | winner={winner_name}")


if __name__ == "__main__":
    main()
