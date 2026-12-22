"""Job B4: Upgraded TerraMind v1 Base (10-band S2 + true 3-season S1 RTC + DEM late-fusion CNN).

Attaches daneshselwal/singrauli-v21-extra-terrain & daneshjangra/singrauli-v21-extra-stac.
Upgrades vs V2 TerraMind:
  - 10 S2 bands (adds Red-Edge B6, B7 & Narrow NIR B8A!)
  - TRUE seasonal S1 RTC VV/VH per period (pm, rb, sm) instead of one repeated annual composite
  - Full 21x21 context resized to 64x64 with 2x center-weighted 2x2 token pooling
  - Late-fusion CNN over [terrain6, S1_VV_std, S1_VH_std, NDVI_amp, 9 seasonal deltas] (18 ch)
  - LIVE end-to-end 2-block fine-tuning (last 2 ViT blocks + encoder_norm) with live D4 aug + TTAx4
  - weight_pow=0.50 (1/sqrt(n)), auto-adapting 2 seeds vs 1 seed (+TTA8) if epoch > 200 s.
STRICT ANTI-LEAKAGE: Logs metrics ONLY on validation (27 blocks); exports all splits silently.
"""
import copy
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
from sklearn.metrics import f1_score
from terratorch.registry import BACKBONE_REGISTRY

from v21_common import SEED, compute_phys21_chunk, load_v2_21x21, log, save_roles, save_split_npz, seed_all, val_report_only
from v21_features56 import load_v21_extra

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)

S2_BAND_NAMES = [
    "BLUE", "GREEN", "RED", "RED_EDGE_1", "RED_EDGE_2",
    "RED_EDGE_3", "NIR_BROAD", "NIR_NARROW", "SWIR_1", "SWIR_2",
]
FALLBACK_S2_MEAN = [1503.317, 1718.197, 1853.910, 2199.100, 2779.975, 2987.011, 3083.234, 3132.220, 2424.884, 1857.648]
FALLBACK_S2_STD = [2141.107, 2038.973, 2134.138, 2085.321, 1889.926, 1820.257, 1871.918, 1753.829, 1434.261, 1334.311]
S1_MEAN = [-12.599, -20.293]
S1_STD = [5.195, 5.890]


def get_tm_stats():
    try:
        from terratorch.models.backbones.terramind.model.tm_utils import PRETRAINING_MEAN, PRETRAINING_STD
        sm = [float(PRETRAINING_MEAN["untok_sen2l2a@224"][b]) for b in ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")]
        ss = [float(PRETRAINING_STD["untok_sen2l2a@224"][b]) for b in ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")]
        log("TM_STATS loaded from terratorch")
        return sm, ss
    except Exception as exc:
        log("TM_STATS fallback used:", type(exc).__name__, str(exc)[:80])
        return FALLBACK_S2_MEAN, FALLBACK_S2_STD


def build_raw_inputs(x33, t6, re9, rad8, s2_mu, s2_sd, tr_idx=None, aux_mu=None, aux_sd=None):
    """Build float16 CPU arrays: S2 (N,3,10,21,21), S1 (N,3,2,21,21), Aux (N,18,21,21)."""
    n = len(x33)
    s2 = np.empty((n, 3, 10, 21, 21), dtype=np.float16)
    s1 = np.empty((n, 3, 2, 21, 21), dtype=np.float16)
    aux = np.empty((n, 18, 21, 21), dtype=np.float32)

    m2 = np.array(s2_mu, np.float32)[None, :, None, None]
    sd2 = np.array(s2_sd, np.float32)[None, :, None, None]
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
            for si, off in enumerate((0, 10, 20)):
                # B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12
                arr = np.stack([
                    xb[..., off + 0], xb[..., off + 1], xb[..., off + 2], xb[..., off + 3],
                    rb[..., si * 3 + 0], rb[..., si * 3 + 1],
                    xb[..., off + 4], rb[..., si * 3 + 2],
                    xb[..., off + 5], xb[..., off + 6],
                ], axis=1) * 1e4
                arr = np.clip(np.nan_to_num((arr - m2) / sd2, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)
                s2[s:e, si] = arr.astype(np.float16)

                sar = np.stack([rdb[..., si * 2 + 0], rdb[..., si * 2 + 1]], axis=1)
                sar = np.clip(np.nan_to_num((sar - m1) / sd1, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)
                s1[s:e, si] = sar.astype(np.float16)

            # Aux 18 ch: terrain6 + S1_VV_std, S1_VH_std + NDVI_amp + 9 seasonal deltas
            aux_c = np.concatenate([
                tb, rdb[..., 6:8], xb[..., 32:33], p21[..., 0:9],
            ], axis=-1).transpose(0, 3, 1, 2)
            aux[s:e] = aux_c

    if aux_mu is None:
        assert tr_idx is not None
        fit = np.where(np.isfinite(aux[tr_idx]), aux[tr_idx], np.nan)
        aux_mu = np.nanmean(fit, axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
        aux_sd = np.nanstd(fit, axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
        aux_sd = np.where(aux_sd < 1e-6, 1.0, aux_sd)
        np.savez(OUT / "aux_scaler.npz", mean=aux_mu, std=aux_sd)
    aux = np.clip(np.nan_to_num((aux - aux_mu[None, :, None, None]) / aux_sd[None, :, None, None], nan=0.0), -10.0, 10.0).astype(np.float16)
    return s2, s1, aux, aux_mu, aux_sd


class TerrainAuxCNN(nn.Module):
    def __init__(self, in_ch=18, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.GELU(),
            nn.Conv2d(48, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 96, 3, padding=1, bias=False), nn.BatchNorm2d(96), nn.GELU(),
        )
        self.proj = nn.Sequential(nn.LayerNorm(96 * 3), nn.Dropout(0.25), nn.Linear(96 * 3, out_dim), nn.GELU())

    def forward(self, x):
        z = self.net(x)
        return self.proj(torch.cat([z[:, :, 10, 10], z[:, :, 8:13, 8:13].mean((2, 3)), z.mean((2, 3))], dim=1))


class TerraMindFusionHead(nn.Module):
    def __init__(self, encoder, aux_dim=128, n_classes=10):
        super().__init__()
        self.encoder = encoder
        self.registers = getattr(encoder, "num_register_tokens", 0) or 0
        self.aux_cnn = TerrainAuxCNN(18, aux_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(2304 + aux_dim),
            nn.Dropout(0.30),
            nn.Linear(2304 + aux_dim, 512),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(512, n_classes),
        )
        # 2x center-weighted pooling mask for 4x4=16 patch tokens (64/16=4)
        w4 = torch.ones(4, 4, dtype=torch.float32)
        w4[1:3, 1:3] = 2.0
        w4 = (w4 / w4.sum()).reshape(1, 16, 1)
        self.register_buffer("pool_w16", w4)
        self._checked_tokens = False

    def pool_tokens(self, z):
        if isinstance(z, (tuple, list)):
            z = z[-1]
        if z.ndim == 4:
            # Handle (B, C, H, W) feature map defensively
            if z.shape[2] == 4 and z.shape[3] == 4:
                return (z.flatten(2).transpose(1, 2) * self.pool_w16).sum(1)
            return z.mean((2, 3))
        if z.ndim == 3:
            z = z[:, self.registers:]
            if not self._checked_tokens:
                log("TM_TOKEN_SHAPE", tuple(z.shape), "registers=", self.registers)
                self._checked_tokens = True
            if z.shape[1] == 16:
                return (z.float() * self.pool_w16).sum(1)
            return z.float().mean(1)
        return z.float()

    def forward(self, s2, s1, aux):
        b = s2.shape[0]
        s2r = F.interpolate(s2.flatten(0, 1), size=(64, 64), mode="bilinear", align_corners=False)
        s1r = F.interpolate(s1.flatten(0, 1), size=(64, 64), mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.float16):
            z = self.encoder({"S2L2A": s2r, "S1GRD": s1r})
            v_tm = self.pool_tokens(z).reshape(b, 2304)
            v_aux = self.aux_cnn(aux)
            return self.head(torch.cat([v_tm, v_aux], dim=1))


def aug_tuple(s2, s1, aux, rng):
    k = int(rng.integers(4))
    if k:
        s2 = torch.rot90(s2, k, (3, 4))
        s1 = torch.rot90(s1, k, (3, 4))
        aux = torch.rot90(aux, k, (2, 3))
    if rng.random() < 0.5:
        s2 = s2.flip(4)
        s1 = s1.flip(4)
        aux = aux.flip(3)
    return s2, s1, aux


@torch.no_grad()
def predict_tta(model, s2_t, s1_t, aux_t, idx, device, tta=4, bs=96):
    model.eval()
    views = [(0, False)] if tta == 1 else [(k, False) for k in range(4)] if tta == 4 else [(k, f) for k in range(4) for f in (False, True)]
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


def main():
    assert torch.cuda.is_available()
    device = "cuda"
    log("GPU", torch.cuda.get_device_name(), "torch", torch.__version__, "terratorch", md.version("terratorch"))
    root = Path("/kaggle/input")
    data = load_v2_21x21(root, load_blind=True)
    save_roles(OUT, data)
    extra = load_v21_extra(root)
    tr, va, cal, te = data["tr"], data["va"], data["cal"], data["te"]
    y, bl = data["y"], data["blind"]
    bl_idx = np.arange(len(bl["y"]))

    s2_mu, s2_sd = get_tm_stats()
    s2_np, s1_np, aux_np, amu, asd = build_raw_inputs(data["X21"], extra["t6_s"], extra["re9_s"], extra["rad8_s"], s2_mu, s2_sd, tr_idx=tr)
    s2_b_np, s1_b_np, aux_b_np, _, _ = build_raw_inputs(bl["X21"], extra["t6_b"], extra["re9_b"], extra["rad8_b"], s2_mu, s2_sd, aux_mu=amu, aux_sd=asd)
    data["X21"] = None
    data["blind"]["X21"] = None
    extra.clear()

    s2_t = torch.from_numpy(s2_np)
    s1_t = torch.from_numpy(s1_np)
    aux_t = torch.from_numpy(aux_np)
    s2_b = torch.from_numpy(s2_b_np)
    s1_b = torch.from_numpy(s1_b_np)
    aux_b = torch.from_numpy(aux_b_np)
    log("TM_TENSORS_READY", tuple(s2_t.shape), tuple(s1_t.shape), tuple(aux_t.shape))

    def build_fresh_model():
        enc = BACKBONE_REGISTRY.build(
            "terramind_v1_base", pretrained=True,
            modalities=["S2L2A", "S1GRD"],
            bands={"S2L2A": S2_BAND_NAMES},
        )
        for p in enc.parameters():
            p.requires_grad_(False)
        for blk in enc.encoder[-2:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        if hasattr(enc, "encoder_norm"):
            for p in enc.encoder_norm.parameters():
                p.requires_grad_(True)
        return TerraMindFusionHead(enc, aux_dim=128, n_classes=10).to(device)

    # Fast pilot check on 128 training samples to verify grads & estimate epoch time
    m0 = build_fresh_model()
    trainable = [p for p in m0.parameters() if p.requires_grad]
    log("TM_TRAINABLE_PARAMS", sum(p.numel() for p in trainable))
    t_p = time.monotonic()
    opt0 = torch.optim.AdamW(trainable, lr=1e-4)
    for s in (0, 64):
        ix = tr[s:s + 64]
        opt0.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(
                m0(s2_t[ix].to(device).float(), s1_t[ix].to(device).float(), aux_t[ix].to(device).float()),
                torch.tensor(y[ix], device=device),
            )
        loss.backward()
        assert any(p.grad is not None for p in m0.encoder.encoder[-2].parameters()), "No grad in block -2!"
        assert any(p.grad is not None for p in m0.aux_cnn.parameters()), "No grad in aux_cnn!"
        opt0.step()
    est_ep = (time.monotonic() - t_p) * (len(tr) / 128.0)
    log(f"PILOT_PASS | 128-sample step={time.monotonic()-t_p:.2f}s | est_epoch_sec~{est_ep:.1f}s")
    del m0, opt0
    torch.cuda.empty_cache()

    # Keep safely inside Kaggle GPU wall-clock budget
    seeds = (42, 43) if est_ep < 170 else (42,)
    tta_eval = 4 if len(seeds) == 2 else 8
    max_epochs = 14 if est_ep < 150 else 11
    log(f"SCHEDULE seeds={seeds} max_epochs={max_epochs} tta={tta_eval}")

    Y = torch.from_numpy(y).to(device)
    cnts = np.bincount(y[tr], minlength=10).astype(np.float64)
    w = torch.tensor((cnts.mean() / cnts) ** 0.50, dtype=torch.float32, device=device)

    sum_va = torch.zeros((len(va), 10), dtype=torch.float32)
    sum_cal = torch.zeros((len(cal), 10), dtype=torch.float32)
    sum_te = torch.zeros((len(te), 10), dtype=torch.float32)
    sum_bl = torch.zeros((len(bl["y"]), 10), dtype=torch.float32)
    summary = {"split_fingerprint": data["fingerprint"], "est_epoch_sec": round(est_ep, 1), "seeds": {}}

    for seed in seeds:
        seed_all(seed)
        model = build_fresh_model()
        ft_params = list(model.encoder.encoder[-2:].parameters())
        if hasattr(model.encoder, "encoder_norm"):
            ft_params += list(model.encoder.encoder_norm.parameters())
        hd_params = list(model.aux_cnn.parameters()) + list(model.head.parameters())
        opt = torch.optim.AdamW([
            {"params": hd_params, "lr": 5e-4, "weight_decay": 0.03},
            {"params": ft_params, "lr": 1.5e-5, "weight_decay": 0.03},
        ])
        scaler = torch.amp.GradScaler("cuda")
        rng = np.random.default_rng(seed)
        ckpt = OUT / f"tm56_s{seed}.pt"
        best_f1, best_ep = -1.0, 0
        save_keys = {n for n, p in model.named_parameters() if p.requires_grad}
        for ep in range(1, max_epochs + 1):
            t0 = time.monotonic()
            mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, max_epochs)))
            opt.param_groups[0]["lr"] = 5e-4 * mult
            opt.param_groups[1]["lr"] = 1.5e-5 * mult

            model.train()
            perm = rng.permutation(tr)
            for s in range(0, len(perm), 64):
                ix = perm[s:s + 64]
                b2, b1, ba = aug_tuple(
                    s2_t[ix].to(device, dtype=torch.float32, non_blocking=True),
                    s1_t[ix].to(device, dtype=torch.float32, non_blocking=True),
                    aux_t[ix].to(device, dtype=torch.float32, non_blocking=True),
                    rng,
                )
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = F.cross_entropy(model(b2, b1, ba), Y[ix], weight=w, label_smoothing=0.02)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(hd_params + ft_params, 1.0)
                scaler.step(opt)
                scaler.update()

            zv = predict_tta(model, s2_t, s1_t, aux_t, va, device, tta=1, bs=96)
            f1v = float(f1_score(y[va], zv.argmax(1).numpy(), average="macro", zero_division=0))
            oav = float((zv.argmax(1).numpy() == y[va]).mean())
            if f1v > best_f1:
                best_f1, best_ep = f1v, ep
                torch.save({k: v.cpu() for k, v in model.state_dict().items() if k in save_keys or k.startswith(("aux_cnn", "head"))}, ckpt)
            log(f"tm56_s{seed} ep={ep:02d} f1={f1v:.4f} oa={oav:.4f} best={best_f1:.4f}@{best_ep} {time.monotonic()-t0:.1f}s")
            if ep - best_ep >= 5 and ep >= 8:
                log(f"EARLY_STOP tm56_s{seed} ep={ep} best_ep={best_ep}")
                break

        saved_sd = torch.load(ckpt, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(saved_sd, strict=False)
        log(f"RELOADED tm56_s{seed} saved_keys={len(saved_sd)} unexpected={unexpected}")
        zv = predict_tta(model, s2_t, s1_t, aux_t, va, device, tta=tta_eval, bs=96)
        rep = val_report_only(y[va], zv.softmax(1).numpy(), label=f"TM56_S{seed}_TTA{tta_eval}")
        summary["seeds"][str(seed)] = dict(best_ep=best_ep, val=rep)
        sum_va += zv
        sum_cal += predict_tta(model, s2_t, s1_t, aux_t, cal, device, tta=tta_eval, bs=96)
        sum_te += predict_tta(model, s2_t, s1_t, aux_t, te, device, tta=tta_eval, bs=96)
        sum_bl += predict_tta(model, s2_b, s1_b, aux_b, bl_idx, device, tta=tta_eval, bs=96)
        del model, opt, saved_sd
        torch.cuda.empty_cache()

    ns = float(len(seeds))
    zv_e, zc_e, zt_e, zb_e = sum_va / ns, sum_cal / ns, sum_te / ns, sum_bl / ns
    rep_ens = val_report_only(y[va], zv_e.softmax(1).numpy(), label=f"TERRAMIND56_ENS_{len(seeds)}S")
    save_split_npz(OUT, "terramind56_validation", data["ids"][va], y[va], data["xy"][va], data["blocks"][va], zv_e.numpy(), zv_e.softmax(1).numpy())
    save_split_npz(OUT, "terramind56_calibration", data["ids"][cal], y[cal], data["xy"][cal], data["blocks"][cal], zc_e.numpy(), zc_e.softmax(1).numpy())
    save_split_npz(OUT, "terramind56_test", data["ids"][te], y[te], data["xy"][te], data["blocks"][te], zt_e.numpy(), zt_e.softmax(1).numpy())
    save_split_npz(OUT, "terramind56_blind", bl["id"], bl["y"], bl["xy"], bl["block_id"], zb_e.numpy(), zb_e.softmax(1).numpy(),
                   extra=dict(conf=bl["conf"], weights=bl["weights"]))
    summary["ensemble_val"] = rep_ens
    (OUT / "val_summary.json").write_text(json.dumps(summary, indent=2))
    log("FINISHED b4_terramind56", round(rep_ens["macro_f1"], 4), round(rep_ens["accuracy"], 4))


if __name__ == "__main__":
    main()
