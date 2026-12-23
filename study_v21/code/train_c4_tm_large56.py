"""Job C4: Full-163-block TerraMind v1 Large (300M) 10-band S2 + 3-season S1 + 30-ch Aux CNN.

Upgrades vs c1-tm56-3s (terramind_v1_base, 82.77% OA / 80.72% F1):
  - 3x larger backbone: terramind_v1_large (fallback to terramind_v1_base only if unavailable)
  - Richer 30-ch aux_cnn: [terrain6, radar8, seasonal VH-VV(3), NDVI_amp(1), 9 deltas, 3 CIre]
  - Unfreezes last 2 ViT blocks + encoder_norm; bs=32 with grad_accum=2 (effective bs=64 for T4 VRAM)
  - EMA (decay=0.992), 14 epochs max (patience=5), TTAx8
  - 2 seeds (42, 43) on ALL 163 training blocks (wall-clock guard >110 min before seed 2)
STRICT ANTI-LEAKAGE: Logs ONLY validation metrics; exports tm_large56_* .npz silently.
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
from sklearn.metrics import f1_score
from terratorch.registry import BACKBONE_REGISTRY

from v21_common import compute_phys21_chunk, load_v2_21x21, log, save_roles, save_split_npz, seed_all, val_report_only
from v21_features56 import compute_re_idx12_chunk, compute_sar_idx3_chunk, load_v21_extra

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)

S2_BAND_NAMES = [
    "BLUE", "GREEN", "RED", "RED_EDGE_1", "RED_EDGE_2",
    "RED_EDGE_3", "NIR_BROAD", "NIR_NARROW", "SWIR_1", "SWIR_2",
]
S2_MEAN = [1503.317, 1718.197, 1853.910, 2199.100, 2779.975, 2987.011, 3083.234, 3132.220, 2424.884, 1857.648]
S2_STD = [2141.107, 2038.973, 2134.138, 2085.321, 1889.926, 1820.257, 1871.918, 1753.829, 1434.261, 1334.311]
S1_MEAN = [-12.599, -20.293]
S1_STD = [5.195, 5.890]
AUX_CH = 30  # terrain6(6) + radar8(8) + sar_idx3(3) + NDVI_amp(1) + deltas(9) + CIre3(3)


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
            si3 = compute_sar_idx3_chunk(rdb)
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
                tb, rdb, si3, xb[..., 32:33], p21[..., 0:9], ri12[..., 6:9],
            ], axis=-1).transpose(0, 3, 1, 2)

    if aux_mu is None:
        assert tr_idx is not None
        fit = np.where(np.isfinite(aux[tr_idx]), aux[tr_idx], np.nan)
        aux_mu = np.nanmean(fit, axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
        aux_sd = np.nanstd(fit, axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
        aux_sd = np.where(aux_sd < 1e-6, 1.0, aux_sd)
        np.savez(OUT / "tm_large_aux30_scaler.npz", mean=aux_mu, std=aux_sd)
    aux = np.clip(np.nan_to_num((aux - aux_mu[None, :, None, None]) / aux_sd[None, :, None, None], nan=0.0), -10.0, 10.0).astype(np.float16)
    return s2, s1, aux, aux_mu, aux_sd


class AuxCNN30(nn.Module):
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


class TerraMindLargeHead(nn.Module):
    def __init__(self, encoder, tm_dim, aux_dim=192, n_classes=10):
        super().__init__()
        self.encoder = encoder
        self.registers = getattr(encoder, "num_register_tokens", 0) or 0
        self.aux_cnn = AuxCNN30(AUX_CH, aux_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(tm_dim + aux_dim),
            nn.Dropout(0.30),
            nn.Linear(tm_dim + aux_dim, 512),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(512, n_classes),
        )
        w4 = torch.ones(4, 4, dtype=torch.float32)
        w4[1:3, 1:3] = 2.0
        self.register_buffer("pool_w16", (w4 / w4.sum()).reshape(1, 16, 1))
        self._logged = False

    def pool_tokens(self, z):
        if isinstance(z, (tuple, list)):
            z = z[-1]
        if z.ndim == 4:
            if z.shape[2] == 4 and z.shape[3] == 4:
                return (z.flatten(2).transpose(1, 2) * self.pool_w16).sum(1)
            return z.mean((2, 3))
        if z.ndim == 3:
            z = z[:, self.registers:]
            if not self._logged:
                log("TML_TOKEN_SHAPE", tuple(z.shape), "registers=", self.registers)
                self._logged = True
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
def predict_tta(model, s2_t, s1_t, aux_t, idx, device, tta=8, bs=48):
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


def main():
    t_start = time.monotonic()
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

    s2_np, s1_np, aux_np, amu, asd = build_inputs(data["X21"], extra["t6_s"], extra["re9_s"], extra["rad8_s"], tr_idx=tr)
    s2_b_np, s1_b_np, aux_b_np, _, _ = build_inputs(bl["X21"], extra["t6_b"], extra["re9_b"], extra["rad8_b"], aux_mu=amu, aux_sd=asd)
    data["X21"] = None
    data["blind"]["X21"] = None
    extra.clear()

    s2_t, s1_t, aux_t = torch.from_numpy(s2_np), torch.from_numpy(s1_np), torch.from_numpy(aux_np)
    s2_b, s1_b, aux_b = torch.from_numpy(s2_b_np), torch.from_numpy(s1_b_np), torch.from_numpy(aux_b_np)
    log("TML_TENSORS_READY", tuple(s2_t.shape), tuple(s1_t.shape), tuple(aux_t.shape))

    backbone_name = "terramind_v1_large"
    def build_model():
        nonlocal backbone_name
        enc = BACKBONE_REGISTRY.build(
            backbone_name, pretrained=True,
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
        enc = enc.to(device)
        # Dynamically probe flattened temporal token feature dim
        reg = getattr(enc, "num_register_tokens", 0) or 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            raw = enc({"S2L2A": torch.zeros(6, 10, 64, 64, device=device), "S1GRD": torch.zeros(6, 2, 64, 64, device=device)})
            if isinstance(raw, (tuple, list)):
                raw = raw[-1]
            if raw.ndim == 3:
                d_tok = raw.shape[-1]
            elif raw.ndim == 4:
                d_tok = raw.shape[1]
            else:
                d_tok = raw.shape[-1]
        tm_dim = int(3 * d_tok)
        log(f"BACKBONE={backbone_name} total_blocks={len(enc.encoder)} reg={reg} d_tok={d_tok} tm_dim={tm_dim}")
        return TerraMindLargeHead(enc, tm_dim=tm_dim, aux_dim=192, n_classes=10).to(device)

    Y = torch.from_numpy(y).to(device)
    cnts = np.bincount(y[tr], minlength=10).astype(np.float64)
    w = torch.tensor((cnts.mean() / cnts) ** 0.50, dtype=torch.float32, device=device)

    seeds = (42, 43)
    max_epochs = 14
    patience = 5
    bs = 32
    grad_accum = 2
    sum_va = torch.zeros((len(va), 10), dtype=torch.float32)
    sum_cal = torch.zeros((len(cal), 10), dtype=torch.float32)
    sum_te = torch.zeros((len(te), 10), dtype=torch.float32)
    sum_bl = torch.zeros((len(bl["y"]), 10), dtype=torch.float32)
    used_seeds = []
    summary = {"split_fingerprint": data["fingerprint"], "backbone": backbone_name, "aux_ch": AUX_CH, "ft_blocks": 2, "seeds": {}}

    for si, seed in enumerate(seeds):
        elapsed = time.monotonic() - t_start
        if si == 1 and elapsed > 6600.0:
            log(f"WALLCLOCK_GUARD skipping seed {seed} (elapsed={elapsed:.0f}s > 6600s)")
            break
        seed_all(seed)
        model = build_model()
        ft_params = list(model.encoder.encoder[-2:].parameters())
        if hasattr(model.encoder, "encoder_norm"):
            ft_params += list(model.encoder.encoder_norm.parameters())
        hd_params = list(model.aux_cnn.parameters()) + list(model.head.parameters())
        save_keys = {n for n, p in model.named_parameters() if p.requires_grad}
        log(f"=== TRAIN tm_large56_s{seed} | trainable={sum(p.numel() for p in ft_params + hd_params):,} | keys={len(save_keys)} ===")

        ema_params = {n: p.detach().clone() for n, p in model.named_parameters() if n in save_keys}
        opt = torch.optim.AdamW([
            {"params": hd_params, "lr": 5e-4, "weight_decay": 0.03},
            {"params": ft_params, "lr": 1.2e-5, "weight_decay": 0.03},
        ])
        scaler = torch.amp.GradScaler("cuda")
        rng = np.random.default_rng(seed)
        ckpt = OUT / f"tm_large56_s{seed}.pt"
        best_f1, best_ep, best_tag = -1.0, 0, "raw"

        for ep in range(1, max_epochs + 1):
            t0 = time.monotonic()
            mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, max_epochs)))
            opt.param_groups[0]["lr"] = 5e-4 * mult
            opt.param_groups[1]["lr"] = 1.2e-5 * mult

            model.train()
            perm = rng.permutation(tr)
            opt.zero_grad(set_to_none=True)
            step = 0
            for s in range(0, len(perm), bs):
                ix = perm[s:s + bs]
                b2, b1, ba = aug_tuple(
                    s2_t[ix].to(device, dtype=torch.float32, non_blocking=True),
                    s1_t[ix].to(device, dtype=torch.float32, non_blocking=True),
                    aux_t[ix].to(device, dtype=torch.float32, non_blocking=True),
                    rng,
                )
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = F.cross_entropy(model(b2, b1, ba), Y[ix], weight=w, label_smoothing=0.02) / grad_accum
                scaler.scale(loss).backward()
                step += 1
                if (step % grad_accum == 0) or (s + bs >= len(perm)):
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(hd_params + ft_params, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    update_trainable_ema(ema_params, model, save_keys, decay=0.992)

            zv_r = predict_tta(model, s2_t, s1_t, aux_t, va, device, tta=1, bs=48)
            f1r = float(f1_score(y[va], zv_r.argmax(1).numpy(), average="macro", zero_division=0))
            oar = float((zv_r.argmax(1).numpy() == y[va]).mean())

            raw_backup = {n: p.detach().clone() for n, p in model.named_parameters() if n in save_keys}
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in save_keys:
                        p.copy_(ema_params[n])
            zv_e = predict_tta(model, s2_t, s1_t, aux_t, va, device, tta=1, bs=48)
            f1e = float(f1_score(y[va], zv_e.argmax(1).numpy(), average="macro", zero_division=0))
            oae = float((zv_e.argmax(1).numpy() == y[va]).mean())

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

            log(f"tm_large56_s{seed} ep={ep:02d} raw={f1r:.4f}({oar:.4f}) ema={f1e:.4f}({oae:.4f}) best={best_f1:.4f}({best_tag}@{best_ep}) {time.monotonic()-t0:.1f}s")
            if ep - best_ep >= patience and ep >= 8:
                log(f"EARLY_STOP tm_large56_s{seed} ep={ep} best_ep={best_ep}")
                break

        saved_sd = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(saved_sd, strict=False)
        zv = predict_tta(model, s2_t, s1_t, aux_t, va, device, tta=8, bs=48)
        rep = val_report_only(y[va], zv.softmax(1).numpy(), label=f"TM_LARGE56_S{seed}_TTA8")
        save_split_npz(OUT, f"tm_large56_s{seed}_validation", data["ids"][va], y[va], data["xy"][va], data["blocks"][va], zv.numpy(), zv.softmax(1).numpy())
        summary["seeds"][str(seed)] = dict(best_ep=best_ep, best_tag=best_tag, val=rep)
        sum_va += zv
        sum_cal += predict_tta(model, s2_t, s1_t, aux_t, cal, device, tta=8, bs=48)
        sum_te += predict_tta(model, s2_t, s1_t, aux_t, te, device, tta=8, bs=48)
        sum_bl += predict_tta(model, s2_b, s1_b, aux_b, bl_idx, device, tta=8, bs=48)
        used_seeds.append(seed)
        del model, opt, ema_params, saved_sd
        torch.cuda.empty_cache()

    ns = float(len(used_seeds))
    zv_e, zc_e, zt_e, zb_e = sum_va / ns, sum_cal / ns, sum_te / ns, sum_bl / ns
    rep_ens = val_report_only(y[va], zv_e.softmax(1).numpy(), label=f"TM_LARGE56_ENS_{len(used_seeds)}S")
    save_split_npz(OUT, "tm_large56_validation", data["ids"][va], y[va], data["xy"][va], data["blocks"][va], zv_e.numpy(), zv_e.softmax(1).numpy())
    save_split_npz(OUT, "tm_large56_calibration", data["ids"][cal], y[cal], data["xy"][cal], data["blocks"][cal], zc_e.numpy(), zc_e.softmax(1).numpy())
    save_split_npz(OUT, "tm_large56_test", data["ids"][te], y[te], data["xy"][te], data["blocks"][te], zt_e.numpy(), zt_e.softmax(1).numpy())
    save_split_npz(OUT, "tm_large56_blind", bl["id"], bl["y"], bl["xy"], bl["block_id"], zb_e.numpy(), zb_e.softmax(1).numpy(),
                   extra=dict(conf=bl["conf"], weights=bl["weights"]))
    summary["used_seeds"] = used_seeds
    summary["ensemble_val"] = rep_ens
    (OUT / "val_summary.json").write_text(json.dumps(summary, indent=2))
    log("FINISHED c4_tm_large56", round(rep_ens["macro_f1"], 4), round(rep_ens["accuracy"], 4))


if __name__ == "__main__":
    main()
