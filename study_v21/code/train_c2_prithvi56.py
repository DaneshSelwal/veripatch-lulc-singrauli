"""Job C2: Full 6-band Prithvi-EO 2.0 300M (NASA/IBM 3D Spatio-Temporal ViT) + 30-ch Aux CNN.

Unlocked by Sentinel-2 Narrow NIR B8A from extra-stac v3!
  - Input: (B, 6, 3, 64, 64) [BLUE, GREEN, RED, NIR_NARROW(B8A), SWIR_1(B11), SWIR_2(B12)]
  - Late-fusion 30-ch aux_cnn: [terrain6, radar8, seasonal VH-VV(3), NDVI_amp(1), 9 deltas, 3 CIre]
  - Unfreezes last 2 transformer blocks + norm layer dynamically; EMA; live D4 aug; TTAx8
  - 2 seeds (42, 43) on ALL 163 training blocks (wall-clock guard >90 min before seed 2)
STRICT ANTI-LEAKAGE: Logs metrics ONLY on validation (27 blocks); exports all splits silently.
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

P_BANDS = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
P_MEAN = [1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0]
P_STD = [2248.0, 2179.0, 2178.0, 2167.0, 1242.0, 1049.0]
AUX_CH = 30  # terrain6(6) + radar8(8) + sar_idx3(3) + NDVI_amp(1) + deltas(9) + CIre3(3)


def build_inputs(x33, t6, re9, rad8, tr_idx=None, aux_mu=None, aux_sd=None):
    n = len(x33)
    opt = np.empty((n, 6, 3, 21, 21), dtype=np.float16)
    aux = np.empty((n, AUX_CH, 21, 21), dtype=np.float32)

    m = np.array(P_MEAN, np.float32)[None, :, None, None]
    sd = np.array(P_STD, np.float32)[None, :, None, None]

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
                # B2, B3, B4, B8A, B11, B12
                arr = np.stack([
                    xb[..., off + 0], xb[..., off + 1], xb[..., off + 2],
                    rb[..., si * 3 + 2],
                    xb[..., off + 5], xb[..., off + 6],
                ], axis=1) * 1e4
                arr = np.clip(np.nan_to_num((arr - m) / sd, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)
                opt[s:e, :, si] = arr.astype(np.float16)

            aux[s:e] = np.concatenate([
                tb, rdb, si3, xb[..., 32:33], p21[..., 0:9], ri12[..., 6:9],
            ], axis=-1).transpose(0, 3, 1, 2)

    if aux_mu is None:
        assert tr_idx is not None
        fit = np.where(np.isfinite(aux[tr_idx]), aux[tr_idx], np.nan)
        aux_mu = np.nanmean(fit, axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
        aux_sd = np.nanstd(fit, axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
        aux_sd = np.where(aux_sd < 1e-6, 1.0, aux_sd)
        np.savez(OUT / "prithvi_aux30_scaler.npz", mean=aux_mu, std=aux_sd)
    aux = np.clip(np.nan_to_num((aux - aux_mu[None, :, None, None]) / aux_sd[None, :, None, None], nan=0.0), -10.0, 10.0).astype(np.float16)
    return opt, aux, aux_mu, aux_sd


def unfreeze_last_blocks(enc, n_blocks=2):
    for p in enc.parameters():
        p.requires_grad_(False)
    blk_list, blk_path = None, None
    for attr in ("blocks", "encoder"):
        cand = getattr(enc, attr, None)
        if cand is not None and isinstance(cand, (nn.ModuleList, nn.Sequential)) and len(cand) >= n_blocks:
            blk_list, blk_path = cand, attr
            break
    if blk_list is None and hasattr(enc, "model") and hasattr(enc.model, "blocks"):
        blk_list, blk_path = enc.model.blocks, "model.blocks"
    assert blk_list is not None, f"Could not locate transformer blocks on {type(enc)}: {dir(enc)}"
    for blk in blk_list[-n_blocks:]:
        for p in blk.parameters():
            p.requires_grad_(True)
    for nattr in ("norm", "encoder_norm"):
        if hasattr(enc, nattr) and isinstance(getattr(enc, nattr), nn.Module):
            for p in getattr(enc, nattr).parameters():
                p.requires_grad_(True)
    if hasattr(enc, "model") and hasattr(enc.model, "norm") and isinstance(enc.model.norm, nn.Module):
        for p in enc.model.norm.parameters():
            p.requires_grad_(True)
    log(f"PRITHVI_UNFROZE last {n_blocks} blocks of {blk_path} (total={len(blk_list)})")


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


class PrithviFusionHead(nn.Module):
    def __init__(self, encoder, feat_dim, aux_dim=192, n_classes=10):
        super().__init__()
        self.encoder = encoder
        self.aux_cnn = AuxCNN30(AUX_CH, aux_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim + aux_dim),
            nn.Dropout(0.30),
            nn.Linear(feat_dim + aux_dim, 512),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(512, n_classes),
        )

    def forward(self, opt, aux):
        b, c, t, h, w = opt.shape
        x = F.interpolate(opt.reshape(b * c, t, h, w), size=(64, 64), mode="bilinear", align_corners=False).reshape(b, c, t, 64, 64)
        with torch.autocast("cuda", dtype=torch.float16):
            vp = pool_prithvi(self.encoder(x))
            va = self.aux_cnn(aux)
            return self.head(torch.cat([vp, va], dim=1))


def aug_pair(opt, aux, rng):
    k = int(rng.integers(4))
    if k:
        opt, aux = torch.rot90(opt, k, (3, 4)), torch.rot90(aux, k, (2, 3))
    if rng.random() < 0.5:
        opt, aux = opt.flip(4), aux.flip(3)
    return opt, aux


def update_trainable_ema(ema_state, model, keys, decay=0.992):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in keys:
                ema_state[name].mul_(decay).add_(p.detach(), alpha=1.0 - decay)


@torch.no_grad()
def predict_tta(model, opt_t, aux_t, idx, device, tta=8, bs=64):
    model.eval()
    views = [(0, False)] if tta == 1 else [(k, f) for k in range(4) for f in (False, True)]
    chunks = []
    for s in range(0, len(idx), bs):
        ix = idx[s:s + bs]
        bo = opt_t[ix].to(device, dtype=torch.float32, non_blocking=True)
        ba = aux_t[ix].to(device, dtype=torch.float32, non_blocking=True)
        lsum = None
        for k, fl in views:
            vo = torch.rot90(bo, k, (3, 4)) if k else bo
            va = torch.rot90(ba, k, (2, 3)) if k else ba
            if fl:
                vo, va = vo.flip(4), va.flip(3)
            with torch.autocast("cuda", dtype=torch.float16):
                z = model(vo, va).float()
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

    opt_np, aux_np, amu, asd = build_inputs(data["X21"], extra["t6_s"], extra["re9_s"], extra["rad8_s"], tr_idx=tr)
    opt_b_np, aux_b_np, _, _ = build_inputs(bl["X21"], extra["t6_b"], extra["re9_b"], extra["rad8_b"], aux_mu=amu, aux_sd=asd)
    data["X21"] = None
    data["blind"]["X21"] = None
    extra.clear()

    opt_t, aux_t = torch.from_numpy(opt_np), torch.from_numpy(aux_np)
    opt_b, aux_b = torch.from_numpy(opt_b_np), torch.from_numpy(aux_b_np)
    log("PRITHVI_TENSORS_READY", tuple(opt_t.shape), tuple(aux_t.shape))

    def build_model():
        enc = BACKBONE_REGISTRY.build(
            "prithvi_eo_v2_300", pretrained=True, num_frames=3, img_size=64, bands=P_BANDS,
        )
        unfreeze_last_blocks(enc, n_blocks=2)
        enc = enc.to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            raw_out = enc(torch.zeros(2, 6, 3, 64, 64, device=device))
            feat_dim = int(pool_prithvi(raw_out).shape[1])
        log("PRITHVI_FEAT_DIM", feat_dim, "raw_type=", type(raw_out).__name__)
        return PrithviFusionHead(enc, feat_dim=feat_dim, aux_dim=192, n_classes=10).to(device)

    Y = torch.from_numpy(y).to(device)
    cnts = np.bincount(y[tr], minlength=10).astype(np.float64)
    w = torch.tensor((cnts.mean() / cnts) ** 0.50, dtype=torch.float32, device=device)

    seeds = (42, 43)
    max_epochs = 14
    patience = 5
    sum_va = torch.zeros((len(va), 10), dtype=torch.float32)
    sum_cal = torch.zeros((len(cal), 10), dtype=torch.float32)
    sum_te = torch.zeros((len(te), 10), dtype=torch.float32)
    sum_bl = torch.zeros((len(bl["y"]), 10), dtype=torch.float32)
    used_seeds = []
    summary = {"split_fingerprint": data["fingerprint"], "aux_ch": AUX_CH, "bands": P_BANDS, "seeds": {}}

    for si, seed in enumerate(seeds):
        if si == 1 and (time.monotonic() - t_start) > 5400.0:
            log(f"WALLCLOCK_GUARD skipping seed {seed}")
            break
        seed_all(seed)
        model = build_model()
        save_keys = {n for n, p in model.named_parameters() if p.requires_grad}
        ft_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.")]
        hd_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
        log(f"=== TRAIN prithvi56_s{seed} | ft={sum(p.numel() for p in ft_params):,} | hd={sum(p.numel() for p in hd_params):,} ===")

        ema_params = {n: p.detach().clone() for n, p in model.named_parameters() if n in save_keys}
        opt = torch.optim.AdamW([
            {"params": hd_params, "lr": 5e-4, "weight_decay": 0.03},
            {"params": ft_params, "lr": 1.5e-5, "weight_decay": 0.03},
        ])
        scaler = torch.amp.GradScaler("cuda")
        rng = np.random.default_rng(seed)
        ckpt = OUT / f"prithvi56_s{seed}.pt"
        best_f1, best_ep, best_tag = -1.0, 0, "raw"

        for ep in range(1, max_epochs + 1):
            t0 = time.monotonic()
            mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, max_epochs)))
            opt.param_groups[0]["lr"] = 5e-4 * mult
            opt.param_groups[1]["lr"] = 1.5e-5 * mult

            model.train()
            perm = rng.permutation(tr)
            for s in range(0, len(perm), 64):
                ix = perm[s:s + 64]
                bo, ba = aug_pair(
                    opt_t[ix].to(device, dtype=torch.float32, non_blocking=True),
                    aux_t[ix].to(device, dtype=torch.float32, non_blocking=True),
                    rng,
                )
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = F.cross_entropy(model(bo, ba), Y[ix], weight=w, label_smoothing=0.02)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(hd_params + ft_params, 1.0)
                scaler.step(opt)
                scaler.update()
                update_trainable_ema(ema_params, model, save_keys, decay=0.992)

            zv_r = predict_tta(model, opt_t, aux_t, va, device, tta=1, bs=64)
            f1r = float(f1_score(y[va], zv_r.argmax(1).numpy(), average="macro", zero_division=0))
            oar = float((zv_r.argmax(1).numpy() == y[va]).mean())

            raw_backup = {n: p.detach().clone() for n, p in model.named_parameters() if n in save_keys}
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in save_keys:
                        p.copy_(ema_params[n])
            zv_e = predict_tta(model, opt_t, aux_t, va, device, tta=1, bs=64)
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

            log(f"prithvi56_s{seed} ep={ep:02d} raw={f1r:.4f}({oar:.4f}) ema={f1e:.4f}({oae:.4f}) best={best_f1:.4f}({best_tag}@{best_ep}) {time.monotonic()-t0:.1f}s")
            if ep - best_ep >= patience and ep >= 8:
                log(f"EARLY_STOP prithvi56_s{seed} ep={ep} best_ep={best_ep}")
                break

        saved_sd = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(saved_sd, strict=False)
        zv = predict_tta(model, opt_t, aux_t, va, device, tta=8, bs=64)
        rep = val_report_only(y[va], zv.softmax(1).numpy(), label=f"PRITHVI56_S{seed}_TTA8")
        summary["seeds"][str(seed)] = dict(best_ep=best_ep, best_tag=best_tag, val=rep)
        sum_va += zv
        sum_cal += predict_tta(model, opt_t, aux_t, cal, device, tta=8, bs=64)
        sum_te += predict_tta(model, opt_t, aux_t, te, device, tta=8, bs=64)
        sum_bl += predict_tta(model, opt_b, aux_b, bl_idx, device, tta=8, bs=64)
        used_seeds.append(seed)
        del model, opt, ema_params, saved_sd
        torch.cuda.empty_cache()

    ns = float(len(used_seeds))
    zv_e, zc_e, zt_e, zb_e = sum_va / ns, sum_cal / ns, sum_te / ns, sum_bl / ns
    rep_ens = val_report_only(y[va], zv_e.softmax(1).numpy(), label=f"PRITHVI56_ENS_{len(used_seeds)}S")
    save_split_npz(OUT, "prithvi56_validation", data["ids"][va], y[va], data["xy"][va], data["blocks"][va], zv_e.numpy(), zv_e.softmax(1).numpy())
    save_split_npz(OUT, "prithvi56_calibration", data["ids"][cal], y[cal], data["xy"][cal], data["blocks"][cal], zc_e.numpy(), zc_e.softmax(1).numpy())
    save_split_npz(OUT, "prithvi56_test", data["ids"][te], y[te], data["xy"][te], data["blocks"][te], zt_e.numpy(), zt_e.softmax(1).numpy())
    save_split_npz(OUT, "prithvi56_blind", bl["id"], bl["y"], bl["xy"], bl["block_id"], zb_e.numpy(), zb_e.softmax(1).numpy(),
                   extra=dict(conf=bl["conf"], weights=bl["weights"]))
    summary["used_seeds"] = used_seeds
    summary["ensemble_val"] = rep_ens
    (OUT / "val_summary.json").write_text(json.dumps(summary, indent=2))
    log("FINISHED c2_prithvi56", round(rep_ens["macro_f1"], 4), round(rep_ens["accuracy"], 4))


if __name__ == "__main__":
    main()
