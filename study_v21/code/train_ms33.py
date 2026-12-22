"""Job A3: Full-resolution 21x21 center-aware models on V2 33 bands + 21 physical indices (54 ch).

Trains two diverse architectures on Kaggle T4 GPU (seed 42 Wave A screen):
  1. CenterConvNeXtSE  — full-res 21x21 ConvNeXt + SE blocks, mixed 3x3/7x7 kernels, center-aligned head
  2. STFactorViT       — factorized seasonal CNN + cross-season Temporal Attention + 11x11 odd ViT + core skip

STRICT ANTI-LEAKAGE: Logs metrics ONLY on validation (27 blocks, 4,399 pts).
Exports validation/calibration/test/blind .npz (logits + probs) for later locked evaluation.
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
    NAMES,
    SEED,
    compute_phys21_chunk,
    fit_scaler_chunked,
    load_v2_21x21,
    log,
    save_roles,
    save_split_npz,
    seed_all,
    val_report_only,
)

OUT = Path('/kaggle/working')
OUT.mkdir(parents=True, exist_ok=True)


class SEBlock(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, c // r, 1),
            nn.GELU(),
            nn.Conv2d(c // r, c, 1),
            nn.Sigmoid(),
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
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep) / keep
        return x * mask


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
        z = self.dw(x)
        z = self.norm(z)
        z = self.pw2(F.gelu(self.pw1(z)))
        z = self.se(z)
        return x + self.dp(self.gamma * z)


def multiscale_center_pool(fmap):
    """Center-aligned multi-scale pooling on odd (B, C, 21, 21) feature map."""
    c_mid = fmap[:, :, 10, 10]
    core = fmap[:, :, 8:13, 8:13]  # exact 50 m x 50 m labelled region
    core_mean = core.mean((2, 3))
    core_max = core.amax((2, 3))
    mid_mean = fmap[:, :, 5:16, 5:16].mean((2, 3))
    full_mean = fmap.mean((2, 3))
    # Outer ring mean (everything outside central 5x5)
    ring_sum = fmap.sum((2, 3)) - core.sum((2, 3))
    ring_mean = ring_sum / float(21 * 21 - 25)
    contrast = core_mean - ring_mean
    return torch.cat([c_mid, core_mean, core_max, mid_mean, full_mean, contrast], dim=1)


class CenterConvNeXtSE(nn.Module):
    def __init__(self, in_ch=54, c=128, n_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.GELU(),
        )
        ks = [3, 7, 3, 7, 5, 7]
        dps = np.linspace(0.0, 0.12, len(ks)).tolist()
        self.blocks = nn.Sequential(*[ConvNeXtSEBlock(c, k=k, dp=dp) for k, dp in zip(ks, dps)])
        self.head = nn.Sequential(
            nn.LayerNorm(c * 6),
            nn.Dropout(0.30),
            nn.Linear(c * 6, 256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        z = self.blocks(self.stem(x))
        return self.head(multiscale_center_pool(z))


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


class STFactorViT(nn.Module):
    """Factorized 3-season Spectral-Temporal Attention + odd 11x11 ViT + full-res 21x21 core skip."""
    def __init__(self, n_classes=10):
        super().__init__()
        # Channel groups from 54-ch layout:
        #   pm: base 0..9 + NDRE1(42), NBR(45), BSI(48) = 13 ch
        #   rb: base 10..19 + NDRE1(43), NBR(46), BSI(49) = 13 ch
        #   sm: base 20..29 + NDRE1(44), NBR(47), BSI(50) = 13 ch
        #   static/delta: S1(30,31), NDVI_amp(32), deltas(33..41), sm_SWIR(51), SAR(52,53) = 15 ch
        self.register_buffer('pm_idx', torch.tensor(list(range(0, 10)) + [42, 45, 48]))
        self.register_buffer('rb_idx', torch.tensor(list(range(10, 20)) + [43, 46, 49]))
        self.register_buffer('sm_idx', torch.tensor(list(range(20, 30)) + [44, 47, 50]))
        self.register_buffer('st_idx', torch.tensor([30, 31, 32] + list(range(33, 42)) + [51, 52, 53]))

        self.s_stem = nn.Sequential(
            nn.Conv2d(13, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.t_pos = nn.Parameter(0.02 * torch.randn(1, 3, 64))
        self.t_attn = TxBlock(64, heads=4, mlp_r=2, dp=0.05)

        self.st_stem = nn.Sequential(
            nn.Conv2d(15, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            ConvNeXtSEBlock(64, k=5, dp=0.05),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(64 * 4, 128, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            ConvNeXtSEBlock(128, k=3, dp=0.05),
        )
        # Stride-2 with k=3, p=1 turns 21x21 -> exact ODD 11x11 (exact center at (5,5)!)
        self.down = nn.Sequential(
            nn.Conv2d(128, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.pos11 = nn.Parameter(0.02 * torch.randn(1, 121, 128))
        self.vit = nn.Sequential(*[TxBlock(128, heads=4, mlp_r=3, dp=float(d)) for d in np.linspace(0.02, 0.12, 4)])
        self.head = nn.Sequential(
            nn.LayerNorm(128 * 6),
            nn.Dropout(0.30),
            nn.Linear(128 * 6, 256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        b = x.shape[0]
        seasons = torch.stack([
            self.s_stem(x.index_select(1, self.pm_idx)),
            self.s_stem(x.index_select(1, self.rb_idx)),
            self.s_stem(x.index_select(1, self.sm_idx)),
        ], dim=1)  # (B, 3, 64, 21, 21)
        # Cross-season Temporal Self-Attention per pixel
        seq = seasons.permute(0, 3, 4, 1, 2).reshape(b * 441, 3, 64) + self.t_pos
        seq = self.t_attn(seq).reshape(b, 21, 21, 3, 64).permute(0, 3, 4, 1, 2)
        s_flat = seq.reshape(b, 192, 21, 21)
        st = self.st_stem(x.index_select(1, self.st_idx))
        fmap = self.fuse(torch.cat([s_flat, st], dim=1))  # (B, 128, 21, 21)

        # Full-res exact center + 5x5 core skip
        c_mid = fmap[:, :, 10, 10]
        core = fmap[:, :, 8:13, 8:13]
        core_mean = core.mean((2, 3))
        core_max = core.amax((2, 3))

        # 11x11 odd Transformer global reasoning
        tok = self.vit(self.down(fmap).flatten(2).transpose(1, 2) + self.pos11)  # (B, 121, 128)
        vit_center = tok[:, 60]  # (5, 5) in 11x11
        vit_mean = tok.mean(1)
        vit_diff = core_mean - vit_mean

        feat = torch.cat([c_mid, core_mean, core_max, vit_center, vit_mean, vit_diff], dim=1)
        return self.head(feat)


def build_fp16_tensor(X21, mu, sd, chunk=4096):
    """Build normalized (N, 54, 21, 21) float16 CPU array in chunks to keep RAM compact."""
    n = len(X21)
    out = np.empty((n, 54, 21, 21), dtype=np.float16)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        b33 = X21[s:e].astype(np.float32)
        p21 = compute_phys21_chunk(b33)
        full = np.concatenate([b33, p21], axis=-1)
        full -= mu
        full /= sd
        np.nan_to_num(full, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(full, -10.0, 10.0, out=full)
        out[s:e] = full.transpose(0, 3, 1, 2).astype(np.float16)
    return torch.from_numpy(out)


def augment_d4_and_shift(x, rng):
    """Random D4 dihedral + ±1 px shift keeping labelled 50 m core centred."""
    b = x.shape[0]
    k = int(rng.integers(4))
    if k:
        x = torch.rot90(x, k, (2, 3))
    if rng.random() < 0.5:
        x = x.flip(3)
    # Mild ±1 px spatial jitter with replicate borders (no edge wrap-around)
    if rng.random() < 0.5:
        sy, sx = int(rng.integers(-1, 2)), int(rng.integers(-1, 2))
        if sy or sx:
            xp = F.pad(x, (1, 1, 1, 1), mode='replicate')
            x = xp[:, :, 1 + sy:22 + sy, 1 + sx:22 + sx]
    # Tiny sensor noise
    if rng.random() < 0.5:
        x = x + 0.03 * torch.randn_like(x)
    return x


@torch.no_grad()
def predict_tta(model, A, idx, device, tta=8, batch_size=256):
    model.eval()
    chunks = []
    for s in range(0, len(idx), batch_size):
        xb = A[idx[s:s + batch_size]].to(device, dtype=torch.float32, non_blocking=True)
        logits_sum = None
        views = [(0, False)] if tta == 1 else [(k, f) for k in range(4) for f in (False, True)]
        for k, fl in views:
            xv = torch.rot90(xb, k, (2, 3)) if k else xb
            if fl:
                xv = xv.flip(3)
            with torch.autocast('cuda', dtype=torch.float16):
                z = model(xv).float()
            logits_sum = z if logits_sum is None else logits_sum + z
        chunks.append((logits_sum / len(views)).cpu())
    return torch.cat(chunks, dim=0)


def update_ema(ema, model, decay=0.995):
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm, alpha=1.0 - decay)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)


def train_one(name, model_fn, A, B_blind, data, device, epochs=45, bs=128):
    seed_all(SEED)
    tr, va, cal, te = data['tr'], data['va'], data['cal'], data['te']
    y = data['y']
    Y = torch.from_numpy(y).to(device)
    # Inverse sqrt class weights (same proven V2 baseline weighting)
    weight = torch.tensor(1.0 / np.sqrt(np.bincount(y[tr], minlength=10)), dtype=torch.float32, device=device)

    model = model_fn().to(device)
    ema = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    log(f'=== TRAIN {name} | params={n_params:,} | epochs={epochs} ===')

    opt = torch.optim.AdamW(model.parameters(), lr=9e-4, weight_decay=0.04)
    scaler = torch.amp.GradScaler('cuda')
    warmup = 3

    best_f1 = -1.0
    best_ep = 0
    best_tag = 'raw'
    history = []
    ckpt = OUT / f'{name}.pt'
    rng = np.random.default_rng(SEED)

    for ep in range(1, epochs + 1):
        t0 = time.monotonic()
        if ep <= warmup:
            lr = 9e-4 * (ep / warmup)
        else:
            prog = (ep - warmup) / max(1, epochs - warmup)
            lr = 9e-4 * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g['lr'] = lr

        model.train()
        perm = rng.permutation(tr)
        loss_sum, steps = 0.0, 0
        for s in range(0, len(perm), bs):
            ix = perm[s:s + bs]
            xb = augment_d4_and_shift(A[ix].to(device, dtype=torch.float32, non_blocking=True), rng)
            yb = Y[ix]
            opt.zero_grad(set_to_none=True)
            # Mild MixUp on 35% of batches (off during final 6 epochs for sharp calibration)
            use_mix = (ep <= epochs - 6) and (rng.random() < 0.35)
            with torch.autocast('cuda', dtype=torch.float16):
                if use_mix:
                    lam = float(rng.beta(0.2, 0.2))
                    p2 = torch.randperm(len(xb), device=device)
                    xm = lam * xb + (1.0 - lam) * xb[p2]
                    z = model(xm)
                    loss = lam * F.cross_entropy(z, yb, weight=weight, label_smoothing=0.02) + \
                           (1.0 - lam) * F.cross_entropy(z, yb[p2], weight=weight, label_smoothing=0.02)
                else:
                    z = model(xb)
                    loss = F.cross_entropy(z, yb, weight=weight, label_smoothing=0.02)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            update_ema(ema, model, decay=0.992 if ep <= 5 else 0.995)
            loss_sum += float(loss.item())
            steps += 1

        # Evaluate both raw and EMA on validation (fast 1-view every epoch, TTA at end)
        z_raw = predict_tta(model, A, va, device, tta=1)
        f1_raw = float(f1_score(y[va], z_raw.argmax(1).numpy(), average='macro', zero_division=0))
        oa_raw = float((z_raw.argmax(1).numpy() == y[va]).mean())
        z_ema = predict_tta(ema, A, va, device, tta=1)
        f1_ema = float(f1_score(y[va], z_ema.argmax(1).numpy(), average='macro', zero_division=0))
        oa_ema = float((z_ema.argmax(1).numpy() == y[va]).mean())

        cand_f1, cand_state, cand_tag = (f1_ema, ema, 'ema') if f1_ema >= f1_raw else (f1_raw, model, 'raw')
        improved = cand_f1 > best_f1
        if improved:
            best_f1, best_ep, best_tag = cand_f1, ep, cand_tag
            torch.save(cand_state.state_dict(), ckpt)
        row = dict(
            epoch=ep, lr=round(lr, 6), train_loss=round(loss_sum / max(steps, 1), 4),
            val_f1_raw=round(f1_raw, 4), val_oa_raw=round(oa_raw, 4),
            val_f1_ema=round(f1_ema, 4), val_oa_ema=round(oa_ema, 4),
            best_f1=round(best_f1, 4), best_tag=best_tag, sec=round(time.monotonic() - t0, 1),
        )
        history.append(row)
        log(name, row)
        if ep - best_ep >= 12 and ep >= 20:
            log(f'EARLY_STOP {name} at ep={ep} (best_ep={best_ep})')
            break

    # Reload best checkpoint and run 8x D4 TTA (strictly logging VALIDATION only!)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    z_va = predict_tta(model, A, va, device, tta=8)
    p_va = z_va.softmax(1).numpy()
    val_rep = val_report_only(y[va], p_va, label=f'{name}_TTA8')

    save_split_npz(OUT, f'{name}_validation', data['ids'][va], y[va], data['xy'][va], data['blocks'][va], z_va.numpy(), p_va)
    for rname, idx in (('calibration', cal), ('test', te)):
        zr = predict_tta(model, A, idx, device, tta=8)
        pr = zr.softmax(1).numpy()
        save_split_npz(OUT, f'{name}_{rname}', data['ids'][idx], y[idx], data['xy'][idx], data['blocks'][idx], zr.numpy(), pr)

    bl = data['blind']
    zb = predict_tta(model, B_blind, np.arange(len(bl['y'])), device, tta=8)
    pb = zb.softmax(1).numpy()
    save_split_npz(
        OUT, f'{name}_blind', bl['id'], bl['y'], bl['xy'], bl['block_id'], zb.numpy(), pb,
        extra=dict(conf=bl['conf'], weights=bl['weights']),
    )
    (OUT / f'{name}_history.json').write_text(json.dumps(history, indent=2))
    return dict(params=n_params, best_epoch=best_ep, best_tag=best_tag, best_val_f1_1view=best_f1, val_tta8=val_rep), p_va


def main():
    assert torch.cuda.is_available(), 'GPU required for ms33'
    device = 'cuda'
    log('GPU', torch.cuda.get_device_name(), 'torch', torch.__version__)
    data = load_v2_21x21(Path('/kaggle/input'), load_blind=True)
    save_roles(OUT, data)

    log('Fitting scaler strictly on train (163 blocks)...')
    mu, sd = fit_scaler_chunked(data['X21'], data['tr'], out_dir=OUT, extra_fn=compute_phys21_chunk)
    log('Expanding 33 -> 54 ch float16 CPU tensors...')
    A = build_fp16_tensor(data['X21'], mu, sd)
    B_blind = build_fp16_tensor(data['blind']['X21'], mu, sd)
    # Free raw float32 X21 to give ample RAM headroom
    data['X21'] = None
    data['blind']['X21'] = None
    log('TENSORS_READY', tuple(A.shape), tuple(B_blind.shape), f'{A.nbytes / 1e9:.2f} GB')

    summary = {}
    s1, p_va_conv = train_one('centerconv', lambda: CenterConvNeXtSE(54, 128, 10), A, B_blind, data, device, epochs=45, bs=128)
    summary['centerconv'] = s1
    s2, p_va_vit = train_one('stvit', lambda: STFactorViT(10), A, B_blind, data, device, epochs=45, bs=128)
    summary['stvit'] = s2

    # Validation-only 50/50 probability blend check
    p_blend = 0.5 * (p_va_conv + p_va_vit)
    summary['blend_50_50_val'] = val_report_only(data['y'][data['va']], p_blend, label='MS33_BLEND_50_50')
    summary['split_fingerprint'] = data['fingerprint']
    (OUT / 'val_summary.json').write_text(json.dumps(summary, indent=2))
    log('FINISHED ms33', summary['centerconv']['val_tta8']['macro_f1'], summary['stvit']['val_tta8']['macro_f1'], summary['blend_50_50_val']['macro_f1'])


if __name__ == '__main__':
    main()
