#!/usr/bin/env python
"""v6 Route A Core Modules: LeJEPA SIGReg + ONNX-Native Masked Patch-JEPA Predictor.

100% offline, zero external dependencies beyond PyTorch + transformers.
All inference ops inside PatchJEPAPredictor / compute_surprise_stats_onnx / TrueMaskDinoJEPA
avoid torch.quantile and F.scaled_dot_product_attention so export to ONNX opset 17 is clean.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Dinov2Model

DINO_DIR = Path(r"D:\aigi\jepa_cache\dinov2_small")
V5_SOUP_CKPT = Path(__file__).resolve().parent.parent / "v5_lora" / "best_jepa_v5_soup.pt"
N_LAYERS = 8
EXTRACT_LAYERS = (4, 8)
GRID = 16
N_PATCHES = GRID * GRID  # 256
ENC_DIM = 384
SURP_DIM = 14
QUANTILE_IDX_256 = (26, 64, 128, 191, 229)  # p10, p25, p50, p75, p90 for 256 sorted values

SURPRISE_NAMES = [
    "cos_mean", "cos_std", "cos_p10", "cos_p50", "cos_p90", "cos_max", "cos_spatial_grad",
    "l2_mean", "l2_std", "l2_p10", "l2_p50", "l2_p90", "l2_max", "l2_iqr",
]


def sigreg_epps_pulley(
    z: torch.Tensor,
    n_slices: int = 256,
    n_knots: int = 17,
    t_max: float = 3.0,
) -> torch.Tensor:
    """Balestriero & LeCun LeJEPA SIGReg: Sketched Isotropic Gaussian Regularization.

    Projects embeddings onto `n_slices` random unit directions (Cramer-Wold theorem) and
    evaluates the weighted Epps-Pulley characteristic-function distance to N(0, 1).
    Complexity: O(B * D * n_slices).
    """
    zf = z.float()
    B = zf.shape[0]
    if B < 8:
        return zf.new_tensor(0.0)
    D = zf.shape[1]
    dev = zf.device

    # Random unit-norm projection directions (D, M)
    A = torch.randn((D, n_slices), device=dev, dtype=torch.float32)
    A = F.normalize(A, p=2, dim=0, eps=1e-6)
    u = zf @ A  # (B, M)

    # Symmetric quadrature grid on [0, t_max]; double weight on t > 0 by even symmetry
    t = torch.linspace(0.0, t_max, n_knots, device=dev, dtype=torch.float32)
    dt = t_max / float(max(1, n_knots - 1))
    w = torch.full((n_knots,), 2.0 * dt, device=dev, dtype=torch.float32)
    w[0] = dt  # t=0 counted once (trapezoidal half-endpoint * 2 = dt)
    w[-1] = dt  # t=t_max endpoint trapezoidal weight

    phi = torch.exp(-0.5 * t * t)  # target N(0, 1) characteristic function
    angles = u.unsqueeze(-1) * t.view(1, 1, -1)  # (B, M, K)
    cos_m = torch.cos(angles).mean(dim=0)  # (M, K)
    sin_m = torch.sin(angles).mean(dim=0)  # (M, K)

    err = ((cos_m - phi.view(1, -1)) ** 2 + sin_m ** 2) * phi.view(1, -1)
    stat = (err * w.view(1, -1)).sum(dim=-1) * float(B)  # (M,)
    return stat.mean()


def sigreg_loss_mode(
    z: torch.Tensor,
    y: Optional[torch.Tensor],
    mode: str,
    n_slices: int = 256,
) -> torch.Tensor:
    if mode == "sigreg_all":
        return sigreg_epps_pulley(z, n_slices=n_slices)
    if mode == "sigreg_real":
        if y is None:
            return sigreg_epps_pulley(z, n_slices=n_slices)
        z_real = z[y < 0.5]
        if z_real.shape[0] < 16:
            return sigreg_epps_pulley(z, n_slices=n_slices)
        return sigreg_epps_pulley(z_real, n_slices=n_slices)
    raise ValueError(f"Unknown sigreg mode: {mode}")


def build_checkerboard_16x16(
    grid: int = GRID,
    block: int = 4,
    dr: int = 0,
    dc: int = 0,
    device: Optional[torch.device | str] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 2 complementary spatial block masks covering all grid*grid tokens.

    Returns (ctx_a, tgt_a, ctx_b, tgt_b, inv_perm) where:
      - ctx_a == tgt_b (128), tgt_a == ctx_b (128)
      - cat([vals_a, vals_b], dim=1).index_select(1, inv_perm) restores raster order [0..255].
    """
    idx_a, idx_b = [], []
    for r in range(grid):
        for c in range(grid):
            tid = r * grid + c
            if (((r + dr) // block) + ((c + dc) // block)) % 2 == 0:
                idx_a.append(tid)
            else:
                idx_b.append(tid)
    # In mask A: context = idx_b, target = idx_a
    # In mask B: context = idx_a, target = idx_b
    cat_tgt = idx_a + idx_b  # length 256
    inv = [0] * (grid * grid)
    for pos, tid in enumerate(cat_tgt):
        inv[tid] = pos

    ta = torch.tensor(idx_a, dtype=torch.long, device=device)
    tb = torch.tensor(idx_b, dtype=torch.long, device=device)
    inv_perm = torch.tensor(inv, dtype=torch.long, device=device)
    return tb, ta, ta, tb, inv_perm


class PredBlock(nn.Module):
    """Explicit Pre-LN Transformer block (no SDPA) for clean ONNX opset 17 export."""

    def __init__(self, dim: int = 192, num_heads: int = 4, mlp_dim: int = 384):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = int(num_heads)
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.fc1 = nn.Linear(dim, mlp_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(mlp_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # (B, H, N, Dh)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(B, N, C)
        x = x + self.proj(out)
        x = x + self.fc2(self.act(self.fc1(self.norm2(x))))
        return x


class PatchJEPAPredictor(nn.Module):
    """Lightweight (~790K params) masked latent predictor over 16x16 DINOv2-Small L8 patches."""

    def __init__(
        self,
        enc_dim: int = ENC_DIM,
        pred_dim: int = 192,
        depth: int = 2,
        num_heads: int = 4,
        n_patches: int = N_PATCHES,
    ):
        super().__init__()
        self.enc_dim = int(enc_dim)
        self.pred_dim = int(pred_dim)
        self.n_patches = int(n_patches)

        self.proj_in = nn.Linear(enc_dim, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, pred_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList([
            PredBlock(dim=pred_dim, num_heads=num_heads, mlp_dim=pred_dim * 2)
            for _ in range(depth)
        ])
        self.norm_out = nn.LayerNorm(pred_dim, eps=1e-6)
        self.proj_out = nn.Linear(pred_dim, enc_dim)

    def forward(
        self,
        ctx_tokens: torch.Tensor,
        ctx_idx: torch.Tensor,
        tgt_idx: torch.Tensor,
        return_latent: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        B = ctx_tokens.shape[0]
        n_ctx = ctx_tokens.shape[1]
        n_tgt = tgt_idx.shape[0]

        c = self.proj_in(ctx_tokens) + self.pos_embed.index_select(1, ctx_idx)
        m = self.mask_token.expand(B, n_tgt, -1) + self.pos_embed.index_select(1, tgt_idx)
        x = torch.cat([c, m], dim=1)
        for blk in self.blocks:
            x = blk(x)
        h_tgt = self.norm_out(x[:, n_ctx:, :])
        out = self.proj_out(h_tgt)
        if return_latent:
            return out, h_tgt
        return out


def compute_surprise_stats_onnx(cos_map: torch.Tensor, l2_map: torch.Tensor) -> torch.Tensor:
    """Pure ONNX opset-17 summary of (B, 16, 16) cosine & L2 surprise maps -> (B, 14) float32.

    Uses torch.sort + fixed indices (26, 64, 128, 191, 229) instead of torch.quantile.
    """
    B = cos_map.shape[0]
    cf = cos_map.reshape(B, -1)
    lf = l2_map.reshape(B, -1)

    c_mean = cf.mean(dim=1)
    c_var = ((cf - c_mean.unsqueeze(1)) ** 2).mean(dim=1)
    c_std = torch.sqrt(c_var + 1e-12)
    c_sorted = torch.sort(cf, dim=1).values
    c_p10 = c_sorted[:, QUANTILE_IDX_256[0]]
    c_p50 = c_sorted[:, QUANTILE_IDX_256[2]]
    c_p90 = c_sorted[:, QUANTILE_IDX_256[4]]
    c_max = c_sorted[:, -1]

    dx = (cos_map[:, :, 1:] - cos_map[:, :, :-1]).abs().mean(dim=(1, 2))
    dy = (cos_map[:, 1:, :] - cos_map[:, :-1, :]).abs().mean(dim=(1, 2))
    c_grad = 0.5 * (dx + dy)

    l_mean = lf.mean(dim=1)
    l_var = ((lf - l_mean.unsqueeze(1)) ** 2).mean(dim=1)
    l_std = torch.sqrt(l_var + 1e-12)
    l_sorted = torch.sort(lf, dim=1).values
    l_p10 = l_sorted[:, QUANTILE_IDX_256[0]]
    l_p25 = l_sorted[:, QUANTILE_IDX_256[1]]
    l_p50 = l_sorted[:, QUANTILE_IDX_256[2]]
    l_p75 = l_sorted[:, QUANTILE_IDX_256[3]]
    l_p90 = l_sorted[:, QUANTILE_IDX_256[4]]
    l_max = l_sorted[:, -1]
    l_iqr = l_p75 - l_p25

    return torch.stack([
        c_mean, c_std, c_p10, c_p50, c_p90, c_max, c_grad,
        l_mean, l_std, l_p10, l_p50, l_p90, l_max, l_iqr,
    ], dim=1).float()


def load_merged_dino8(
    dino_dir: Path = DINO_DIR,
    soup_ckpt_path: Optional[Path] = V5_SOUP_CKPT,
) -> Tuple[nn.Module, nn.ModuleList]:
    """Load 8-layer DINOv2-Small with v5 Model Soup LoRA deltas permanently merged."""
    full = Dinov2Model.from_pretrained(str(dino_dir), dtype=torch.float32, local_files_only=True)
    embeddings = full.embeddings
    layers = nn.ModuleList(list(full.encoder.layer[:N_LAYERS]))
    if soup_ckpt_path is not None and Path(soup_ckpt_path).exists():
        ck = torch.load(soup_ckpt_path, map_location="cpu", weights_only=False)
        deltas: Dict[str, torch.Tensor] = ck["soup_deltas"]
        with torch.no_grad():
            for key, d in deltas.items():
                parts = key.split(".")
                li = int(parts[1])
                pname = parts[3]
                lin = getattr(layers[li].attention, pname)
                lin.weight.add_(d.to(device=lin.weight.device, dtype=lin.weight.dtype))
    return embeddings, layers


class TrueMaskDinoJEPA(nn.Module):
    """Frozen 8-layer W_soup DINOv2-Small + true zero-leakage masked PatchJEPAPredictor."""

    def __init__(
        self,
        predictor: Optional[PatchJEPAPredictor] = None,
        dino_dir: Path = DINO_DIR,
        soup_ckpt_path: Optional[Path] = V5_SOUP_CKPT,
    ):
        super().__init__()
        self.embeddings, self.layers = load_merged_dino8(dino_dir, soup_ckpt_path)
        for p in self.embeddings.parameters():
            p.requires_grad = False
        for p in self.layers.parameters():
            p.requires_grad = False
        self.predictor = predictor if predictor is not None else PatchJEPAPredictor()

        ctx_a, tgt_a, ctx_b, tgt_b, inv_perm = build_checkerboard_16x16()
        self.register_buffer("ctx_a", ctx_a)
        self.register_buffer("tgt_a", tgt_a)
        self.register_buffer("ctx_b", ctx_b)
        self.register_buffer("tgt_b", tgt_b)
        self.register_buffer("inv_perm", inv_perm)

        # Precompute token selection indices including CLS token at index 0
        zero = torch.zeros(1, dtype=torch.long)
        self.register_buffer("keep_a", torch.cat([zero, ctx_a + 1], dim=0))
        self.register_buffer("keep_b", torch.cat([zero, ctx_b + 1], dim=0))

    def _run_layers(self, h: torch.Tensor, capture_l4_l8: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        parts: List[torch.Tensor] = []
        for idx, layer in enumerate(self.layers, start=1):
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
            if capture_l4_l8 and idx in EXTRACT_LAYERS:
                hf = h.float()
                cls = hf[:, 0, :]
                patch = hf[:, 1:, :]
                mean = patch.mean(dim=1)
                var = ((patch - mean.unsqueeze(1)) ** 2).mean(dim=1)
                std = torch.sqrt(var + 1e-12)
                parts.extend([mean, std, cls])
        feats = torch.cat(parts, dim=1) if capture_l4_l8 else None
        return h, feats

    def forward_feats_and_surprise(
        self, pixel_values: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Accepts ImageNet-normalized (B, 3, 224, 224).

        Returns:
          feats_2304: (B, 2304) float32
          surp_14:    (B, 14)   float32
          cos_map:    (B, 16, 16) float32
        """
        B = pixel_values.shape[0]
        h0 = self.embeddings(pixel_values)  # (B, 257, 384)

        # Pass 1: full unmasked encoder
        h_full, feats_2304 = self._run_layers(h0, capture_l4_l8=True)
        assert feats_2304 is not None
        z_tgt = F.layer_norm(h_full[:, 1:, :].float(), (ENC_DIM,), eps=1e-6)
        z_tgt_n = F.normalize(z_tgt, p=2, dim=-1, eps=1e-6)

        # Pass 2: batched complementary 4x4 checkerboard masked context (ZERO attention leakage)
        h0_a = h0.index_select(1, self.keep_a)  # (B, 129, 384)
        h0_b = h0.index_select(1, self.keep_b)  # (B, 129, 384)
        h_ctx_cat = torch.cat([h0_a, h0_b], dim=0)  # (2B, 129, 384)
        h_ctx_out, _ = self._run_layers(h_ctx_cat, capture_l4_l8=False)
        ctx_a_out = h_ctx_out[:B, 1:, :].float()  # (B, 128, 384)
        ctx_b_out = h_ctx_out[B:, 1:, :].float()  # (B, 128, 384)

        # Predict masked target tokens
        pred_a = self.predictor(ctx_a_out, self.ctx_a, self.tgt_a)  # (B, 128, 384)
        pred_b = self.predictor(ctx_b_out, self.ctx_b, self.tgt_b)  # (B, 128, 384)

        pred_a_ln = F.layer_norm(pred_a.float(), (ENC_DIM,), eps=1e-6)
        pred_b_ln = F.layer_norm(pred_b.float(), (ENC_DIM,), eps=1e-6)
        pred_a_n = F.normalize(pred_a_ln, p=2, dim=-1, eps=1e-6)
        pred_b_n = F.normalize(pred_b_ln, p=2, dim=-1, eps=1e-6)

        tgt_a_ln = z_tgt.index_select(1, self.tgt_a)
        tgt_b_ln = z_tgt.index_select(1, self.tgt_b)
        tgt_a_n = z_tgt_n.index_select(1, self.tgt_a)
        tgt_b_n = z_tgt_n.index_select(1, self.tgt_b)

        cos_a = (1.0 - (pred_a_n * tgt_a_n).sum(dim=-1)).clamp(0.0, 2.0)
        cos_b = (1.0 - (pred_b_n * tgt_b_n).sum(dim=-1)).clamp(0.0, 2.0)
        l2_a = torch.sqrt(((pred_a_ln - tgt_a_ln) ** 2).sum(dim=-1) + 1e-12)
        l2_b = torch.sqrt(((pred_b_ln - tgt_b_ln) ** 2).sum(dim=-1) + 1e-12)

        # Reassemble raster order via static inv_perm Gather (no ScatterND!)
        cos_flat = torch.cat([cos_a, cos_b], dim=1).index_select(1, self.inv_perm)
        l2_flat = torch.cat([l2_a, l2_b], dim=1).index_select(1, self.inv_perm)
        cos_map = cos_flat.reshape(B, GRID, GRID)
        l2_map = l2_flat.reshape(B, GRID, GRID)
        surp_14 = compute_surprise_stats_onnx(cos_map, l2_map)
        return feats_2304, surp_14, cos_map


def dino_surp_block_l2(x: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    """Unit-sphere block L2 norm supporting 2304-d (6x384) or 2318-d (6x384 + 14 surprise)."""
    z = (x - mu) / sd
    D = z.shape[1]
    if D == 2304:
        zb = z.view(z.shape[0], 6, 384)
        zn = zb / torch.sqrt((zb * zb).sum(dim=2, keepdim=True) + 1e-12)
        return zn.view(z.shape[0], 2304)
    if D == 2318:
        zb = z[:, :2304].view(z.shape[0], 6, 384)
        zn = zb / torch.sqrt((zb * zb).sum(dim=2, keepdim=True) + 1e-12)
        zs = z[:, 2304:]
        zsn = zs / torch.sqrt((zs * zs).sum(dim=1, keepdim=True) + 1e-12)
        return torch.cat([zn.view(z.shape[0], 2304), zsn], dim=1)
    raise ValueError(f"Unsupported feature dim for dino_surp_block_l2: {D}")


def _run_self_test() -> int:
    torch.manual_seed(42)
    print("=== v6 lejepa_modules self-test ===")

    # 1. SIGReg sanity test
    z_gauss = torch.randn(256, 192)
    z_shift = torch.randn(256, 192) + 2.0
    z_col = torch.randn(256, 1).expand(256, 192)
    z_const = torch.ones(256, 192)
    s_g = float(sigreg_epps_pulley(z_gauss).item())
    s_sh = float(sigreg_epps_pulley(z_shift).item())
    s_co = float(sigreg_epps_pulley(z_col).item())
    s_ct = float(sigreg_epps_pulley(z_const).item())
    print(f"SIGReg: N(0,I)={s_g:.3f} | shifted(+2)={s_sh:.3f} | rank-1={s_co:.3f} | const={s_ct:.3f}")
    assert s_g < 1.5, f"Expected Gaussian SIGReg < 1.5, got {s_g}"
    assert s_sh > 10.0 * s_g and s_co > 10.0 * s_g and s_ct > 10.0 * s_g, "SIGReg failed separation check!"

    # 2. Predictor parameter count
    pred = PatchJEPAPredictor()
    n_params = sum(p.numel() for p in pred.parameters())
    print(f"PatchJEPAPredictor params: {n_params:,}")
    assert n_params < 900_000, f"Predictor too large: {n_params}"

    # 3. TrueMaskDinoJEPA forward + ZERO attention leakage check
    model = TrueMaskDinoJEPA(predictor=pred).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        f, s, cm = model.forward_feats_and_surprise(x)
    print(f"Outputs: feats={tuple(f.shape)}, surp={tuple(s.shape)}, cos_map={tuple(cm.shape)}")
    assert f.shape == (2, 2304) and s.shape == (2, 14) and cm.shape == (2, 16, 16)
    assert torch.isfinite(f).all() and torch.isfinite(s).all() and torch.isfinite(cm).all()

    # Exact zero attention leakage test: perturb masked patch tokens at tgt_a by +100.0
    with torch.no_grad():
        h0 = model.embeddings(x[:1])
        h0_pert = h0.clone()
        h0_pert[:, model.tgt_a + 1, :] += 100.0
        ha_clean = h0.index_select(1, model.keep_a)
        ha_pert = h0_pert.index_select(1, model.keep_a)
        out_c, _ = model._run_layers(ha_clean, capture_l4_l8=False)
        out_p, _ = model._run_layers(ha_pert, capture_l4_l8=False)
        pa = model.predictor(out_c[:, 1:, :].float(), model.ctx_a, model.tgt_a)
        pp = model.predictor(out_p[:, 1:, :].float(), model.ctx_a, model.tgt_a)
        leak = float((pa - pp).abs().max().item())
    print(f"Zero attention leakage check (masked +100.0): max_abs_diff={leak:.2e}")
    assert leak == 0.0, f"Attention leakage detected: {leak}"

    # 4. Block L2 check
    dummy_2318 = torch.randn(4, 2318)
    mu = torch.zeros(2318)
    sd = torch.ones(2318)
    bn = dino_surp_block_l2(dummy_2318, mu, sd)
    assert torch.allclose(bn[:, 2304:].norm(dim=1), torch.ones(4), atol=1e-4)
    assert torch.allclose(bn[:, :384].norm(dim=1), torch.ones(4), atol=1e-4)
    print("Block L2 unit-sphere check PASSED")
    print("ALL SELF-TESTS PASSED")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        raise SystemExit(_run_self_test())
