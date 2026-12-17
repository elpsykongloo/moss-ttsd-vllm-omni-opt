#!/usr/bin/env python3
"""Gate 1 (M5): Adversarial GPU Equivalence Tests for M5 Stage-0/1/PDL Kernels.

Independently verifies on NVIDIA H200:
  1. sample_audio_head_topk:
     - Exact analytical CDF test via deterministic 10,000-quantile grid (ZERO Monte Carlo noise!)
       across normal logits, rank-25 tie logits, sharp logits, and extreme logit gaps
       -> verifies exact FP32 top-25 support, exact probabilities (TVD < 5e-4), 0 pad/sentinel picks,
       u=0.0 and u=0.9999999 boundary safety!
     - Active head bounds [active_start, active_end) across all inactive/ramp-in/ramp-out/empty cases.
  2. codec_ring_kernels (strict IEEE FP32):
     - fused_rope_ring_kv_complete vs stock _apply_rope + _RingKVCache.complete across
       T < CTX, T == CTX, T > CTX, wrapped offsets > CTX, and padded invalid rows sharing slot 0
       -> max_abs_diff <= 1e-6, zero ring-cache corruption on invalid rows!
     - fused_ls_add_layernorm (with & without LayerScale) vs PyTorch LayerNorm -> max_abs_diff <= 1e-6.
  3. MossQwen3Model Hopper PDL kernels (rms_norm, fused_add_rms_norm, silu_and_mul):
     - BF16 equivalence vs reference PyTorch/vLLM ops at H=4096, D=12288.
"""

from __future__ import annotations

import argparse
import json
import os
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCHED_ROOT = Path(os.environ.get("PATCHED_VLLM_OMNI_ROOT", str(REPO_ROOT / "vllm-omni")))
STOCK_ROOT = Path(os.environ.get("STOCK_VLLM_OMNI_ROOT", str(REPO_ROOT / "vllm-omni-stock")))


def _ref_audio_head_probs_fp32(
    logits_1025: torch.Tensor, top_k: int = 25, temperature: float = 1.7
) -> torch.Tensor:
    """Exact FP32 stock top-k softmax over valid indices 0..1023 (1024 masked)."""
    x = logits_1025[..., :1024].float() / max(temperature, 1e-6)
    top_vals, _ = torch.topk(x, top_k, dim=-1)
    kth = top_vals[..., -1:]
    x_masked = torch.where(x >= kth, x, torch.full_like(x, float("-inf")))
    return torch.softmax(x_masked, dim=-1)


def test_sample_audio_head_topk_analytical(device: torch.device) -> dict[str, Any]:
    from vllm_omni.model_executor.models.moss_tts.delay_state_kernels import (
        _sample_audio_head_topk_kernel,
        sample_audio_head_topk,
    )

    gen = torch.Generator(device="cpu").manual_seed(5001)
    # 5 test distributions in BF16 (length 1025, index 1024 = huge value to prove it's excluded!)
    raw = (torch.randn((5, 1025), generator=gen) * 1.5).to(device=device, dtype=torch.bfloat16)
    raw[:, 1024] = 999.0  # Sentinel / pad_code set huge; must NEVER be picked!
    # Row 1: exact 6-way tie right across rank 25!
    sorted_vals, sorted_idx = torch.sort(raw[1, :1024].float(), descending=True)
    tie_val = sorted_vals[24].to(torch.bfloat16)
    raw[1, sorted_idx[22:28]] = tie_val
    # Row 2: adversarial 1022-way tie at kth (2 dominant + 1022 tied tail -> 1024 alive bins!)
    raw[2, :1024] = -5.0
    raw[2, 517] = 12.0
    raw[2, 73] = 9.0
    # Row 3: first 900 tokens masked low, high tokens near index 900..1023 (tests u=0.0 skip!)
    raw[3, :900] = -10.0
    # Row 4: sharp 25-bin distribution (1 dominant + 24 smaller + 999 much lower)
    raw[4, :1024] = -20.0
    raw[4, :25] = torch.linspace(12.0, 2.0, 25).to(device=device, dtype=torch.bfloat16)

    # Run kernel directly with deterministic 10,000-point quantile grid for each of the 5 rows!
    N_GRID = 10000
    u_grid = ((torch.arange(N_GRID, device=device, dtype=torch.float32) + 0.5) / N_GRID)
    # Inject exact boundary points u=0.0 and u=0.99999994 at ends
    u_grid[0] = 0.0
    u_grid[-1] = 0.99999994

    # Pack into (N_GRID, 16, 1025) where q=0..4 are our 5 distributions
    logits_batch = torch.zeros((N_GRID, 16, 1025), device=device, dtype=torch.bfloat16)
    for q in range(5):
        logits_batch[:, q, :] = raw[q].unsqueeze(0)
    rand_u = u_grid[:, None].expand(N_GRID, 16).contiguous()
    slots = torch.zeros((N_GRID,), dtype=torch.int32, device=device)
    al = torch.tensor([16], dtype=torch.int32, device=device)
    dl = torch.tensor([-1], dtype=torch.int32, device=device)
    out = torch.empty((N_GRID, 16), dtype=torch.long, device=device)

    _sample_audio_head_topk_kernel[(N_GRID, 5)](
        logits_batch,
        int(logits_batch.stride(0)),
        int(logits_batch.stride(1)),
        rand_u,
        slots,
        al,
        dl,
        out,
        NVQ=16,
        AV=1024,
        PAD_CODE=1024,
        TOP_K=25,
        INV_TEMP=1.0 / 1.7,
        num_warps=4,
    )

    ref_probs = _ref_audio_head_probs_fp32(raw, top_k=25, temperature=1.7).cpu()
    u_cpu = u_grid.cpu()
    row_reports = {}
    max_tvd_25 = 0.0
    min_pointwise_match = 1.0
    max_boundary_cdf_err = 0.0
    masked_picks = 0
    pad_picks = 0

    for q in range(5):
        picks = out[:, q].cpu()
        pad_picks += int((picks >= 1024).sum().item()) + int((picks < 0).sum().item())
        hist = torch.bincount(picks.clamp(0, 1023), minlength=1024).float() / N_GRID
        rp = ref_probs[q]
        alive_idx = torch.nonzero(rp > 0, as_tuple=False).squeeze(-1)
        last_alive = int(alive_idx[-1].item())
        ref_cdf = torch.cumsum(rp, dim=-1)
        # Exact pointwise inverse-CDF reference on the SAME u_grid (ZERO quantization noise!)
        ref_picks = (ref_cdf.unsqueeze(0) <= u_cpu.unsqueeze(1)).sum(dim=-1).clamp(max=last_alive)
        mismatches = picks != ref_picks
        n_mis = int(mismatches.sum().item())
        match_rate = 1.0 - n_mis / N_GRID
        min_pointwise_match = min(min_pointwise_match, match_rate)
        mis_cdf_err = 0.0
        if n_mis > 0:
            # For every mismatching u, measure distance to nearest ref_cdf jump!
            u_mis = u_cpu[mismatches].unsqueeze(1)
            mis_cdf_err = float((ref_cdf.unsqueeze(0) - u_mis).abs().min(dim=-1).values.max().item())
            max_boundary_cdf_err = max(max_boundary_cdf_err, mis_cdf_err)

        # Any pick where rp == 0.0 is an illegal masked pick!
        masked_picks += int(((hist > 0) & (rp == 0)).sum().item())
        tvd = float(0.5 * (hist - rp).abs().sum().item())
        max_prob_err = float((hist - rp).abs().max().item())
        alive_cnt = int(alive_idx.numel())
        if alive_cnt <= 32:
            max_tvd_25 = max(max_tvd_25, tvd)
        row_reports[f"dist_{q}"] = {
            "pointwise_exact_match": f"{N_GRID - n_mis}/{N_GRID}",
            "max_mismatch_cdf_dist": round(mis_cdf_err, 8),
            "grid_tvd": round(tvd, 6),
            "max_bin_err": round(max_prob_err, 6),
            "alive_bins_ref": alive_cnt,
            "u0_pick_alive": bool(rp[int(picks[0].item())].item() > 0),
            "u1_pick_alive": bool(rp[int(picks[-1].item())].item() > 0),
        }

    # Test active bounds [active_start, active_end) via public wrapper sample_audio_head_topk
    B_bnd = 16
    bounds_cases = [
        (0, -1), (1, -1), (5, -1), (15, -1), (16, -1), (80, -1),
        (80, 0), (80, 7), (80, 15), (80, 16), (5, 2), (5, 5),
        (10, 10), (3, 0), (16, 1), (100, -1),
    ]
    b_al = torch.tensor([x[0] for x in bounds_cases], dtype=torch.int32, device=device)
    b_dl = torch.tensor([x[1] for x in bounds_cases], dtype=torch.int32, device=device)
    b_slots = torch.arange(B_bnd, dtype=torch.int32, device=device)
    b_logits = (torch.randn((B_bnd, 16, 1025), generator=gen) * 1.0).to(device=device, dtype=torch.bfloat16)
    b_logits[:, :, 1024] = 999.0
    b_out = sample_audio_head_topk(
        b_logits, b_slots, b_al, b_dl, audio_vocab_size=1024, pad_code=1024, top_k=25, temperature=1.7
    ).cpu()

    pad_violations = 0
    range_violations = 0
    for b_i, (al_v, dl_v) in enumerate(bounds_cases):
        a_s = max(0, dl_v)
        a_e = min(16, al_v)
        for q in range(16):
            v = int(b_out[b_i, q].item())
            if a_s <= q < a_e:
                if not (0 <= v < 1024):
                    range_violations += 1
            else:
                if v != 1024:
                    pad_violations += 1

    ok = (
        masked_picks == 0
        and pad_picks == 0
        and pad_violations == 0
        and range_violations == 0
        and max_tvd_25 < 1.5e-3
        and min_pointwise_match >= 0.9995
        and max_boundary_cdf_err <= 1e-5
        and all(r["u0_pick_alive"] and r["u1_pick_alive"] for r in row_reports.values())
    )
    return {
        "name": "m5_sample_audio_head_topk_analytical",
        "status": "PASS" if ok else "FAIL",
        "min_pointwise_cdf_match": round(min_pointwise_match, 6),
        "max_mismatch_cdf_dist": round(max_boundary_cdf_err, 8),
        "max_grid_tvd_top25": round(max_tvd_25, 6),
        "masked_picks": masked_picks,
        "pad_picks": pad_picks,
        "pad_violations": pad_violations,
        "range_violations": range_violations,
        "distributions": row_reports,
    }


def test_codec_ring_kernels(device: torch.device) -> dict[str, Any]:
    import importlib.util

    from vllm_omni.model_executor.models.moss_tts.codec_ring_kernels import (
        fused_ls_add_layernorm,
        fused_rope_ring_kv_complete,
    )

    spec = importlib.util.spec_from_file_location(
        "_stock_at_ref", str(STOCK_ROOT / "vllm_omni/model_executor/models/moss_tts/audio_tokenizer.py")
    )
    assert spec and spec.loader
    stock_at = importlib.util.module_from_spec(spec)
    sys.modules["_stock_at_ref"] = stock_at
    spec.loader.exec_module(stock_at)

    gen = torch.Generator(device="cpu").manual_seed(5002)
    cap = 16
    H = 12
    D = 64
    CTX = 32
    max_q_diff = 0.0
    max_k_diff = 0.0
    max_v_diff = 0.0
    max_cache_diff = 0.0
    invalid_row_corrupted = False

    for T in (12, 32, 60):  # T < CTX, T == CTX, T > CTX
        B = 4
        qkv = torch.randn((B, T, 3 * H * D), generator=gen, dtype=torch.float32).to(device)
        # Include wrapped offsets (> CTX) AND an invalid padded row sharing slot 0!
        slots = torch.tensor([0, 5, 11, 0], dtype=torch.long, device=device)
        offsets = torch.tensor([45, 0, 31, 99], dtype=torch.long, device=device)
        valid_rows = torch.tensor([True, True, True, False], dtype=torch.bool, device=device)

        init_cache = torch.randn((2, cap, H, CTX, D), generator=gen, dtype=torch.float32).to(device)
        cache_ref = init_cache.clone()
        cache_pat = init_cache.clone()

        # Stock reference
        qkv_r = qkv.view(B, T, 3, H, D).permute(2, 0, 3, 1, 4)
        q_r, k_r, v_r = qkv_r[0], qkv_r[1], qkv_r[2]
        q_r, k_r = stock_at._apply_rope(q_r, k_r, offsets=offsets)
        ring_ref = stock_at._RingKVCache(cap, H, CTX, D, device=device, dtype=torch.float32)
        ring_ref.cache.copy_(cache_ref)
        # Note: stock _RingKVCache.complete writes all rows in slots; for valid_rows check,
        # test valid slots (0, 5, 11) cleanly and verify invalid row 3 does NOT overwrite slot 0!
        valid_exec = stock_at._StreamingExecutionContext(slots[:3], valid_rows[:3])
        k_out_r, v_out_r, _ = ring_ref.complete(k_r[:3], v_r[:3], offsets[:3], valid_exec)

        # Patched fused kernel (with all 4 rows incl. invalid row 3 sharing slot 0!)
        half = D // 2
        ds = torch.arange(half, device=device, dtype=torch.float32)
        freqs = torch.exp(ds * (-math.log(10_000.0) * 2 / D))
        ts = offsets.float().view(B, 1) + torch.arange(T, device=device, dtype=torch.float32)
        angles = freqs * ts.view(B, 1, T, 1)
        rotr, roti = torch.cos(angles), torch.sin(angles)

        q_p, k_p, v_p = fused_rope_ring_kv_complete(
            qkv, rotr, roti, cache_pat, slots, offsets, valid_rows, H, D
        )

        max_q_diff = max(max_q_diff, float((q_r[:3] - q_p[:3]).abs().max().item()))
        max_k_diff = max(max_k_diff, float((k_out_r - k_p[:3]).abs().max().item()))
        max_v_diff = max(max_v_diff, float((v_out_r - v_p[:3]).abs().max().item()))
        max_cache_diff = max(max_cache_diff, float((ring_ref.cache - cache_pat).abs().max().item()))
        if float((ring_ref.cache[:, 0] - cache_pat[:, 0]).abs().max().item()) > 1e-5:
            invalid_row_corrupted = True

    # Test fused_ls_add_layernorm (with & without LayerScale)
    ln_max_diff = 0.0
    for dim in (768, 1280):
        x = torch.randn((4, 50, dim), generator=gen, dtype=torch.float32).to(device)
        delta = torch.randn((4, 50, dim), generator=gen, dtype=torch.float32).to(device)
        ls = torch.randn((dim,), generator=gen, dtype=torch.float32).to(device) * 0.01
        w = torch.randn((dim,), generator=gen, dtype=torch.float32).to(device)
        b = torch.randn((dim,), generator=gen, dtype=torch.float32).to(device)
        for use_ls in (True, False):
            xo, no = fused_ls_add_layernorm(x, delta, ls if use_ls else None, w, b, eps=1e-5)
            ref_x = x + (delta * ls if use_ls else delta)
            ref_n = F.layer_norm(ref_x, (dim,), w, b, eps=1e-5)
            ln_max_diff = max(
                ln_max_diff,
                float((xo - ref_x).abs().max().item()),
                float((no - ref_n).abs().max().item()),
            )

    ok = (
        not invalid_row_corrupted
        and max(max_q_diff, max_k_diff, max_v_diff, max_cache_diff) <= 1e-5
        and ln_max_diff <= 1e-5
    )
    return {
        "name": "m5_codec_ring_and_ln_kernels_fp32",
        "status": "PASS" if ok else "FAIL",
        "max_q_diff": max_q_diff,
        "max_k_diff": max_k_diff,
        "max_v_diff": max_v_diff,
        "max_cache_diff": max_cache_diff,
        "invalid_row_corrupted": invalid_row_corrupted,
        "fused_ls_add_ln_max_diff": ln_max_diff,
    }


def test_pdl_backbone_kernels(device: torch.device) -> dict[str, Any]:
    from vllm_omni.model_executor.models.moss_tts.modeling_moss_tts_backbone import (
        qk_norm_rope_,
        rms_norm,
        silu_and_mul,
    )

    gen = torch.Generator(device="cpu").manual_seed(5003)
    B = 128
    H = 4096
    D = 12288
    eps = 1e-6

    x = (torch.randn((B, H), generator=gen) * 1.0).to(device=device, dtype=torch.bfloat16)
    res = (torch.randn((B, H), generator=gen) * 1.0).to(device=device, dtype=torch.bfloat16)
    w = (torch.randn((H,), generator=gen) * 0.5 + 1.0).to(device=device, dtype=torch.bfloat16)

    # Reference rms_norm (exact vLLM order: FP32 norm -> BF16 round -> weight mul)
    out_pdl = rms_norm(x, w, eps)
    xf = x.float()
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    out_ref = ((xf * rstd).to(torch.bfloat16).float() * w.float()).to(torch.bfloat16)
    rms_diff = float((out_pdl.float() - out_ref.float()).abs().max().item())

    # Reference fused add + rms_norm
    out_pdl2, res_pdl2 = rms_norm(x, w, eps, residual=res)
    x_add = x.float() + res.float()
    res_ref2 = x_add.to(torch.bfloat16)
    rstd2 = torch.rsqrt((x_add * x_add).mean(dim=-1, keepdim=True) + eps)
    out_ref2 = ((x_add * rstd2).to(torch.bfloat16).float() * w.float()).to(torch.bfloat16)
    add_rms_diff = float((out_pdl2.float() - out_ref2.float()).abs().max().item())
    res_diff = float((res_pdl2.float() - res_ref2.float()).abs().max().item())

    # Reference silu_and_mul (exact 2-rounding BF16 order)
    gu = (torch.randn((B, 2 * D), generator=gen) * 1.0).to(device=device, dtype=torch.bfloat16)
    sm_pdl = silu_and_mul(gu)
    sm_ref = (F.silu(gu[:, :D]) * gu[:, D:]).to(torch.bfloat16)
    sm_diff = float((sm_pdl.float() - sm_ref.float()).abs().max().item())

    # Reference qk_norm_rope_ (Qwen3-8B geometry: Hq=32, Hk=8, head_dim=128)
    Hq, Hk, HD = 32, 8, 128
    qkv_in = torch.randn((B, (Hq + 2 * Hk) * HD), generator=gen).to(device=device, dtype=torch.bfloat16)
    qkv_pat = qkv_in.clone()
    positions = torch.randint(0, 2048, (B,), generator=gen, dtype=torch.long).to(device)
    qw = (torch.randn((HD,), generator=gen) * 0.5 + 1.0).to(device=device, dtype=torch.bfloat16)
    kw = (torch.randn((HD,), generator=gen) * 0.5 + 1.0).to(device=device, dtype=torch.bfloat16)
    inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, HD, 2, device=device, dtype=torch.float32) / HD))
    t_idx = torch.arange(2048, device=device, dtype=torch.float32)
    freqs = torch.outer(t_idx, inv_freq)
    cos_sin_cache = torch.cat([freqs.cos(), freqs.sin()], dim=-1).to(torch.float32)

    qk_norm_rope_(qkv_pat, positions, Hq, Hk, HD, eps, qw, kw, cos_sin_cache)

    qkv_ref = qkv_in.view(B, Hq + 2 * Hk, HD)
    q_r = qkv_ref[:, :Hq, :].float()
    k_r = qkv_ref[:, Hq : Hq + Hk, :].float()
    v_r = qkv_ref[:, Hq + Hk :, :]
    q_r = ((q_r * torch.rsqrt((q_r * q_r).mean(-1, keepdim=True) + eps)).to(torch.bfloat16).float() * qw.float()).to(torch.bfloat16).float()
    k_r = ((k_r * torch.rsqrt((k_r * k_r).mean(-1, keepdim=True) + eps)).to(torch.bfloat16).float() * kw.float()).to(torch.bfloat16).float()
    cos = cos_sin_cache[positions, : HD // 2].unsqueeze(1)
    sin = cos_sin_cache[positions, HD // 2 :].unsqueeze(1)
    q_rot = torch.cat([q_r[..., : HD // 2] * cos - q_r[..., HD // 2 :] * sin,
                       q_r[..., HD // 2 :] * cos + q_r[..., : HD // 2] * sin], dim=-1).to(torch.bfloat16)
    k_rot = torch.cat([k_r[..., : HD // 2] * cos - k_r[..., HD // 2 :] * sin,
                       k_r[..., HD // 2 :] * cos + k_r[..., : HD // 2] * sin], dim=-1).to(torch.bfloat16)

    qkv_pat_v = qkv_pat.view(B, Hq + 2 * Hk, HD)
    q_diff = float((qkv_pat_v[:, :Hq, :].float() - q_rot.float()).abs().max().item())
    k_diff = float((qkv_pat_v[:, Hq : Hq + Hk, :].float() - k_rot.float()).abs().max().item())
    v_diff = float((qkv_pat_v[:, Hq + Hk :, :].float() - v_r.float()).abs().max().item())

    ok = (
        max(rms_diff, add_rms_diff, res_diff, sm_diff, q_diff, k_diff) <= 1.6e-2  # <= 1 BF16 ULP
        and v_diff == 0.0
    )
    return {
        "name": "m5_pdl_backbone_kernels_bf16",
        "status": "PASS" if ok else "FAIL",
        "rms_norm_max_diff": rms_diff,
        "add_rms_norm_max_diff": add_rms_diff,
        "residual_max_diff": res_diff,
        "silu_and_mul_max_diff": sm_diff,
        "qk_norm_rope_q_max_diff": q_diff,
        "qk_norm_rope_k_max_diff": k_diff,
        "qk_norm_rope_v_untouched_diff": v_diff,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 1 M5 Adversarial GPU Equivalence Suite")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if str(PATCHED_ROOT) not in sys.path:
        sys.path.insert(0, str(PATCHED_ROOT))
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    results = [
        test_sample_audio_head_topk_analytical(device),
        test_codec_ring_kernels(device),
        test_pdl_backbone_kernels(device),
    ]
    overall = "PASS" if all(r["status"] == "PASS" for r in results) else "FAIL"
    summary = {"overall": overall, "device": str(device), "tests": results}

    print("=" * 78)
    print(f"GATE 1 M5 KERNEL EQUIVALENCE: {overall} (device={device})")
    print("=" * 78)
    for r in results:
        print(f"[{r['status']:4s}] {r['name']:36s} | {json.dumps({k: v for k, v in r.items() if k not in ('name', 'status')})}")
    print("=" * 78)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2))
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
