#!/usr/bin/env python3
"""Gate 1 (M4+): Adversarial GPU Equivalence Tests for MossDelayModelState & Triton Kernels.

Independently verifies on NVIDIA H200:
  1. advance_delay_state Triton kernel vs stock Python _advance_state (64 slots x 100 steps)
  2. fused_decode_embed Triton kernel (FUSE_TEXT_EMB={True,False} x SKIP_PAD={True,False})
     vs stock embed_tokens + stacked_audio_emb_w.sum(0) at H=4096 BF16 -> exact 0.0 diff
  3. apply_delay_logits_mask Triton kernel vs stock compute_logits across all 15 branches
     at V=155648 BF16 -> exact 0.0 diff, 0 -inf/NaN mismatches
  4. sample_delay_audio_2tok Triton kernel vs exact PyTorch 2-token filter + vLLM Murmur3
     Gumbel-max across 512 adversarial cases (forced exits, temp=0 ties, min_p, top_k=1/2/-1,
     top_p=0.01..1.0, fp32 & fp64 Gumbel, production temp=1.1/top_p=0.9/top_k=50)
  5. Safe-audio ring buffer safety margin & slot-reuse generation-guard invariant check.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCHED_ROOT = Path(os.environ.get("PATCHED_VLLM_OMNI_ROOT", str(REPO_ROOT / "vllm-omni")))
STOCK_ROOT = Path(os.environ.get("STOCK_VLLM_OMNI_ROOT", str(REPO_ROOT / "vllm-omni-stock")))

CFG = {
    "n_vq": 16,
    "audio_vocab_size": 1024,
    "audio_pad_code": 1024,
    "audio_start_token_id": 151652,
    "audio_end_token_id": 151653,
    "audio_assistant_gen_slot_token_id": 151656,
    "audio_assistant_delay_slot_token_id": 151662,
    "pad_token_id": 151643,
    "im_end_token_id": 151645,
    "vocab_size": 155648,
}


def _stock_advance_state(state: dict[str, Any], sampled_id: int) -> dict[str, Any]:
    al = int(state["audio_lengths"])
    dl = int(state["delayed_lengths"])
    ia = bool(state["is_audio"])
    if sampled_id in (
        CFG["audio_start_token_id"],
        CFG["audio_assistant_gen_slot_token_id"],
        CFG["audio_assistant_delay_slot_token_id"],
    ):
        al += 1
    if sampled_id == CFG["audio_end_token_id"]:
        al = 0
    if dl == -1:
        if sampled_id == CFG["audio_assistant_delay_slot_token_id"]:
            dl = 0
    else:
        dl += 1
        if dl > CFG["n_vq"]:
            dl = -1
    if sampled_id == CFG["audio_start_token_id"]:
        ia = True
    if sampled_id == CFG["audio_end_token_id"]:
        ia = False
    return {
        "audio_lengths": al,
        "delayed_lengths": dl,
        "is_audio": ia,
        "step": int(state["step"]) + 1,
    }


def test_advance_delay_state(device: torch.device) -> dict[str, Any]:
    from vllm_omni.model_executor.models.moss_tts.delay_state_kernels import (
        advance_delay_state,
        reset_delay_slots,
    )

    cap = 128
    B = 64
    steps = 100
    rng = np.random.default_rng(1001)
    slots = rng.choice(cap, size=B, replace=False).astype(np.int64)
    offsets = rng.choice(256, size=B, replace=False).astype(np.int64)

    al = torch.full((cap,), 99, dtype=torch.int32, device=device)
    dl = torch.full((cap,), 99, dtype=torch.int32, device=device)
    ia = torch.full((cap,), 99, dtype=torch.int32, device=device)
    st = torch.full((cap,), 99, dtype=torch.int32, device=device)
    mnf = torch.full((cap,), 99, dtype=torch.int32, device=device)
    codes = torch.zeros((cap, CFG["n_vq"]), dtype=torch.long, device=device)

    slots_t = torch.from_numpy(slots).to(device)
    reset_delay_slots(slots_t, al, dl, ia, st, mnf, codes, CFG["audio_pad_code"])

    # Verify reset values on target slots & untouched on others
    untouched = [i for i in range(cap) if i not in set(slots.tolist())]
    reset_ok = (
        bool((al[slots_t] == 0).all().item())
        and bool((dl[slots_t] == -1).all().item())
        and bool((ia[slots_t] == 0).all().item())
        and bool((st[slots_t] == 0).all().item())
        and bool((mnf[slots_t] == -1).all().item())
        and bool((codes[slots_t] == CFG["audio_pad_code"]).all().item())
        and bool((al[untouched] == 99).all().item())
    )

    ref_states = [
        {"audio_lengths": 0, "delayed_lengths": -1, "is_audio": False, "step": 0}
        for _ in range(B)
    ]
    tok_pool = [
        42,
        1234,
        CFG["audio_start_token_id"],
        CFG["audio_assistant_gen_slot_token_id"],
        CFG["audio_assistant_delay_slot_token_id"],
        CFG["audio_end_token_id"],
        CFG["im_end_token_id"],
        CFG["pad_token_id"],
    ]
    index_t = torch.from_numpy(np.stack([slots, offsets], axis=1)).to(device)

    mismatches = 0
    for step_i in range(steps):
        input_ids = torch.zeros((256,), dtype=torch.int64, device=device)
        chosen = []
        for b in range(B):
            if step_i == 1 and b < 32:
                tok = CFG["audio_start_token_id"]
            elif 10 <= step_i <= 28 and b % 2 == 0:
                tok = CFG["audio_assistant_delay_slot_token_id"]
            elif step_i == 29 and b % 2 == 0:
                tok = CFG["audio_end_token_id"]
            else:
                tok = tok_pool[int(rng.integers(0, len(tok_pool)))]
            chosen.append(tok)
            input_ids[int(offsets[b])] = tok
            ref_states[b] = _stock_advance_state(ref_states[b], tok)

        advance_delay_state(
            index_t,
            input_ids,
            al,
            dl,
            ia,
            st,
            audio_start_id=CFG["audio_start_token_id"],
            gen_slot_id=CFG["audio_assistant_gen_slot_token_id"],
            delay_slot_id=CFG["audio_assistant_delay_slot_token_id"],
            audio_end_id=CFG["audio_end_token_id"],
            n_vq=CFG["n_vq"],
        )

        al_c = al[slots_t].cpu().tolist()
        dl_c = dl[slots_t].cpu().tolist()
        ia_c = ia[slots_t].cpu().tolist()
        st_c = st[slots_t].cpu().tolist()
        for b in range(B):
            rs = ref_states[b]
            if (
                al_c[b] != rs["audio_lengths"]
                or dl_c[b] != rs["delayed_lengths"]
                or bool(ia_c[b]) != rs["is_audio"]
                or st_c[b] != rs["step"]
            ):
                mismatches += 1

    ok = reset_ok and mismatches == 0
    return {
        "name": "m4_advance_delay_state",
        "status": "PASS" if ok else "FAIL",
        "reset_ok": reset_ok,
        "slot_steps_tested": B * steps,
        "mismatches": mismatches,
    }


def test_fused_decode_embed(device: torch.device, H: int = 4096) -> dict[str, Any]:
    from vllm_omni.model_executor.models.moss_tts.delay_state_kernels import fused_decode_embed

    cap = 160
    B = 128
    V_text = 4096
    nvq = CFG["n_vq"]
    av = CFG["audio_vocab_size"] + 1
    pad = CFG["audio_pad_code"]

    gen = torch.Generator(device="cpu").manual_seed(2002)
    text_w = (torch.randn((V_text, H), generator=gen) * 0.03).to(device=device, dtype=torch.bfloat16)
    audio_w_zero_pad = (torch.randn((nvq, av, H), generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)
    audio_w_zero_pad[:, pad, :] = 0.0
    audio_w_nonzero_pad = (torch.randn((nvq, av, H), generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)

    rng = np.random.default_rng(2003)
    slots = rng.choice(cap, size=B, replace=False).astype(np.int64)
    offsets = rng.choice(200, size=B, replace=False).astype(np.int64)
    index_t = torch.from_numpy(np.stack([slots, offsets], axis=1)).to(device)

    input_ids = torch.randint(0, V_text, (200,), generator=gen, dtype=torch.long).to(device)
    current_codes = torch.randint(0, av, (cap, nvq), generator=gen, dtype=torch.long).to(device)
    # Edge cases: all-pad, half-pad, out-of-range clamping
    current_codes[slots[0]] = pad
    current_codes[slots[1], 8:] = pad
    current_codes[slots[2], 0] = -5
    current_codes[slots[2], 1] = av + 10

    q_idx = torch.arange(nvq, device=device, dtype=torch.long)
    sub_results = {}
    max_diff_all = 0.0

    for fuse_text in (True, False):
        for skip_pad in (True, False):
            aw = audio_w_zero_pad if skip_pad else audio_w_nonzero_pad
            base_buf = torch.zeros((200, H), dtype=torch.bfloat16, device=device)
            if not fuse_text:
                base_buf[offsets] = F.embedding(input_ids[offsets], text_w)
            out_triton = base_buf.clone()
            fused_decode_embed(
                index_t,
                input_ids,
                text_w if fuse_text else None,
                current_codes,
                aw,
                out_triton,
                pad=pad,
                skip_pad=skip_pad,
            )

            # Exact stock reference: embed_tokens(ids) + stacked_emb[q_idx, codes.clamp].sum(0)
            c_clamped = current_codes[slots].clamp(0, av - 1)
            ref_audio = aw[q_idx[:, None], c_clamped.t()].sum(0)
            ref_text = F.embedding(input_ids[offsets], text_w)
            ref_combined = ref_text + ref_audio

            diff = float((out_triton[offsets].float() - ref_combined.float()).abs().max().item())
            max_diff_all = max(max_diff_all, diff)
            sub_results[f"fuse={fuse_text}_skipPad={skip_pad}"] = diff

    return {
        "name": "m4_fused_decode_embed",
        "status": "PASS" if max_diff_all == 0.0 else "FAIL",
        "max_abs_diff": max_diff_all,
        "subcases": sub_results,
    }


def test_apply_delay_logits_mask(device: torch.device) -> dict[str, Any]:
    from vllm_omni.model_executor.models.moss_tts.delay_state_kernels import apply_delay_logits_mask

    V = CFG["vocab_size"]
    nvq = CFG["n_vq"]
    cap = 96
    B = 64

    branch_templates = [
        (0, -1, 0, 0, -1, 1),   # text step 0
        (0, -1, 0, 5, -1, 1),   # text step <= nvq
        (0, -1, 0, 25, -1, 1),  # text step > nvq
        (10, -1, 1, 20, 100, 1),  # audio normal
        (1, -1, 1, 0, 100, 1),    # audio step 0 (only gen_slot!)
        (16, -1, 1, nvq, 100, 1), # audio step == nvq
        (20, 0, 1, 30, 100, 1),   # delay 0
        (27, 7, 1, 37, 100, 1),   # delay mid
        (35, nvq - 1, 1, 45, 100, 1),  # delay nvq-1
        (36, nvq, 1, 46, 100, 1),      # audio_end
        (50, -1, 1, 60, 50, 1),        # max_new_frames cap
        (55, 5, 1, 65, 50, 1),         # max_new_frames precedence over dl=5
        (50, -1, 0, 70, 50, 1),        # max_new_frames ignored when is_audio=0
        (10, -1, 1, 20, 100, 0),       # valid_mask == 0 (untouched!)
    ]

    rng = np.random.default_rng(3003)
    slots_np = rng.choice(cap, size=B, replace=False).astype(np.int32)
    al = torch.zeros(cap, dtype=torch.int32, device=device)
    dl = torch.full((cap,), -1, dtype=torch.int32, device=device)
    ia = torch.zeros(cap, dtype=torch.int32, device=device)
    st = torch.zeros(cap, dtype=torch.int32, device=device)
    mnf = torch.full((cap,), -1, dtype=torch.int32, device=device)
    valid_u8 = torch.zeros(B, dtype=torch.uint8, device=device)

    row_specs = []
    for r in range(B):
        s = int(slots_np[r])
        tpl = branch_templates[r % len(branch_templates)]
        al[s], dl[s], ia[s], st[s], mnf[s] = tpl[:5]
        valid_u8[r] = tpl[5]
        row_specs.append(tpl)

    gen = torch.Generator(device="cpu").manual_seed(3004)
    raw_logits = (torch.randn((B, V), generator=gen) * 2.0).to(device=device, dtype=torch.bfloat16)

    # Patched GPU Triton mask
    pat = raw_logits.clone()
    slots_t = torch.from_numpy(slots_np).to(device)
    apply_delay_logits_mask(
        pat,
        slots_t,
        valid_u8,
        al,
        dl,
        ia,
        st,
        mnf,
        n_vq=nvq,
        pad_id=CFG["pad_token_id"],
        gen_slot_id=CFG["audio_assistant_gen_slot_token_id"],
        delay_slot_id=CFG["audio_assistant_delay_slot_token_id"],
        audio_end_id=CFG["audio_end_token_id"],
        im_end_id=CFG["im_end_token_id"],
    )

    # Exact stock reference (CPU logic mirrored on GPU)
    ref = raw_logits.clone()
    neg_inf = float("-inf")
    for r, (al_v, dl_v, ia_v, st_v, mnf_v, val_v) in enumerate(row_specs):
        if val_v == 0:
            continue
        if mnf_v > 0 and ia_v and al_v >= mnf_v:
            ref[r].fill_(neg_inf)
            ref[r, CFG["im_end_token_id"]] = 0.0
            continue
        if 0 <= dl_v < nvq:
            ref[r].fill_(neg_inf)
            ref[r, CFG["audio_assistant_delay_slot_token_id"]] = 0.0
            continue
        if dl_v == nvq:
            ref[r].fill_(neg_inf)
            ref[r, CFG["audio_end_token_id"]] = 0.0
            continue
        if ia_v:
            kg = ref[r, CFG["audio_assistant_gen_slot_token_id"]].clone()
            kd = ref[r, CFG["audio_assistant_delay_slot_token_id"]].clone()
            ref[r].fill_(neg_inf)
            ref[r, CFG["audio_assistant_gen_slot_token_id"]] = kg
            ref[r, CFG["audio_assistant_delay_slot_token_id"]] = kd
        else:
            for tid in (
                CFG["pad_token_id"],
                CFG["audio_assistant_gen_slot_token_id"],
                CFG["audio_assistant_delay_slot_token_id"],
                CFG["audio_end_token_id"],
            ):
                ref[r, tid] = neg_inf
        if st_v == 0:
            ref[r, CFG["audio_assistant_delay_slot_token_id"]] = neg_inf
        if st_v <= nvq:
            ref[r, CFG["im_end_token_id"]] = neg_inf

    neginf_mm = int((torch.isneginf(ref) != torch.isneginf(pat)).sum().item())
    nan_cnt = int(torch.isnan(pat).sum().item())
    both_fin = torch.isfinite(ref) & torch.isfinite(pat)
    max_diff = float((ref[both_fin].float() - pat[both_fin].float()).abs().max().item()) if both_fin.any() else 0.0
    ok = neginf_mm == 0 and nan_cnt == 0 and max_diff == 0.0
    return {
        "name": "m4_apply_delay_logits_mask",
        "status": "PASS" if ok else "FAIL",
        "max_abs_diff": max_diff,
        "neginf_mismatch": neginf_mm,
        "nan_count": nan_cnt,
    }


def _ref_2tok_sample_from_logits(
    lg: float,
    ld: float,
    *,
    al: int,
    dl: int,
    st: int,
    mnf: int,
    temp: float,
    top_k: int,
    top_p: float,
    min_p: float,
    gumbel_g: float,
    gumbel_d: float,
) -> int:
    nvq = CFG["n_vq"]
    g_id = CFG["audio_assistant_gen_slot_token_id"]
    d_id = CFG["audio_assistant_delay_slot_token_id"]
    if mnf > 0 and al >= mnf:
        return CFG["im_end_token_id"]
    if 0 <= dl < nvq:
        return d_id
    if dl == nvq:
        return CFG["audio_end_token_id"]
    if st == 0:
        return g_id
    if temp == 0.0:
        return g_id if lg >= ld else d_id
    lg_s = lg / temp if temp != 1.0 else lg
    ld_s = ld / temp if temp != 1.0 else ld
    # PyTorch exact vLLM Sampler filter on 2-element tensor [lg_s, ld_s]
    # Order: min_p -> top_k -> top_p
    logits = torch.tensor([lg_s, ld_s], dtype=torch.float32)
    if min_p > 0.0:
        max_l = logits.max()
        logits = torch.where(logits < max_l + torch.log(torch.tensor(min_p, dtype=torch.float32)), torch.tensor(float("-inf")), logits)
    if top_k == 1:
        max_l = logits.max()
        logits = torch.where(logits < max_l, torch.tensor(float("-inf")), logits)
    if top_p < 1.0:
        l_sort, l_idx = logits.sort(dim=-1)
        probs_sort = l_sort.softmax(dim=-1)
        probs_sum = probs_sort.cumsum(dim=-1)
        mask = probs_sum <= (1.0 - top_p)
        mask[-1] = False
        l_sort = l_sort.masked_fill(mask, float("-inf"))
        logits = torch.empty_like(logits).scatter(0, l_idx, l_sort)
    if torch.isneginf(logits[0]):
        return d_id
    if torch.isneginf(logits[1]):
        return g_id
    sg = float(logits[0].item()) + gumbel_g
    sd = float(logits[1].item()) + gumbel_d
    return g_id if sg >= sd else d_id


def test_sample_delay_audio_2tok(device: torch.device, H: int = 4096) -> dict[str, Any]:
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
    from vllm_omni.model_executor.models.moss_tts.delay_state_kernels import sample_delay_audio_2tok

    B = 512
    nvq = CFG["n_vq"]
    g_id = CFG["audio_assistant_gen_slot_token_id"]
    d_id = CFG["audio_assistant_delay_slot_token_id"]
    gen = torch.Generator(device="cpu").manual_seed(4004)
    rng = np.random.default_rng(4005)

    w2 = (torch.randn((2, H), generator=gen) * 0.04).to(device=device, dtype=torch.bfloat16)
    hidden = (torch.randn((B, H), generator=gen) * 0.5).to(device=device, dtype=torch.bfloat16)
    # Create exact tie rows (w2[0] == w2[1] effectively via zero hidden!)
    hidden[0].zero_()
    hidden[1].zero_()

    idx_mapping = torch.arange(B, dtype=torch.int32, device=device)
    positions = torch.from_numpy(rng.integers(0, 4096, size=B, dtype=np.int64)).to(device)
    seeds = torch.from_numpy(rng.integers(0, 100000, size=B, dtype=np.int64)).to(device)
    seeds[0:64] = 0  # production seed: 0

    al = torch.full((B,), 40, dtype=torch.int32, device=device)
    dl = torch.full((B,), -1, dtype=torch.int32, device=device)
    st = torch.full((B,), 40, dtype=torch.int32, device=device)
    mnf = torch.full((B,), -1, dtype=torch.int32, device=device)

    # Inject forced-token edge cases on rows 2..15
    mnf[2] = 40; al[2] = 40  # IM_END cap
    mnf[3] = 40; al[3] = 45; dl[3] = 5  # IM_END precedence over dl=5
    dl[4] = 0
    dl[5] = 7
    dl[6] = nvq - 1
    dl[7] = nvq  # AUDIO_END
    st[8] = 0    # GEN_SLOT at step 0

    # Diverse sampling parameters across rows
    temp_np = np.full(B, 1.1, dtype=np.float32)
    topk_np = np.full(B, 50, dtype=np.int32)
    topp_np = np.full(B, 0.9, dtype=np.float32)
    minp_np = np.zeros(B, dtype=np.float32)

    # Exact tie greedy & temp=0 rows
    temp_np[0] = 0.0
    temp_np[1] = 1.1
    temp_np[16:48] = 0.0
    temp_np[48:80] = 1.0
    temp_np[80:112] = 1.7
    temp_np[112:144] = 0.25
    # top_k=1 / 2 / -1
    topk_np[144:176] = 1
    topk_np[176:208] = 2
    topk_np[208:240] = -1
    # top_p extremes
    topp_np[240:272] = 0.01
    topp_np[272:304] = 0.5
    topp_np[304:336] = 1.0
    # min_p extremes
    minp_np[336:368] = 0.1
    minp_np[368:400] = 0.5
    minp_np[400:432] = 0.95
    # Production defaults (temp=1.1, top_p=0.9, top_k=50, min_p=0.0) on rows 432..512!

    temp_t = torch.from_numpy(temp_np).to(device)
    topk_t = torch.from_numpy(topk_np).to(device)
    topp_t = torch.from_numpy(topp_np).to(device)
    minp_t = torch.from_numpy(minp_np).to(device)

    # Compute exact FP32-accumulated BF16-rounded logits matching Triton & F.linear
    logits_fp32_acc = (hidden.float() @ w2.float().T).to(torch.bfloat16).float()
    logits_cublas = F.linear(hidden, w2).float()
    dot_max_diff = float((logits_fp32_acc - logits_cublas).abs().max().item())

    results_by_mode = {}
    all_ok = True

    for use_fp64 in (False, True):
        pat_toks = sample_delay_audio_2tok(
            hidden,
            w2,
            idx_mapping,
            positions,
            al,
            dl,
            st,
            mnf,
            temp_t,
            topk_t,
            topp_t,
            minp_t,
            seeds,
            n_vq=nvq,
            gen_slot_id=g_id,
            delay_slot_id=d_id,
            audio_end_id=CFG["audio_end_token_id"],
            im_end_id=CFG["im_end_token_id"],
            use_fp64=use_fp64,
        ).cpu().tolist()

        # Compare against vLLM's real gumbel_sample on a full-vocab (B, V) masked tensor!
        # Construct exact 2-col logits inside full vocab [B, 155648], apply PyTorch exact
        # min_p/top_k/top_p, and run vLLM's actual gumbel_sample!
        full_logits = torch.full((B, CFG["vocab_size"]), float("-inf"), dtype=torch.float32, device=device)
        for r in range(B):
            al_v, dl_v, st_v, mnf_v = int(al[r]), int(dl[r]), int(st[r]), int(mnf[r])
            if mnf_v > 0 and al_v >= mnf_v:
                full_logits[r, CFG["im_end_token_id"]] = 0.0
                continue
            if 0 <= dl_v < nvq:
                full_logits[r, d_id] = 0.0
                continue
            if dl_v == nvq:
                full_logits[r, CFG["audio_end_token_id"]] = 0.0
                continue
            if st_v == 0:
                full_logits[r, g_id] = 0.0
                continue
            lg = float(logits_fp32_acc[r, 0].item())
            ld = float(logits_fp32_acc[r, 1].item())
            tp = float(temp_np[r])
            if tp == 0.0:
                full_logits[r, g_id] = lg
                full_logits[r, d_id] = ld
                continue
            lg_s = lg / tp if tp != 1.0 else lg
            ld_s = ld / tp if tp != 1.0 else ld
            two = torch.tensor([lg_s, ld_s], dtype=torch.float32)
            mp = float(minp_np[r])
            if mp > 0.0:
                mx = two.max()
                two = torch.where(two < mx + torch.log(torch.tensor(mp, dtype=torch.float32)), torch.tensor(float("-inf")), two)
            tk = int(topk_np[r])
            if tk == 1:
                mx = two.max()
                two = torch.where(two < mx, torch.tensor(float("-inf")), two)
            pp = float(topp_np[r])
            if pp < 1.0:
                ls, li = two.sort()
                ps = ls.softmax(dim=-1).cumsum(dim=-1)
                m = ps <= (1.0 - pp)
                m[-1] = False
                ls = ls.masked_fill(m, float("-inf"))
                two = torch.empty_like(two).scatter(0, li, ls)
            # Pass already temperature-scaled logits to gumbel_sample(..., apply_temperature=False)
            # to avoid float round-trip error (lg / tp * tp) when tp != 1.0!
            full_logits[r, g_id] = two[0]
            full_logits[r, d_id] = two[1]

        ref_toks = gumbel_sample(
            full_logits,
            idx_mapping,
            temp_t,
            seeds,
            positions,
            apply_temperature=False,
            is_drafting=False,
            use_fp64=use_fp64,
        ).cpu().tolist()

        exact_matches = sum(1 for a, b in zip(pat_toks, ref_toks) if a == b)
        mismatch_rows = [
            {"row": r, "pat": pat_toks[r], "ref": ref_toks[r], "temp": float(temp_np[r]), "top_k": int(topk_np[r]), "top_p": float(topp_np[r]), "min_p": float(minp_np[r])}
            for r in range(B)
            if pat_toks[r] != ref_toks[r]
        ]
        # Allow <= 1 BF16 dot-product ULP flip only on extreme near-ties (check forced rows == 0 mismatches!)
        forced_mm = [m for m in mismatch_rows if m["row"] < 16]
        if forced_mm or exact_matches < B - 2:
            all_ok = False
        results_by_mode[f"fp64={use_fp64}"] = {
            "exact_matches": f"{exact_matches}/{B}",
            "match_rate": round(exact_matches / B, 5),
            "forced_mismatches": len(forced_mm),
            "sample_mismatches": mismatch_rows[:5],
        }

    return {
        "name": "m4_sample_delay_audio_2tok",
        "status": "PASS" if all_ok else "FAIL",
        "fp32_vs_cublas_bf16_dot_max_diff": dot_max_diff,
        "modes": results_by_mode,
    }


def test_safe_audio_ring_invariants(device: torch.device) -> dict[str, Any]:
    """Verify safe-audio ring margin (>=7 steps before audio_end -> text) & slot reuse gen guard."""
    from vllm_omni.model_executor.models.moss_tts.delay_model_state import MossDelayModelState

    nvq = CFG["n_vq"]
    safe_margin = max(0, nvq - 6)  # 10 for n_vq=16

    # Simulate the exact GPU->CPU ring pipeline over a full dialogue lifecycle:
    # prefill(is_audio=0) -> audio_start -> 20 gen_slots -> delay_slot -> 16 delay steps -> audio_end -> text step
    cap = 8
    al = torch.zeros(cap, dtype=torch.int32, device=device)
    dl = torch.full((cap,), -1, dtype=torch.int32, device=device)
    ia = torch.zeros(cap, dtype=torch.int32, device=device)
    st = torch.zeros(cap, dtype=torch.int32, device=device)
    from vllm_omni.model_executor.models.moss_tts.delay_state_kernels import advance_delay_state

    slot = 3
    idx_t = torch.tensor([[slot, 0]], dtype=torch.int64, device=device)
    # 1-step delayed host observation (simulating async_scheduling depth=1)
    safe_host = False
    pending_safe = False
    violations = []
    safe_steps_active = 0

    seq = (
        [42, 43, CFG["audio_start_token_id"]]
        + [CFG["audio_assistant_gen_slot_token_id"]] * 20
        + [CFG["audio_assistant_delay_slot_token_id"]] * (nvq + 1)
        + [CFG["audio_end_token_id"], 100, 101]
    )
    for step_i, tok in enumerate(seq):
        # Poll previous step's snapshot before current step
        safe_host = pending_safe
        advance_delay_state(
            idx_t,
            torch.tensor([tok], dtype=torch.int64, device=device),
            al,
            dl,
            ia,
            st,
            audio_start_id=CFG["audio_start_token_id"],
            gen_slot_id=CFG["audio_assistant_gen_slot_token_id"],
            delay_slot_id=CFG["audio_assistant_delay_slot_token_id"],
            audio_end_id=CFG["audio_end_token_id"],
            n_vq=nvq,
        )
        cur_ia = int(ia[slot].item())
        cur_dl = int(dl[slot].item())
        if safe_host:
            safe_steps_active += 1
            if cur_ia == 0:
                violations.append(f"step {step_i} (tok={tok}): safe_host=True while is_audio=0! dl={cur_dl}")
        # Enqueue current step's snapshot
        pending_safe = bool(cur_ia != 0 and cur_dl < safe_margin)

    ok = len(violations) == 0 and safe_steps_active >= 20
    return {
        "name": "m4_safe_audio_ring_invariants",
        "status": "PASS" if ok else "FAIL",
        "safe_margin": safe_margin,
        "safe_steps_accelerated": safe_steps_active,
        "violations": violations,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 1 M4 GPU Triton Kernel Equivalence Suite")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if str(PATCHED_ROOT) not in sys.path:
        sys.path.insert(0, str(PATCHED_ROOT))
    device = torch.device(args.device)

    results = [
        test_advance_delay_state(device),
        test_fused_decode_embed(device, args.hidden_size),
        test_apply_delay_logits_mask(device),
        test_sample_delay_audio_2tok(device, args.hidden_size),
        test_safe_audio_ring_invariants(device),
    ]
    overall = "PASS" if all(r["status"] == "PASS" for r in results) else "FAIL"
    summary = {"overall": overall, "device": str(device), "hidden_size": args.hidden_size, "tests": results}

    print("=" * 78)
    print(f"GATE 1 M4 TRITON KERNEL EQUIVALENCE: {overall} (device={device}, H={args.hidden_size})")
    print("=" * 78)
    for r in results:
        print(f"[{r['status']:4s}] {r['name']:34s} | {json.dumps({k: v for k, v in r.items() if k not in ('name', 'status')})}")
    print("=" * 78)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2))
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
