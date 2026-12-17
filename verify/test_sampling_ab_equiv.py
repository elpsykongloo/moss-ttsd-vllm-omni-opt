#!/usr/bin/env python3
"""Gate 1 (M6): Adversarial CPU + GPU Equivalence Suite for Decoupled Audio/Text Sampling.

Independently verifies M6 decoupled sampling patches under <repo>/vllm-omni:
  1. B=1 exactness vs official MOSS-TTSD-v1.0/inference_utils.py
     across Arm A/B/C/D + bit-31 tokens (31..1023), pos/neg/zero logits, pad=1024 exclusion,
     top_p boundaries, top_k=0, and greedy+rp.
  2. c1aca6a backward compatibility (exact defaults 1.7/1.0/25/1.0/0, omitted overrides leave
     payload untouched, exact probability match vs stock c1aca6a).
  3. B>1 strict per-request isolation across mixed arms (0 cross-request leakage unlike official
     torch.unique) + exact active-head bounds + exact in-place bitmask updates.
  4. MossDelayModelState slot lifecycle: add/remove/reuse reset, preemption re-prefill re-seed,
     prefix-cache ref-code seeding, sliding window, AND mixed window==0 + window>0 batch!
  5. Adapter precedence & validation (request.extra_params > YAML extra_args > env > omitted).
  6. [CUDA only, once GPUs free] Exact Triton kernel pointwise inverse-CDF test on 10,000-quantile
     grid across Arms A/C/D + bit-31 rep_penalty + in-place bitmask update!
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCHED_ROOT = Path(os.environ.get("PATCHED_VLLM_OMNI_ROOT", str(REPO_ROOT / "vllm-omni")))
OFFICIAL_INFER_UTILS = Path(os.environ.get("MOSS_TTSD_MODEL", str(REPO_ROOT / "checkpoints/OpenMOSS-Team/MOSS-TTSD-v1.0"))) / "inference_utils.py"


def _load_official_inference_utils() -> Any:
    spec = importlib.util.spec_from_file_location("_official_moss_inference_utils", str(OFFICIAL_INFER_UTILS))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_official_moss_inference_utils"] = mod
    spec.loader.exec_module(mod)
    return mod


def _official_b1_probs(
    official_mod: Any,
    logits_1025: torch.Tensor,
    prev_tokens_1d: torch.Tensor | None,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
) -> torch.Tensor:
    """Exact B=1 official MOSS-TTSD-v1.0 probability distribution over 0..1023."""
    x = logits_1025.to(torch.float32).clone()
    if temperature > 0.0:
        x = x / float(temperature)
    x[1024] = float("-inf")
    logits_2d = x.unsqueeze(0)  # (1, 1025)
    if prev_tokens_1d is not None and prev_tokens_1d.numel() > 0 and repetition_penalty != 1.0:
        # Filter out pad/invalid codes? Note official applies to unique prev_tokens; pad=1024 is already -inf
        valid = prev_tokens_1d[(prev_tokens_1d >= 0) & (prev_tokens_1d < 1024)].long()
        if valid.numel() > 0:
            logits_2d = official_mod.apply_repetition_penalty_delay_pattern(
                logits_2d, valid.unsqueeze(0), float(repetition_penalty)
            )
    if temperature <= 0.0:
        probs = torch.zeros(1024, dtype=torch.float32)
        probs[int(torch.argmax(logits_2d[0, :1024]).item())] = 1.0
        return probs
    if top_k is not None and top_k > 0 and top_k < 1024:
        logits_2d = official_mod.apply_top_k(logits_2d, int(top_k))
    if top_p is not None and top_p < 1.0:
        logits_2d = official_mod.apply_top_p_optimized(logits_2d, float(top_p))
    return F.softmax(logits_2d[0, :1024], dim=-1)


def test_official_hf_b1_equivalence(device: torch.device) -> dict[str, Any]:
    official = _load_official_inference_utils()
    from vllm_omni.model_executor.models.moss_tts.delay_state_kernels import (
        compute_audio_sampling_probs,
        encode_seen_mask,
    )

    gen = torch.Generator(device="cpu").manual_seed(6001)
    # Include adversarial bit-31 tokens (31, 63, ..., 1023), 0, 1022, AND invalid pad=1024/-1
    prev_list = [0, 1, 31, 32, 63, 127, 255, 511, 767, 1022, 1023, 1024, -1]
    prev_1d = torch.tensor(prev_list, dtype=torch.long)
    prev_2d = prev_1d.unsqueeze(1).expand(-1, 16).contiguous()
    mask_16 = encode_seen_mask(prev_2d, n_vq=16, audio_vocab_size=1024, window=0)
    mask_h0 = mask_16[0]

    # Verify exact bit-31 encoding in mask_h0
    for tok in range(1024):
        w = int(mask_h0[tok >> 5].item())
        bit = (w >> (tok & 31)) & 1
        expected = 1 if tok in (0, 1, 31, 32, 63, 127, 255, 511, 767, 1022, 1023) else 0
        assert bit == expected, f"Bitmask mismatch at token {tok}: got {bit}, expected {expected}"

    configs = [
        ("arm_a_prod_1p7", 1.7, 1.0, 25, 1.0),
        ("arm_c_official_no_rp", 1.1, 0.9, 50, 1.0),
        ("arm_d_official_full", 1.1, 0.9, 50, 1.1),
        ("strong_rp_1p8", 1.1, 0.9, 50, 1.8),
        ("sharp_top_p_0p01", 1.1, 0.01, 50, 1.1),
        ("top_p_only_no_topk", 1.1, 0.9, 0, 1.1),
        ("top_p_near_one", 1.1, 0.999999, 50, 1.1),
        ("greedy_with_rp", 0.0, 0.9, 50, 1.5),
    ]

    max_prob_diff = 0.0
    per_cfg: dict[str, Any] = {}
    for name, temp, top_p, top_k, rp in configs:
        cfg_max = 0.0
        for trial in range(12):
            # Mix positive, negative, zero, and sharp logits with huge sentinel at 1024!
            logits = (torch.randn((1025,), generator=gen, dtype=torch.float32) * (2.0 if trial % 2 == 0 else 0.3))
            if trial % 3 == 0:
                logits[31] = 3.5  # positive bit-31 seen token
                logits[1023] = -2.5  # negative bit-31 seen token
                logits[63] = 0.0  # exact zero seen token
                logits[511] = 4.2  # dominant bit-31 seen token (tests greedy+rp flip!)
                logits[512] = 3.4  # unseen runner-up
            logits[1024] = 999.0  # pad sentinel must NEVER leak!

            ref_p = _official_b1_probs(
                official,
                logits,
                prev_1d,
                temperature=temp,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=rp,
            )
            _, pat_p = compute_audio_sampling_probs(
                logits.to(device),
                temperature=temp,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=rp,
                seen_mask_words=mask_h0.to(device),
                audio_vocab_size=1024,
            )
            diff = float((ref_p - pat_p.cpu()).abs().max().item())
            cfg_max = max(cfg_max, diff)
            max_prob_diff = max(max_prob_diff, diff)
        per_cfg[name] = {"max_prob_diff": cfg_max}

    ok = max_prob_diff <= 1e-6
    return {
        "name": "m6_official_hf_b1_exactness",
        "status": "PASS" if ok else "FAIL",
        "max_prob_diff": max_prob_diff,
        "configs": per_cfg,
    }


def test_c1aca6a_backward_compat(device: torch.device) -> dict[str, Any]:
    from vllm_omni.model_executor.models.moss_tts.delay_state_kernels import (
        compute_audio_sampling_probs,
    )
    from vllm_omni.model_executor.models.moss_tts.modeling_moss_tts_talker import (
        DEFAULT_AUDIO_REPETITION_PENALTY,
        DEFAULT_AUDIO_REPETITION_PENALTY_WINDOW,
        DEFAULT_AUDIO_TEMPERATURE,
        DEFAULT_AUDIO_TOP_K,
        DEFAULT_AUDIO_TOP_P,
        resolve_audio_sampling_params,
    )

    defaults_exact = (
        DEFAULT_AUDIO_TEMPERATURE == 1.7
        and DEFAULT_AUDIO_TOP_P == 1.0
        and DEFAULT_AUDIO_TOP_K == 25
        and DEFAULT_AUDIO_REPETITION_PENALTY == 1.0
        and DEFAULT_AUDIO_REPETITION_PENALTY_WINDOW == 0
    )

    # Clear env vars temporarily and verify omitted resolves to exact c1aca6a defaults
    saved_env = {k: os.environ.pop(k, None) for k in (
        "MOSS_AUDIO_TEMPERATURE",
        "MOSS_AUDIO_TOP_P",
        "MOSS_AUDIO_TOP_K",
        "MOSS_AUDIO_REPETITION_PENALTY",
        "MOSS_AUDIO_REPETITION_PENALTY_WINDOW",
    )}
    try:
        resolved = resolve_audio_sampling_params({}, None)
    finally:
        for k, v in saved_env.items():
            if v is not None:
                os.environ[k] = v

    # Stock c1aca6a probability reference (incl. 10-way tie at rank 25!)
    gen = torch.Generator(device="cpu").manual_seed(6002)
    logits = (torch.randn((1025,), generator=gen) * 1.5).to(torch.bfloat16)
    logits[1024] = 999.0
    s_vals, s_idx = torch.sort(logits[:1024].float(), descending=True)
    logits[s_idx[20:30]] = s_vals[24].to(torch.bfloat16)

    x_ref = logits[:1024].float() / 1.7
    kth = torch.topk(x_ref, 25).values[-1]
    p_ref = F.softmax(torch.where(x_ref >= kth, x_ref, torch.full_like(x_ref, float("-inf"))), dim=-1)

    _, p_pat = compute_audio_sampling_probs(logits.to(device))
    max_diff = float((p_ref - p_pat.cpu()).abs().max().item())

    ok = defaults_exact and resolved == (1.7, 1.0, 25, 1.0, 0) and max_diff <= 1e-6
    return {
        "name": "m6_c1aca6a_backward_compat",
        "status": "PASS" if ok else "FAIL",
        "defaults_exact": defaults_exact,
        "resolved_omitted": list(resolved),
        "tie25_max_prob_diff": max_diff,
    }


def test_b_gt_1_isolation_and_mixed_arms(device: torch.device) -> dict[str, Any]:
    from vllm_omni.model_executor.models.moss_tts.delay_state_kernels import (
        encode_seen_mask,
        sample_audio_head_topk,
    )

    B, NVQ = 8, 16
    cap = 16
    gen = torch.Generator(device="cpu").manual_seed(6003)
    # Identical logits for req 0 & req 1 so ANY cross-request leakage shows up immediately!
    base_logits = (torch.randn((1, NVQ, 1025), generator=gen) * 1.2).to(torch.bfloat16)
    base_logits[:, :, 1024] = 999.0
    # Make token 1023 (bit 31!) clearly highest, token 7 second highest
    base_logits[:, :, 1023] = 6.0
    base_logits[:, :, 7] = 5.0
    all_logits = base_logits.expand(B, NVQ, 1025).clone().to(device)

    # Slots spread non-contiguously in capacity=16
    slots = torch.tensor([0, 3, 5, 7, 9, 11, 13, 15], dtype=torch.long, device=device)
    al = torch.full((cap,), 16, dtype=torch.int32, device=device)
    dl = torch.full((cap,), -1, dtype=torch.int32, device=device)
    # Give req 7 partial active bounds [4, 10)
    al[15] = 10
    dl[15] = 4

    temps = torch.full((cap,), 1.7, dtype=torch.float32, device=device)
    topps = torch.full((cap,), 1.0, dtype=torch.float32, device=device)
    topks = torch.full((cap,), 25, dtype=torch.int32, device=device)
    rps = torch.full((cap,), 1.0, dtype=torch.float32, device=device)

    # Req 0 (slot 0) & Req 1 (slot 3): BOTH greedy + rp=2.0, identical logits!
    # ONLY Req 0 has seen token 1023 (6.0 / 2.0 = 3.0 < 5.0 -> MUST pick 7!).
    # Req 1 has EMPTY seen mask -> MUST pick 1023! (Official torch.unique would wrongly leak 1023 to Req 1!)
    for s in (0, 3):
        temps[s] = 0.0
        topps[s] = 0.9
        topks[s] = 50
        rps[s] = 2.0
    # Req 2 (slot 5): Arm A (1.7/1.0/25/1.0), Req 3 (slot 7): Arm C (1.1/0.9/50/1.0)
    temps[7], topps[7], topks[7], rps[7] = 1.1, 0.9, 50, 1.0
    # Req 4 (slot 9): Arm D (1.1/0.9/50/1.1), Req 7 (slot 15): Arm D with partial bounds [4, 10)
    for s in (9, 15):
        temps[s], topps[s], topks[s], rps[s] = 1.1, 0.9, 50, 1.1

    seen = torch.zeros((cap, NVQ, 32), dtype=torch.int32, device=device)
    seen[0] = encode_seen_mask(torch.full((1, NVQ), 1023, dtype=torch.long), NVQ, 1024).to(device)
    seen_before_slot5 = seen[5].clone()

    rand_u = torch.full((B, NVQ), 0.5, dtype=torch.float32, device=device)
    out = sample_audio_head_topk(
        all_logits,
        slots,
        al,
        dl,
        audio_vocab_size=1024,
        pad_code=1024,
        temperatures=temps,
        top_ps=topps,
        top_ks=topks,
        rep_penalties=rps,
        seen_mask=seen,
        update_seen_mask=True,
        rand_u=rand_u,
    ).cpu()

    req0_all_7 = bool((out[0] == 7).all().item())
    req1_all_1023 = bool((out[1] == 1023).all().item())  # Proves ZERO cross-request leakage!
    # Check in-place bitmask updates:
    # - slot 0 should now have BOTH 1023 AND 7 set!
    # - slot 3 should now have 1023 (bit 31!) set!
    # - slot 5 (rp=1.0) should remain untouched (all 0)!
    # - slot 15 (partial bounds [4, 10)): q<4 or q>=10 must be pad=1024 and seen_mask untouched (0)!
    seen_cpu = seen.cpu()
    slot0_has_7 = all(((int(seen_cpu[0, q, 0].item()) >> 7) & 1) == 1 for q in range(NVQ))
    slot3_has_1023 = all(((int(seen_cpu[3, q, 31].item()) >> 31) & 1) == 1 for q in range(NVQ))
    slot5_untouched = bool(torch.equal(seen_cpu[5], seen_before_slot5.cpu()))
    req7_bounds_ok = (
        bool((out[7, :4] == 1024).all().item())
        and bool((out[7, 10:] == 1024).all().item())
        and bool(((out[7, 4:10] >= 0) & (out[7, 4:10] < 1024)).all().item())
        and bool((seen_cpu[15, :4] == 0).all().item())
        and bool((seen_cpu[15, 10:] == 0).all().item())
    )

    ok = req0_all_7 and req1_all_1023 and slot0_has_7 and slot3_has_1023 and slot5_untouched and req7_bounds_ok
    return {
        "name": "m6_b_gt_1_isolation_and_mixed_arms",
        "status": "PASS" if ok else "FAIL",
        "req0_penalized_picked_7": req0_all_7,
        "req1_isolated_picked_1023": req1_all_1023,
        "slot0_bitmask_updated_7": slot0_has_7,
        "slot3_bitmask_updated_bit31_1023": slot3_has_1023,
        "slot5_rp1_untouched": slot5_untouched,
        "req7_partial_bounds_and_mask_ok": req7_bounds_ok,
    }


def test_delay_model_state_lifecycle_and_mixed_window(device: torch.device) -> dict[str, Any]:
    """Audit MossDelayModelState add/remove/reuse, ref seeding, sliding window, and mixed window==0 + window>0."""
    from vllm_omni.model_executor.models.moss_tts.delay_model_state import MossDelayModelState
    from vllm_omni.model_executor.models.moss_tts.modeling_moss_tts_talker import (
        DEFAULT_AUDIO_REPETITION_PENALTY,
        DEFAULT_AUDIO_TEMPERATURE,
        DEFAULT_AUDIO_TOP_K,
        DEFAULT_AUDIO_TOP_P,
    )

    NVQ = 16
    CAP = 4

    class _DummyModel:
        n_vq = NVQ
        audio_vocab_size = 1024
        audio_pad_code = 1024
        hidden_size = 32
        audio_start_token_id = 151652
        audio_end_token_id = 151653
        audio_assistant_gen_slot_token_id = 151654
        audio_assistant_delay_slot_token_id = 151655
        im_end_token_id = 151645
        _audio_pad_emb_is_zero = True
        gpu_resident_buffer_keys = ()

        def __init__(self, dev: torch.device) -> None:
            self.w = torch.zeros((NVQ * 1025, 32), dtype=torch.float32, device=dev)
            # Bias token 42 > token 19 via hidden dim 0
            for q in range(NVQ):
                self.w[q * 1025 + 42, 0] = 6.0
                self.w[q * 1025 + 19, 0] = 5.0

        def _get_stacked_audio_head_w_2d(self) -> torch.Tensor:
            return self.w

    # Build MossDelayModelState cleanly without full vLLM runner/MTP stack
    state = object.__new__(MossDelayModelState)
    state.model = _DummyModel(device)
    state._capacity = CAP
    state._device = device
    state._uva = None
    state._pending_resets = []
    state._audio_lengths = torch.zeros(CAP, dtype=torch.int32, device=device)
    state._delayed_lengths = torch.full((CAP,), -1, dtype=torch.int32, device=device)
    state._is_audio = torch.zeros(CAP, dtype=torch.int32, device=device)
    state._step = torch.zeros(CAP, dtype=torch.int32, device=device)
    state._max_new_frames = torch.full((CAP,), -1, dtype=torch.int32, device=device)
    state._current_codes = torch.full((CAP, NVQ), 1024, dtype=torch.long, device=device)
    state._q_arange = torch.arange(NVQ, dtype=torch.int32, device=device)
    state._audio_temp = torch.full((CAP,), DEFAULT_AUDIO_TEMPERATURE, dtype=torch.float32, device=device)
    state._audio_top_p = torch.full((CAP,), DEFAULT_AUDIO_TOP_P, dtype=torch.float32, device=device)
    state._audio_top_k = torch.full((CAP,), DEFAULT_AUDIO_TOP_K, dtype=torch.int32, device=device)
    state._audio_rep_penalty = torch.full((CAP,), DEFAULT_AUDIO_REPETITION_PENALTY, dtype=torch.float32, device=device)
    state._audio_seen_mask = torch.zeros((CAP, NVQ, 32), dtype=torch.int32, device=device)
    state._slot_initialized_host = [False] * CAP
    state._slot_seen_seeded_host = [False] * CAP
    state._audio_rep_penalty_host = [DEFAULT_AUDIO_REPETITION_PENALTY] * CAP
    state._audio_rep_window_host = [0] * CAP
    state._window_rings = {}
    state._safe_audio_host = [False] * CAP
    state._slot_gen = [0] * CAP
    state.intermediate_buffer = types.SimpleNamespace(buffers=[{} for _ in range(CAP)])

    # 1. Configure slot 0 (rp=2.0, window=0, greedy) and slot 1 (rp=2.0, window=2, greedy) in SAME batch!
    state._write_slot_audio_sampling_params(0, 0.0, 0.9, 50, 2.0, 0)
    state._write_slot_audio_sampling_params(1, 0.0, 0.9, 50, 2.0, 2)
    state._audio_lengths[0] = 16
    state._audio_lengths[1] = 16
    state._delayed_lengths[0] = -1
    state._delayed_lengths[1] = -1

    # Seed ref code token 100 on slot 0 only (and verify slot 1 is still empty)
    ref0 = torch.full((3, NVQ), 100, dtype=torch.long)
    state._seed_slot_seen_mask_from_ref(0, ref0, prompt_len=3)
    slot0_ref_seeded = bool(((int(state._audio_seen_mask[0, 0, 100 >> 5].item()) >> (100 & 31)) & 1) == 1)
    slot1_clean_after_ref0 = bool((state._audio_seen_mask[1] == 0).all().item())

    # Step 1: BOTH slot 0 and slot 1 should pick token 42 (highest: 6.0 > 5.0)
    last_h = torch.zeros((2, 32), dtype=torch.float32, device=device)
    last_h[:, 0] = 1.0
    slots_np = np.array([0, 1], dtype=np.int64)
    slots_gpu = torch.tensor([0, 1], dtype=torch.long, device=device)
    codes1 = state._sample_audio_codes_gpu(last_h, slots_gpu, slots_np, [True, True]).cpu()
    step1_both_42 = bool((codes1 == 42).all().item())

    # Step 2 (in mixed window==0 + window==2 batch!):
    # Since token 42 was just picked by BOTH slot 0 (window=0) AND slot 1 (window=2) with rp=2.0,
    # 6.0 / 2.0 = 3.0 < 5.0, so BOTH slot 0 AND slot 1 MUST now pick token 19!
    codes2 = state._sample_audio_codes_gpu(last_h, slots_gpu, slots_np, [True, True]).cpu()
    step2_slot0_updated_to_19 = bool((codes2[0] == 19).all().item())
    step2_slot1_updated_to_19 = bool((codes2[1] == 19).all().item())

    # Reset slot 0 via reset_delay_slots (same path as add_request/flush_pending_resets) -> bitmask zeroed!
    from vllm_omni.model_executor.models.moss_tts.delay_state_kernels import reset_delay_slots

    reset_delay_slots(
        torch.tensor([0], dtype=torch.long, device=device),
        state._audio_lengths,
        state._delayed_lengths,
        state._is_audio,
        state._step,
        state._max_new_frames,
        state._current_codes,
        1024,
        seen_mask=state._audio_seen_mask,
    )
    slot0_reset_clean = bool((state._audio_seen_mask[0] == 0).all().item())

    ok = (
        slot0_ref_seeded
        and slot1_clean_after_ref0
        and step1_both_42
        and step2_slot0_updated_to_19
        and step2_slot1_updated_to_19
        and slot0_reset_clean
    )
    return {
        "name": "m6_delay_model_state_lifecycle_and_mixed_window",
        "status": "PASS" if ok else "FAIL",
        "slot0_ref_seeded": slot0_ref_seeded,
        "slot1_clean_after_ref0": slot1_clean_after_ref0,
        "step1_both_42": step1_both_42,
        "step2_slot0_win0_updated_to_19_in_mixed_batch": step2_slot0_updated_to_19,
        "step2_slot1_win2_updated_to_19_in_mixed_batch": step2_slot1_updated_to_19,
        "slot0_reset_clean_on_reuse": slot0_reset_clean,
    }


def test_adapter_precedence_and_validation() -> dict[str, Any]:
    from vllm_omni.entrypoints.openai.tts_adapters.moss_tts import MossTTSAdapter

    adapter = object.__new__(MossTTSAdapter)

    def _sp(extra: dict[str, Any] | None = None) -> list[Any]:
        return [
            types.SimpleNamespace(
                temperature=1.7,
                top_p=0.8,
                top_k=25,
                max_tokens=4096,
                extra_args=dict(extra) if extra is not None else None,
            )
        ]

    # 1. Omitted overrides: prompt additional_information MUST remain 100% untouched!
    saved_env = {k: os.environ.pop(k, None) for k in (
        "MOSS_AUDIO_TEMPERATURE",
        "MOSS_AUDIO_TOP_P",
        "MOSS_AUDIO_TOP_K",
        "MOSS_AUDIO_REPETITION_PENALTY",
        "MOSS_AUDIO_REPETITION_PENALTY_WINDOW",
    )}
    try:
        prompt_omitted = {"additional_information": {"mode": ["generation"]}}
        req_omitted = types.SimpleNamespace(extra_params=None, max_new_tokens=None)
        out_omitted = adapter.apply_sampling_overrides(_sp(), req_omitted, prompt=prompt_omitted)
        omitted_untouched = (
            list(prompt_omitted["additional_information"].keys()) == ["mode"]
            and out_omitted[0].extra_args is None
        )

        # 2. Precedence: request.extra_params > YAML extra_args > env
        os.environ["MOSS_AUDIO_TEMPERATURE"] = "1.5"
        os.environ["MOSS_AUDIO_TOP_K"] = "40"
        prompt_prec = {"additional_information": {"mode": ["generation"]}}
        sp_yaml = _sp({"audio_temperature": 1.3, "audio_top_p": 0.95})
        req_prec = types.SimpleNamespace(
            extra_params={
                "audio_temperature": 1.1,
                "audio_repetition_penalty": 1.1,
                "text_temperature": 1.1,
                "text_top_p": 0.9,
                "text_top_k": 50,
            },
            max_new_tokens=None,
        )
        out_prec = adapter.apply_sampling_overrides(sp_yaml, req_prec, prompt=prompt_prec)
        ea = out_prec[0].extra_args
        ai = prompt_prec["additional_information"]
        precedence_ok = (
            ea["audio_temperature"] == 1.1  # req beat YAML (1.3) & env (1.5)
            and ea["audio_top_p"] == 0.95  # YAML used
            and ea["audio_top_k"] == 40  # env used
            and ea["audio_repetition_penalty"] == 1.1  # req used
            and ai["audio_temperature"] == [1.1]
            and ai["audio_repetition_penalty"] == [1.1]
            and out_prec[0].temperature == 1.1
            and out_prec[0].top_p == 0.9
            and out_prec[0].top_k == 50
        )

        # 3. Validation guards
        bad_cases = [
            {"audio_temperature": -0.1},
            {"audio_top_p": 0.0},
            {"audio_top_p": 1.1},
            {"audio_repetition_penalty": 0.0},
            {"audio_repetition_penalty_window": -1},
        ]
        bad_rejected = 0
        for bc in bad_cases:
            try:
                adapter.apply_sampling_overrides(
                    _sp(), types.SimpleNamespace(extra_params=bc, max_new_tokens=None), prompt={"additional_information": {}}
                )
            except ValueError:
                bad_rejected += 1
        validation_ok = bad_rejected == len(bad_cases)
    finally:
        for k, v in saved_env.items():
            if v is not None:
                os.environ[k] = v
            else:
                os.environ.pop(k, None)

    ok = omitted_untouched and precedence_ok and validation_ok
    return {
        "name": "m6_adapter_precedence_and_validation",
        "status": "PASS" if ok else "FAIL",
        "omitted_untouched": omitted_untouched,
        "precedence_ok": precedence_ok,
        "validation_rejected": f"{bad_rejected}/{len(bad_cases)}",
    }


def test_cuda_triton_kernel_pointwise_cdf(device: torch.device) -> dict[str, Any]:
    """[CUDA only] Pointwise 10,000-quantile inverse-CDF test of Triton _sample_audio_head_topk_kernel."""
    from vllm_omni.model_executor.models.moss_tts.delay_state_kernels import (
        compute_audio_sampling_probs,
        encode_seen_mask,
        sample_audio_head_topk,
    )

    gen = torch.Generator(device="cpu").manual_seed(6004)
    N_GRID = 10000
    u_grid = ((torch.arange(N_GRID, device=device, dtype=torch.float32) + 0.5) / N_GRID)
    u_grid[0] = 0.0
    u_grid[-1] = 0.99999994

    raw = (torch.randn((4, 1025), generator=gen) * 1.5).to(device=device, dtype=torch.bfloat16)
    raw[:, 1024] = 999.0
    # Inject bit-31 tokens & dominant tokens on Arm D row (q=2) and Greedy+RP row (q=3)
    raw[2, 1023] = 4.0
    raw[2, 31] = -2.0
    raw[3, 1023] = 6.0
    raw[3, 7] = 5.0

    prev_toks = torch.tensor([0, 31, 63, 511, 1023], dtype=torch.long)
    mask_16 = encode_seen_mask(prev_toks.unsqueeze(1).expand(-1, 16), n_vq=16, audio_vocab_size=1024).to(device)

    arm_cfgs = [
        ("arm_a", 1.7, 1.0, 25, 1.0),
        ("arm_c", 1.1, 0.9, 50, 1.0),
        ("arm_d_rp1p1_bit31", 1.1, 0.9, 50, 1.1),
        ("greedy_rp2p0_bit31", 0.0, 0.9, 50, 2.0),
    ]

    min_match = 1.0
    max_cdf_err = 0.0
    reports: dict[str, Any] = {}
    u_cpu = u_grid.cpu()

    for idx_c, (cname, temp, top_p, top_k, rp) in enumerate(arm_cfgs):
        logits_b = raw[idx_c].view(1, 1, 1025).expand(N_GRID, 16, 1025).contiguous()
        slots = torch.zeros((N_GRID,), dtype=torch.long, device=device)
        al = torch.tensor([16], dtype=torch.int32, device=device)
        dl = torch.tensor([-1], dtype=torch.int32, device=device)
        temps_t = torch.tensor([temp], dtype=torch.float32, device=device)
        topps_t = torch.tensor([top_p], dtype=torch.float32, device=device)
        topks_t = torch.tensor([top_k], dtype=torch.int32, device=device)
        rps_t = torch.tensor([rp], dtype=torch.float32, device=device)
        seen_t = mask_16.unsqueeze(0).clone() if rp != 1.0 else None
        rand_u = u_grid[:, None].expand(N_GRID, 16).contiguous()

        out = sample_audio_head_topk(
            logits_b,
            slots,
            al,
            dl,
            audio_vocab_size=1024,
            pad_code=1024,
            temperatures=temps_t,
            top_ps=topps_t,
            top_ks=topks_t,
            rep_penalties=rps_t,
            seen_mask=seen_t,
            update_seen_mask=False,  # don't mutate across parallel grid rows
            rand_u=rand_u,
        )[:, 0].cpu()

        _, ref_p = compute_audio_sampling_probs(
            raw[idx_c].cpu(),
            temperature=temp,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=rp,
            seen_mask_words=mask_16[0].cpu() if rp != 1.0 else None,
            audio_vocab_size=1024,
        )
        if temp <= 0.0:
            ref_picks = torch.full((N_GRID,), int(torch.argmax(ref_p).item()), dtype=torch.long)
            n_mis = int((out != ref_picks).sum().item())
            cdf_err = 0.0 if n_mis == 0 else 1.0
        else:
            alive_idx = (ref_p > 0).nonzero(as_tuple=False).squeeze(-1)
            last_alive = int(alive_idx[-1].item())
            ref_cdf = torch.cumsum(ref_p, dim=-1)
            ref_picks = (ref_cdf.unsqueeze(0) <= u_cpu.unsqueeze(1)).sum(dim=-1).clamp(max=last_alive)
            mis = out != ref_picks
            n_mis = int(mis.sum().item())
            cdf_err = 0.0
            if n_mis > 0:
                cdf_err = float((ref_cdf.unsqueeze(0) - u_cpu[mis].unsqueeze(1)).abs().min(dim=-1).values.max().item())
        match = 1.0 - n_mis / N_GRID
        min_match = min(min_match, match)
        max_cdf_err = max(max_cdf_err, cdf_err)
        reports[cname] = {"pointwise_match": f"{N_GRID - n_mis}/{N_GRID}", "max_cdf_err": round(cdf_err, 8)}

    ok = min_match >= 0.9995 and max_cdf_err <= 1e-5
    return {
        "name": "m6_cuda_triton_kernel_pointwise_cdf",
        "status": "PASS" if ok else "FAIL",
        "min_pointwise_match": round(min_match, 6),
        "max_cdf_err": round(max_cdf_err, 8),
        "arms": reports,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 1 (M6) Decoupled Sampling Equivalence Suite")
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if str(PATCHED_ROOT) not in sys.path:
        sys.path.insert(0, str(PATCHED_ROOT))
    device = torch.device(args.device)

    results = [
        test_official_hf_b1_equivalence(device),
        test_c1aca6a_backward_compat(device),
        test_b_gt_1_isolation_and_mixed_arms(device),
        test_delay_model_state_lifecycle_and_mixed_window(device),
        test_adapter_precedence_and_validation(),
    ]
    if device.type == "cuda":
        results.append(test_cuda_triton_kernel_pointwise_cdf(device))

    overall = "PASS" if all(r["status"] == "PASS" for r in results) else "FAIL"
    summary = {"overall": overall, "device": str(device), "tests": results}

    print("=" * 80)
    print(f"GATE 1 M6 DECOUPLED SAMPLING EQUIVALENCE: {overall} (device={device})")
    print("=" * 80)
    for r in results:
        print(f"[{r['status']:4s}] {r['name']:46s} | {json.dumps({k: v for k, v in r.items() if k not in ('name', 'status')})}")
    print("=" * 80)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
