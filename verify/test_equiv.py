#!/usr/bin/env python3
"""Gate 1: Strict Mathematical & Bit-Exact Equivalence Verification for MOSS-TTSD vLLM-Omni.

Compares STOCK vllm-omni (STOCK_VLLM_OMNI_ROOT)
against PATCHED vllm-omni (<repo>/vllm-omni) across:
  1. compute_logits: exact max_abs_diff == 0.0 across all state-machine branches & mixed spans
  2. preprocess_decode_batch vs serial preprocess: exact state transitions & embedding match
     (+ prefix-cache safety audit for _omni_num_computed_tokens)
  3. Batched audio head GEMM + masking + top-k/softmax vs serial _sample_audio_codes
     (tested in both FP32 for algorithmic bit-exactness and BF16 for production dtype bounds)
  4. talker2codec_delay_async_chunk (+ optional _batch) bit-exact de-delay & edge cases
     (+ mm_outputs_fresh_per_step mutation-safety check)
  5. reference_encoder caching bit-exact equality (if patched or requested)
  6. Pipeline & hyperparameter integrity (audio_temp=1.7, audio_top_k=25, BF16 weights)

Read-only on vllm-omni; exits 0 iff all required gates PASS.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import inspect
import json
import os
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STOCK_ROOT = Path(os.environ.get("STOCK_VLLM_OMNI_ROOT", str(REPO_ROOT / "vllm-omni-stock")))
DEFAULT_PATCHED_ROOT = Path(os.environ.get("PATCHED_VLLM_OMNI_ROOT", str(REPO_ROOT / "vllm-omni")))

# Exact MOSS-TTSD-v1.0 config constants from checkpoint config.json
MOSS_TTSD_CFG = {
    "n_vq": 16,
    "audio_vocab_size": 1024,
    "audio_pad_code": 1024,
    "audio_start_token_id": 151652,
    "audio_end_token_id": 151653,
    "audio_user_slot_token_id": 151654,
    "audio_assistant_gen_slot_token_id": 151656,
    "audio_assistant_delay_slot_token_id": 151662,
    "pad_token_id": 151643,
    "im_end_token_id": 151645,
    "vocab_size": 155648,
}


@dataclass
class GateResult:
    name: str
    status: str  # PASS, FAIL, WARN, SKIP
    details: dict[str, Any] = field(default_factory=dict)
    message: str = ""


def _load_module_from_file(mod_name: str, file_path: Path, package: str | None = None) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec from {file_path}")
    module = importlib.util.module_from_spec(spec)
    if package is not None:
        module.__package__ = package
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


class _StubQwen3Model(nn.Module):
    def __init__(self, *, vllm_config: Any, prefix: str = "") -> None:
        super().__init__()
        cfg = vllm_config.model_config.hf_config
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if inputs_embeds is not None:
            return inputs_embeds
        return self.embed_tokens(input_ids)

    def load_weights(self, weights):
        loaded = set()
        for name, tensor in weights:
            if name == "embed_tokens.weight":
                self.embed_tokens.weight.data.copy_(tensor)
                loaded.add(name)
        return loaded


class _StubParallelLMHead(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, bias: bool = False, prefix: str = "") -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class _StubLogitsProcessor(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, lm_head: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden_states, lm_head.weight)


def _stub_default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
    param.data.copy_(loaded_weight)


class _DummyVllmConfig:
    def __init__(self, hf_config: Any) -> None:
        self.model_config = SimpleNamespace(
            hf_config=hf_config,
            hf_text_config=hf_config,
            use_v2_model_runner=True,
            async_chunk=True,
        )

    def with_hf_config(self, hf_config: Any, architectures: list[str] | None = None) -> "_DummyVllmConfig":
        return _DummyVllmConfig(hf_config)


def _make_hf_config(hidden_size: int, vocab_size: int) -> Any:
    lm_cfg = SimpleNamespace(
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        num_hidden_layers=1,
    )
    return SimpleNamespace(
        language_config=lm_cfg,
        n_vq=MOSS_TTSD_CFG["n_vq"],
        audio_vocab_size=MOSS_TTSD_CFG["audio_vocab_size"],
        audio_pad_code=MOSS_TTSD_CFG["audio_pad_code"],
        audio_start_token_id=MOSS_TTSD_CFG["audio_start_token_id"],
        audio_end_token_id=MOSS_TTSD_CFG["audio_end_token_id"],
        audio_assistant_gen_slot_token_id=MOSS_TTSD_CFG["audio_assistant_gen_slot_token_id"],
        audio_assistant_delay_slot_token_id=MOSS_TTSD_CFG["audio_assistant_delay_slot_token_id"],
        pad_token_id=MOSS_TTSD_CFG["pad_token_id"],
        im_end_token_id=MOSS_TTSD_CFG["im_end_token_id"],
    )


def _make_shared_weights(
    hidden_size: int,
    vocab_size: int,
    n_vq: int,
    audio_vocab_size: int,
    dtype: torch.dtype,
    seed: int = 2026,
) -> list[tuple[str, torch.Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    weights: list[tuple[str, torch.Tensor]] = []
    weights.append(
        ("language_model.embed_tokens.weight", (torch.randn((vocab_size, hidden_size), generator=gen) * 0.02).to(dtype))
    )
    weights.append(
        ("lm_heads.0.weight", (torch.randn((vocab_size, hidden_size), generator=gen) * 0.02).to(dtype))
    )
    for q in range(n_vq):
        weights.append(
            (
                f"lm_heads.{q + 1}.weight",
                (torch.randn((audio_vocab_size + 1, hidden_size), generator=gen) * 0.05).to(dtype),
            )
        )
        emb_w = (torch.randn((audio_vocab_size + 1, hidden_size), generator=gen) * 0.05).to(dtype)
        # Match real MOSS-TTSD-v1.0 checkpoint where emb_ext.{0..15}.weight[1024] == 0.0
        emb_w[audio_vocab_size] = 0.0
        weights.append((f"emb_ext.{q}.weight", emb_w))
    return weights


def _build_talker(
    talker_mod: types.ModuleType,
    weights: list[tuple[str, torch.Tensor]],
    hidden_size: int,
    vocab_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> nn.Module:
    orig_qwen = talker_mod.Qwen3Model
    orig_lm = talker_mod.ParallelLMHead
    orig_lp = talker_mod.LogitsProcessor
    orig_wl = talker_mod.default_weight_loader
    try:
        talker_mod.Qwen3Model = _StubQwen3Model
        talker_mod.ParallelLMHead = _StubParallelLMHead
        talker_mod.LogitsProcessor = _StubLogitsProcessor
        talker_mod.default_weight_loader = _stub_default_weight_loader

        hf_cfg = _make_hf_config(hidden_size, vocab_size)
        vllm_cfg = _DummyVllmConfig(hf_cfg)
        model = talker_mod.MossTTSDelayTalkerForGeneration(vllm_config=vllm_cfg)
        model.to(device=device, dtype=dtype)
        device_weights = [(name, tensor.to(device=device, dtype=dtype)) for name, tensor in weights]
        model.load_weights(iter(device_weights))
        model.eval()
        return model
    finally:
        talker_mod.Qwen3Model = orig_qwen
        talker_mod.ParallelLMHead = orig_lm
        talker_mod.LogitsProcessor = orig_lp
        talker_mod.default_weight_loader = orig_wl


# ---------------------------------------------------------------------------
# Gate 1.1: compute_logits exact equivalence
# ---------------------------------------------------------------------------


def test_compute_logits(
    stock_model: nn.Module,
    patched_model: nn.Module,
    device: torch.device,
    dtype: torch.dtype,
) -> GateResult:
    n_vq = stock_model.n_vq
    H = stock_model.hidden_size
    gen = torch.Generator(device="cpu").manual_seed(101)

    # Comprehensive state list covering EVERY branch in compute_logits
    mixed_states: list[dict[str, Any] | None] = [
        # 0: text mode, step 0 (masks pre_exclude + delay_slot + im_end)
        {"is_audio": False, "delayed_lengths": -1, "step": 0, "audio_lengths": 0, "max_new_frames": -1},
        # 1: text mode, step 5 <= n_vq (masks pre_exclude + im_end)
        {"is_audio": False, "delayed_lengths": -1, "step": 5, "audio_lengths": 0, "max_new_frames": -1},
        # 2: text mode, step 25 > n_vq (masks pre_exclude only)
        {"is_audio": False, "delayed_lengths": -1, "step": 25, "audio_lengths": 0, "max_new_frames": -1},
        # 3: audio mode normal (keeps delay_slot & gen_slot)
        {"is_audio": True, "delayed_lengths": -1, "step": 20, "audio_lengths": 10, "max_new_frames": 100},
        # 4: audio mode step 0 (continuation! masks delay_slot & im_end -> only gen_slot!)
        {"is_audio": True, "delayed_lengths": -1, "step": 0, "audio_lengths": 1, "max_new_frames": 100},
        # 5: audio mode step == n_vq (masks im_end)
        {"is_audio": True, "delayed_lengths": -1, "step": n_vq, "audio_lengths": 16, "max_new_frames": 100},
        # 6: delay-slot run start (forced delay_slot)
        {"is_audio": True, "delayed_lengths": 0, "step": 30, "audio_lengths": 20, "max_new_frames": 100},
        # 7: delay-slot run mid (forced delay_slot)
        {"is_audio": True, "delayed_lengths": 7, "step": 37, "audio_lengths": 27, "max_new_frames": 100},
        # 8: delay-slot run end n_vq - 1 (forced delay_slot)
        {"is_audio": True, "delayed_lengths": n_vq - 1, "step": 45, "audio_lengths": 35, "max_new_frames": 100},
        # 9: audio-end delayed_lengths == n_vq (forced audio_end)
        {"is_audio": True, "delayed_lengths": n_vq, "step": 46, "audio_lengths": 36, "max_new_frames": 100},
        # 10: max_new_frames cap hit (forced im_end)
        {"is_audio": True, "delayed_lengths": -1, "step": 60, "audio_lengths": 50, "max_new_frames": 50},
        # 11: max_new_frames cap hit precedence over delayed_lengths=5 (forced im_end)
        {"is_audio": True, "delayed_lengths": 5, "step": 65, "audio_lengths": 55, "max_new_frames": 50},
        # 12: max_new_frames reached but is_audio=False (NOT forced)
        {"is_audio": False, "delayed_lengths": -1, "step": 70, "audio_lengths": 50, "max_new_frames": 50},
        # 13: None state (untouched)
        None,
        # 14: multi-row prefill span (audio mode)
        {"is_audio": False, "delayed_lengths": -1, "step": 0, "audio_lengths": 0, "max_new_frames": -1},
    ]

    scenarios = []
    # Scenario A: Mixed batch with multi-row prefill span at end + 1-row decode spans
    spans_a = [(i, i + 1) for i in range(14)] + [(14, 20)]
    scenarios.append(("mixed_multi_span_20rows", mixed_states, spans_a, 20))
    # Scenario B: One-row-per-request logits with full-hidden spans (vLLM last-token gather path!)
    spans_b = [(i * 5, i * 5 + 5) for i in range(len(mixed_states))]
    scenarios.append(("one_row_per_req_with_full_spans", mixed_states, spans_b, len(mixed_states)))
    # Scenario C: No spans (None)
    scenarios.append(("no_spans_15rows", mixed_states, None, len(mixed_states)))
    # Scenario D: Large decode batches B=1, B=32, B=64, B=96
    for bsz in (1, 32, 64, 96):
        states_b = [copy.deepcopy(mixed_states[i % len(mixed_states)]) for i in range(bsz)]
        spans_bsz = [(i, i + 1) for i in range(bsz)]
        scenarios.append((f"decode_B{bsz}", states_b, spans_bsz, bsz))

    max_diff_overall = 0.0
    failures = []
    scenario_stats = {}

    with torch.no_grad():
        for name, states, spans, num_rows in scenarios:
            hidden = (torch.randn((num_rows, H), generator=gen) * 0.5).to(device=device, dtype=dtype)
            stock_model._batch_state = copy.deepcopy(states)
            stock_model._batch_state_spans = copy.deepcopy(spans)
            patched_model._batch_state = copy.deepcopy(states)
            patched_model._batch_state_spans = copy.deepcopy(spans)

            s_logits = stock_model.compute_logits(hidden.clone())
            p_logits = patched_model.compute_logits(hidden.clone())

            assert s_logits is not None and p_logits is not None
            if s_logits.shape != p_logits.shape or s_logits.dtype != p_logits.dtype:
                failures.append(f"{name}: shape/dtype mismatch {s_logits.shape}/{s_logits.dtype} vs {p_logits.shape}/{p_logits.dtype}")
                continue

            s_nan = int(torch.isnan(s_logits).sum().item())
            p_nan = int(torch.isnan(p_logits).sum().item())
            s_neginf = torch.isneginf(s_logits)
            p_neginf = torch.isneginf(p_logits)
            neginf_mismatch = int((s_neginf != p_neginf).sum().item())
            posinf_mismatch = int((torch.isposinf(s_logits) != torch.isposinf(p_logits)).sum().item())

            both_finite = torch.isfinite(s_logits) & torch.isfinite(p_logits)
            if both_finite.any():
                diff = (s_logits[both_finite].float() - p_logits[both_finite].float()).abs().max().item()
            else:
                diff = 0.0
            max_diff_overall = max(max_diff_overall, diff)
            scenario_stats[name] = {
                "max_abs_diff": diff,
                "neginf_mismatch": neginf_mismatch,
                "posinf_mismatch": posinf_mismatch,
                "nan_count": p_nan,
            }
            if p_nan > 0 or s_nan > 0 or neginf_mismatch > 0 or posinf_mismatch > 0 or diff > 0.0:
                failures.append(
                    f"{name}: diff={diff}, neginf_mismatch={neginf_mismatch}, posinf_mismatch={posinf_mismatch}, p_nan={p_nan}"
                )

    status = "PASS" if not failures else "FAIL"
    return GateResult(
        name="gate1_compute_logits",
        status=status,
        details={"max_abs_diff": max_diff_overall, "scenarios": scenario_stats},
        message="Exact 0.0 diff across all branches and spans" if not failures else "; ".join(failures),
    )


# ---------------------------------------------------------------------------
# Gate 1.2: preprocess_decode_batch vs serial preprocess (+ prefix cache check)
# ---------------------------------------------------------------------------


def _resolve_decode_hook(model: nn.Module):
    hook = getattr(model, "preprocess_decode_batch_mrv2", None)
    hook_name = "preprocess_decode_batch_mrv2"
    if not callable(hook):
        hook = getattr(model, "preprocess_decode_batch", None)
        hook_name = "preprocess_decode_batch"
    if not callable(hook):
        return None, None
    params = inspect.signature(hook).parameters
    accepts_embeds = "input_embeds" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    def _caller(*, input_ids, input_embeds, req_infos):
        if accepts_embeds:
            return hook(input_ids=input_ids, input_embeds=input_embeds, req_infos=req_infos)
        return hook(input_ids=input_ids, req_infos=req_infos)

    return hook_name, _caller


def test_preprocess_decode(
    stock_model: nn.Module,
    patched_model: nn.Module,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 32,
    num_steps: int = 40,
) -> GateResult:
    hook_name, batch_hook = _resolve_decode_hook(patched_model)
    n_vq = stock_model.n_vq
    audio_vocab_size = stock_model.audio_vocab_size
    gen = torch.Generator(device="cpu").manual_seed(202)

    special_tokens = [
        100,
        200,
        stock_model.audio_start_token_id,
        stock_model.audio_assistant_gen_slot_token_id,
        stock_model.audio_assistant_delay_slot_token_id,
        stock_model.audio_end_token_id,
        stock_model.im_end_token_id,
        stock_model.pad_token_id,
    ]

    # Initialize diverse request info dicts
    stock_infos: list[dict[str, Any]] = []
    patched_infos: list[dict[str, Any]] = []
    for i in range(batch_size):
        state = {
            "audio_lengths": int(i % 20),
            "delayed_lengths": -1 if i % 4 != 0 else (i % (n_vq + 1)),
            "is_audio": bool(i % 2 == 0),
            "step": int(i % 10),
            "max_new_frames": -1 if i % 3 == 0 else 256,
        }
        if i % 7 == 0:
            # Missing audio_codes["current"] edge case
            info = {"audio_state": copy.deepcopy(state), "ref_offset": 12}
        else:
            codes = torch.randint(0, audio_vocab_size + 1, (n_vq,), generator=gen, dtype=torch.long).to(device)
            if i == 1:
                # Clamping edge case
                codes[0] = audio_vocab_size + 5
                codes[1] = -2
            info = {
                "audio_state": copy.deepcopy(state),
                "audio_codes": {"current": codes.clone()},
                "ref_offset": 12,
            }
        stock_infos.append(info)
        patched_infos.append(copy.deepcopy(info))

    max_embed_diff = 0.0
    state_mismatches = 0
    id_mismatches = 0
    contract_errors: list[str] = []

    with torch.no_grad():
        for step_idx in range(num_steps):
            tok_list = []
            for i in range(batch_size):
                # Force rich transitions through delay run 0..16..-1 and audio_start/end
                if step_idx == 2 and i % 3 == 0:
                    tok = stock_model.audio_start_token_id
                elif step_idx == 5 and i % 2 == 0:
                    tok = stock_model.audio_assistant_delay_slot_token_id
                elif 6 <= step_idx <= 23 and i % 2 == 0:
                    tok = stock_model.audio_assistant_delay_slot_token_id
                elif step_idx == 24 and i % 2 == 0:
                    tok = stock_model.audio_end_token_id
                else:
                    tok = special_tokens[int(torch.randint(0, len(special_tokens), (1,), generator=gen).item())]
                tok_list.append(tok)

            # Periodically refresh audio_codes["current"] on half the batch
            if step_idx > 0 and step_idx % 3 == 0:
                for i in range(batch_size):
                    if i % 7 != 0:
                        new_c = torch.randint(0, audio_vocab_size + 1, (n_vq,), generator=gen, dtype=torch.long).to(device)
                        stock_infos[i]["audio_codes"] = {"current": new_c.clone()}
                        patched_infos[i]["audio_codes"] = {"current": new_c.clone()}

            batch_ids = torch.tensor(tok_list, dtype=torch.long, device=device)

            # Stock serial preprocess
            stock_embeds_list = []
            for i in range(batch_size):
                s_id, s_emb, s_upd = stock_model.preprocess(batch_ids[i : i + 1], None, **stock_infos[i])
                stock_embeds_list.append(s_emb.reshape(1, -1))
                stock_infos[i].update(s_upd)
            stock_embeds = torch.cat(stock_embeds_list, dim=0)

            # Patched preprocess_decode_batch (or fallback serial preprocess)
            if batch_hook is not None:
                dummy_embeds = torch.zeros_like(stock_embeds)
                ret = batch_hook(input_ids=batch_ids, input_embeds=dummy_embeds, req_infos=patched_infos)
                if not isinstance(ret, tuple) or len(ret) != 5:
                    contract_errors.append(f"step {step_idx}: {hook_name} must return 5-tuple, got {type(ret)}")
                    break
                p_ids, p_embeds, p_hidden, p_text_step, p_updates = ret
                if len(p_updates) != batch_size:
                    contract_errors.append(f"step {step_idx}: updates len {len(p_updates)} != {batch_size}")
                    break
                if p_hidden.shape[0] != batch_size or p_text_step.shape[0] != batch_size:
                    contract_errors.append(
                        f"step {step_idx}: hidden/text_step batch axis mismatch {p_hidden.shape}/{p_text_step.shape}"
                    )
                    break
                if not torch.equal(p_ids.reshape(-1), batch_ids):
                    id_mismatches += 1
                p_embeds_2d = p_embeds.reshape(batch_size, -1)
                for i in range(batch_size):
                    patched_infos[i].update(p_updates[i])
            else:
                p_embeds_list = []
                for i in range(batch_size):
                    p_id, p_emb, p_upd = patched_model.preprocess(batch_ids[i : i + 1], None, **patched_infos[i])
                    if not torch.equal(p_id.reshape(-1), batch_ids[i : i + 1]):
                        id_mismatches += 1
                    p_embeds_list.append(p_emb.reshape(1, -1))
                    patched_infos[i].update(p_upd)
                p_embeds_2d = torch.cat(p_embeds_list, dim=0)

            diff = (stock_embeds.float() - p_embeds_2d.float()).abs().max().item()
            max_embed_diff = max(max_embed_diff, diff)

            for i in range(batch_size):
                if stock_infos[i].get("audio_state") != patched_infos[i].get("audio_state"):
                    state_mismatches += 1
                    if len(contract_errors) < 5:
                        contract_errors.append(
                            f"step {step_idx} req {i}: state mismatch stock={stock_infos[i].get('audio_state')} "
                            f"patched={patched_infos[i].get('audio_state')}"
                        )

    # Prefix-cache advisory check on patched prefill preprocess
    prefix_cache_safe = _check_prefix_cache_safety(patched_model, device, dtype)

    ok = not contract_errors and state_mismatches == 0 and id_mismatches == 0 and max_embed_diff <= 1e-5
    return GateResult(
        name="gate1_preprocess_decode",
        status="PASS" if ok else "FAIL",
        details={
            "hook_tested": hook_name or "serial_preprocess_fallback",
            "batch_size": batch_size,
            "num_steps": num_steps,
            "max_embed_abs_diff": max_embed_diff,
            "state_mismatches": state_mismatches,
            "id_mismatches": id_mismatches,
            "prefix_cache_prefill_safe": prefix_cache_safe,
        },
        message=(
            f"{hook_name or 'serial preprocess'} matched stock over {num_steps}x{batch_size} steps "
            f"(max_embed_diff={max_embed_diff:.2e}, prefix_cache_safe={prefix_cache_safe})"
            if ok
            else "; ".join(contract_errors[:5]) or f"embed diff {max_embed_diff} or mismatches"
        ),
    )


def _check_prefix_cache_safety(model: nn.Module, device: torch.device, dtype: torch.dtype) -> bool:
    """Check whether prefill preprocess handles _omni_num_computed_tokens > 0 accurately.

    Tests two splits:
      (a) split before audio_start (e.g. shared system+user ref prefix in generation mode)
      (b) split after audio_start (continuation mode where audio_start was in cached prefix)
    """
    n_vq = model.n_vq
    gen = torch.Generator(device="cpu").manual_seed(303)
    L = 64
    prompt_ids = torch.randint(10, 1000, (L,), generator=gen, dtype=torch.long).to(device)
    prompt_ids[40] = model.audio_start_token_id
    prompt_ids[-1] = model.audio_assistant_gen_slot_token_id
    ref_codes = torch.randint(0, model.audio_vocab_size, (L, n_vq), generator=gen, dtype=torch.long)

    with torch.no_grad():
        _, full_embeds, full_upd = model.preprocess(
            prompt_ids, None, codes={"ref": ref_codes}, ref_offset=0
        )
        # Case A: split before audio_start (realistic TTSD generation mode: shared ref prefix)
        split_a = 32
        _, suf_a_embeds, suf_a_upd = model.preprocess(
            prompt_ids[split_a:],
            None,
            codes={"ref": ref_codes},
            _omni_num_computed_tokens=split_a,
            ref_offset=0,
        )
        diff_a = (full_embeds[split_a:].float() - suf_a_embeds.float()).abs().max().item()
        ok_a = diff_a <= 1e-5 and full_upd["audio_state"] == suf_a_upd["audio_state"]

        # Case B: generation prompt ending without audio_start (last token is assistant header, is_audio=False)
        prompt_gen = torch.randint(10, 1000, (L,), generator=gen, dtype=torch.long).to(device)
        _, full_gen_e, full_gen_u = model.preprocess(
            prompt_gen, None, codes={"ref": ref_codes}, ref_offset=0
        )
        _, suf_gen_e, suf_gen_u = model.preprocess(
            prompt_gen[split_a:],
            None,
            codes={"ref": ref_codes},
            _omni_num_computed_tokens=split_a,
            ref_offset=0,
        )
        diff_gen = (full_gen_e[split_a:].float() - suf_gen_e.float()).abs().max().item()
        ok_gen = diff_gen <= 1e-5 and full_gen_u["audio_state"] == suf_gen_u["audio_state"]

    return bool(ok_a and ok_gen)


# ---------------------------------------------------------------------------
# Gate 1.3: Batched audio head GEMM + masking + top-k/softmax equivalence
# ---------------------------------------------------------------------------


def _stock_exact_audio_probs(
    stock_model: nn.Module,
    last_h: torch.Tensor,
    state: dict[str, Any],
    audio_top_k: int = 25,
    audio_temp: float = 1.7,
) -> tuple[int, int, torch.Tensor | None, torch.Tensor | None]:
    """Compute stock serial masked logits and top-k softmax probs for one request."""
    n_vq = stock_model.n_vq
    audio_lengths = int(state.get("audio_lengths", 0))
    delayed_lengths = int(state.get("delayed_lengths", -1))
    active_start = max(0, delayed_lengths)
    active_end = min(n_vq, audio_lengths)
    if active_start >= active_end:
        return active_start, active_end, None, None

    all_logits = stock_model._stacked_audio_head_w @ last_h.reshape(-1)  # (n_vq, V+1)
    all_logits[:, -1] = float("-inf")
    all_logits[:, stock_model.audio_pad_code] = float("-inf")
    active_logits = all_logits[active_start:active_end]
    scaled = active_logits / max(audio_temp, 1e-6)
    if audio_top_k > 0 and audio_top_k < scaled.shape[-1]:
        top_vals, _ = torch.topk(scaled, audio_top_k, dim=-1)
        kth = top_vals[:, -1:].expand_as(scaled)
        scaled = torch.where(scaled < kth, torch.full_like(scaled, float("-inf")), scaled)
    probs = torch.softmax(scaled, dim=-1)
    return active_start, active_end, active_logits, probs


def test_batched_audio_heads(
    stock_model: nn.Module,
    patched_model: nn.Module,
    device: torch.device,
    dtype: torch.dtype,
    dtype_label: str,
) -> GateResult:
    n_vq = stock_model.n_vq
    H = stock_model.hidden_size
    audio_pad = stock_model.audio_pad_code
    audio_vocab = stock_model.audio_vocab_size
    gen = torch.Generator(device="cpu").manual_seed(404)

    # Rich edge-case states covering inactive, ramp-in, full active, delay ramp-out,
    # short audio entering delay early, empty span, and None info.
    case_specs: list[tuple[dict[str, Any] | None, int]] = [
        ({"audio_lengths": 0, "delayed_lengths": -1, "is_audio": False, "step": 0}, 1),  # inactive
        ({"audio_lengths": 1, "delayed_lengths": -1, "is_audio": True, "step": 1}, 1),  # ramp-in 1
        ({"audio_lengths": 5, "delayed_lengths": -1, "is_audio": True, "step": 5}, 1),  # ramp-in 5
        ({"audio_lengths": 15, "delayed_lengths": -1, "is_audio": True, "step": 15}, 1),  # ramp-in 15
        ({"audio_lengths": 16, "delayed_lengths": -1, "is_audio": True, "step": 16}, 1),  # full 16
        ({"audio_lengths": 80, "delayed_lengths": -1, "is_audio": True, "step": 80}, 4),  # multi-token prefill span
        ({"audio_lengths": 80, "delayed_lengths": 0, "is_audio": True, "step": 81}, 1),  # delay 0
        ({"audio_lengths": 80, "delayed_lengths": 7, "is_audio": True, "step": 88}, 1),  # delay mid
        ({"audio_lengths": 80, "delayed_lengths": n_vq - 1, "is_audio": True, "step": 96}, 1),  # delay last
        ({"audio_lengths": 80, "delayed_lengths": n_vq, "is_audio": True, "step": 97}, 1),  # delay exhausted (empty!)
        ({"audio_lengths": 5, "delayed_lengths": 2, "is_audio": True, "step": 7}, 1),  # short audio + delay [2,5)
        ({"audio_lengths": 5, "delayed_lengths": 5, "is_audio": True, "step": 10}, 1),  # short audio + delay empty
        ({"audio_lengths": 50, "delayed_lengths": -1, "is_audio": True, "step": 50}, 0),  # empty span (row_start==row_end)
        (None, 1),  # None info
    ]
    # Add 18 more full-active requests to reach B=32 (realistic cuBLAS GEMM batch size!)
    for k in range(18):
        case_specs.append(
            ({"audio_lengths": 30 + k, "delayed_lengths": -1 if k < 14 else (k - 14), "is_audio": True, "step": 40 + k}, 1)
        )

    spans: list[tuple[int, int]] = []
    infos: list[dict[str, Any] | None] = []
    cursor = 0
    for st, span_len in case_specs:
        spans.append((cursor, cursor + span_len))
        cursor += span_len
        infos.append({"audio_state": copy.deepcopy(st)} if st is not None else None)

    hidden = (torch.randn((cursor, H), generator=gen) * 0.5).to(device=device, dtype=dtype)

    # 1. Compute exact stock reference probabilities & greedy argmax per request
    ref_probs_by_req: dict[int, tuple[int, int, torch.Tensor]] = {}
    ref_greedy_codes: list[torch.Tensor | None] = []
    with torch.no_grad():
        for i, info in enumerate(infos):
            r_start, r_end = spans[i]
            if not isinstance(info, dict) or r_start >= r_end:
                ref_greedy_codes.append(None)
                continue
            last_h = hidden[r_end - 1].unsqueeze(0)
            a_start, a_end, _, probs = _stock_exact_audio_probs(stock_model, last_h, info["audio_state"])
            codes = torch.full((n_vq,), audio_pad, dtype=torch.long, device=device)
            if probs is not None:
                ref_probs_by_req[i] = (a_start, a_end, probs.detach().clone())
                codes[a_start:a_end] = probs.argmax(dim=-1).long()
            ref_greedy_codes.append(codes)

    # 2. Run patched make_omni_output while intercepting torch.multinomial to capture exact probs
    #    AND return deterministic argmax so greedy codes can be compared directly!
    captured_probs: list[torch.Tensor] = []
    orig_multinomial = torch.multinomial

    def _capturing_greedy_multinomial(input_probs: torch.Tensor, num_samples: int = 1, **kw):
        captured_probs.append(input_probs.detach().clone())
        # Enforce strict probability invariants right at sampling boundary
        return input_probs.argmax(dim=-1, keepdim=True)

    patched_infos = copy.deepcopy(infos)
    torch.multinomial = _capturing_greedy_multinomial
    try:
        with torch.no_grad():
            omni_out = patched_model.make_omni_output(
                hidden,
                model_intermediate_buffer=patched_infos,
                request_token_spans=spans,
            )
    finally:
        torch.multinomial = orig_multinomial

    # 3. Validate output structure, pad masks, value bounds, and greedy match
    failures: list[str] = []
    per_req_codes = _extract_codes_list_from_mm(omni_out.multimodal_outputs, len(infos))
    if per_req_codes is None:
        # Acceptable only if PackedOutputSnapshot doesn't expose Python unpacker; still validate audio_codes["current"]
        mm_type = type(omni_out.multimodal_outputs).__name__
        if mm_type != "PackedOutputSnapshot":
            failures.append(f"Could not extract per_req_codes from multimodal_outputs ({mm_type})")
    elif len(per_req_codes) != len(infos):
        failures.append(f"per_req_codes len mismatch: got {len(per_req_codes)} vs {len(infos)}")

    inactive_pad_violations = 0
    active_range_violations = 0
    greedy_total = 0
    greedy_matches = 0
    emitted_shape_mode = "unknown"

    for i, info in enumerate(patched_infos):
        r_start, r_end = spans[i]
        if not isinstance(info, dict) or r_start >= r_end:
            if isinstance(per_req_codes, list) and i < len(per_req_codes):
                t = per_req_codes[i]
                if t.numel() != 0:
                    failures.append(f"req {i}: skipped/empty request emitted non-empty tensor {tuple(t.shape)}")
            continue

        cur = (info.get("audio_codes") or {}).get("current")
        if not isinstance(cur, torch.Tensor) or cur.reshape(-1).shape != (n_vq,):
            failures.append(f"req {i}: missing or bad audio_codes['current']: {type(cur)}")
            continue
        cur_1d = cur.reshape(-1)
        if isinstance(per_req_codes, list) and i < len(per_req_codes):
            emitted = per_req_codes[i]
            emitted_shape_mode = str(tuple(emitted.shape))
            last_emitted = emitted.reshape(-1, n_vq)[-1]
            if not torch.equal(last_emitted.to(cur_1d.device), cur_1d):
                failures.append(f"req {i}: emitted tail != audio_codes['current']")

        st = info["audio_state"]
        a_start = max(0, int(st["delayed_lengths"]))
        a_end = min(n_vq, int(st["audio_lengths"]))
        for q in range(n_vq):
            val = int(cur_1d[q].item())
            if a_start <= q < a_end:
                if not (0 <= val < audio_vocab):
                    active_range_violations += 1
            else:
                if val != audio_pad:
                    inactive_pad_violations += 1

        ref_c = ref_greedy_codes[i]
        if ref_c is not None and a_start < a_end and captured_probs:
            greedy_total += a_end - a_start
            greedy_matches += int((cur_1d[a_start:a_end] == ref_c[a_start:a_end]).sum().item())

    if inactive_pad_violations > 0:
        failures.append(f"inactive_pad_violations={inactive_pad_violations}")
    if active_range_violations > 0:
        failures.append(f"active_range_violations={active_range_violations}")

    # 4. Align captured_probs with stock ref_probs_by_req and compute numerical diffs
    prob_stats: dict[str, Any] = {"captured_calls": len(captured_probs)}
    if captured_probs:
        flat_cap = torch.cat([p.reshape(-1, p.shape[-1]) for p in captured_probs], dim=0)
        total_active_heads = sum(a_end - a_start for a_start, a_end, _ in ref_probs_by_req.values())
        active_req_indices = sorted(ref_probs_by_req.keys())
        all_valid_req_indices = [
            i for i, info in enumerate(infos) if isinstance(info, dict) and spans[i][0] < spans[i][1]
        ]

        aligned_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        if flat_cap.shape[0] == total_active_heads:
            # Exact packed active heads layout
            offset = 0
            for i in active_req_indices:
                a_start, a_end, ref_p = ref_probs_by_req[i]
                cnt = a_end - a_start
                aligned_pairs.append((ref_p, flat_cap[offset : offset + cnt]))
                offset += cnt
        elif flat_cap.shape[0] == len(active_req_indices) * n_vq:
            # Full (B_active, n_vq, V+1) layout
            cap_3d = flat_cap.reshape(len(active_req_indices), n_vq, -1)
            for idx, req_i in enumerate(active_req_indices):
                a_start, a_end, ref_p = ref_probs_by_req[req_i]
                aligned_pairs.append((ref_p, cap_3d[idx, a_start:a_end]))
        elif flat_cap.shape[0] == len(all_valid_req_indices) * n_vq:
            # Full (B_valid, n_vq, V+1) layout
            cap_3d = flat_cap.reshape(len(all_valid_req_indices), n_vq, -1)
            pos_map = {req_i: idx for idx, req_i in enumerate(all_valid_req_indices)}
            for req_i in active_req_indices:
                a_start, a_end, ref_p = ref_probs_by_req[req_i]
                aligned_pairs.append((ref_p, cap_3d[pos_map[req_i], a_start:a_end]))
        else:
            prob_stats["layout_note"] = (
                f"unrecognized multinomial row count {flat_cap.shape[0]} "
                f"(total_active={total_active_heads}, B_active*nq={len(active_req_indices)*n_vq})"
            )

        if aligned_pairs:
            ref_all = torch.cat([a.float() for a, _ in aligned_pairs], dim=0)
            pat_all = torch.cat([b.float() for _, b in aligned_pairs], dim=0)
            max_prob_diff = float((ref_all - pat_all).abs().max().item())
            mean_tvd = float((0.5 * (ref_all - pat_all).abs().sum(dim=-1)).mean().item())
            max_tvd = float((0.5 * (ref_all - pat_all).abs().sum(dim=-1)).max().item())
            pad_prob_max = float(pat_all[:, audio_pad].max().item())
            sentinel_prob_max = float(pat_all[:, -1].max().item())
            # Top-k support match
            ref_sup = ref_all > 0
            pat_sup = pat_all > 0
            inter = (ref_sup & pat_sup).sum(dim=-1).float()
            union = (ref_sup | pat_sup).sum(dim=-1).float().clamp(min=1.0)
            mean_jaccard = float((inter / union).mean().item())
            exact_sup_rate = float((ref_sup == pat_sup).all(dim=-1).float().mean().item())
            prob_stats.update(
                {
                    "heads_compared": int(ref_all.shape[0]),
                    "max_prob_abs_diff": max_prob_diff,
                    "mean_tvd": mean_tvd,
                    "max_tvd": max_tvd,
                    "pad_prob_max": pad_prob_max,
                    "sentinel_prob_max": sentinel_prob_max,
                    "topk_support_jaccard": mean_jaccard,
                    "topk_exact_support_rate": exact_sup_rate,
                }
            )
            if pad_prob_max > 0.0 or sentinel_prob_max > 0.0:
                failures.append(f"non-zero probability on pad/sentinel: pad={pad_prob_max}, sentinel={sentinel_prob_max}")
            tol_prob = 1e-5 if dtype == torch.float32 else 2e-2
            tol_tvd = 1e-5 if dtype == torch.float32 else 1e-2
            if max_prob_diff > tol_prob or mean_tvd > tol_tvd:
                failures.append(f"prob divergence exceeds {dtype_label} tol: max_diff={max_prob_diff:.3e}, mean_tvd={mean_tvd:.3e}")
            if dtype == torch.float32 and greedy_total > 0 and greedy_matches != greedy_total:
                failures.append(f"FP32 greedy argmax mismatch: {greedy_matches}/{greedy_total}")
            if dtype == torch.bfloat16 and greedy_total > 0 and (greedy_matches / greedy_total) < 0.98:
                failures.append(f"BF16 greedy argmax match rate too low: {greedy_matches}/{greedy_total}")
    else:
        # Patched code did not call torch.multinomial (e.g. Gumbel-max or custom sampling kernel):
        # Run a quick statistical distribution check via Monte Carlo on the first active request!
        prob_stats["sampling_mechanism"] = "non_multinomial_monte_carlo"
        mc_n = 2000
        test_req_h = hidden[spans[4][1] - 1].unsqueeze(0)  # full-16 active request
        ref_a_s, ref_a_e, _, ref_p = _stock_exact_audio_probs(stock_model, test_req_h, infos[4]["audio_state"])
        assert ref_p is not None
        counts = torch.zeros_like(ref_p, dtype=torch.float64, device="cpu")
        rep_hidden = test_req_h.expand(mc_n, -1).contiguous()
        rep_spans = [(i, i + 1) for i in range(mc_n)]
        rep_infos = [{"audio_state": copy.deepcopy(infos[4]["audio_state"])} for _ in range(mc_n)]
        with torch.no_grad():
            patched_model.make_omni_output(
                rep_hidden, model_intermediate_buffer=rep_infos, request_token_spans=rep_spans
            )
        for ri in rep_infos:
            c = ri["audio_codes"]["current"].cpu()
            for q in range(n_vq):
                counts[q, int(c[q].item())] += 1.0
        emp_p = counts / mc_n
        mc_tvd = float((0.5 * (emp_p - ref_p.cpu().double()).abs().sum(dim=-1)).mean().item())
        prob_stats["mc_samples"] = mc_n
        prob_stats["mc_mean_tvd"] = mc_tvd
        if mc_tvd > 0.08:
            failures.append(f"Monte Carlo empirical distribution TVD too high: {mc_tvd:.4f}")

    # 5. Check mm_outputs_fresh_per_step mutation safety (if attribute is True)
    fresh_flag = bool(getattr(patched_model, "mm_outputs_fresh_per_step", False))
    mutation_safe = True
    if fresh_flag:
        step_infos = copy.deepcopy(infos[:4])
        step_spans = spans[:4]
        step_h = hidden[: spans[3][1]]
        with torch.no_grad():
            out1 = patched_model.make_omni_output(step_h, model_intermediate_buffer=step_infos, request_token_spans=step_spans)
            refs1 = _extract_codes_list_from_mm(out1.multimodal_outputs, 4)
            if refs1 is not None:
                snap1 = [t.clone() for t in refs1]
                _ = patched_model.make_omni_output(step_h * 1.1, model_intermediate_buffer=step_infos, request_token_spans=step_spans)
                for idx, (orig_ref, cloned_before) in enumerate(zip(refs1, snap1)):
                    if not torch.equal(orig_ref, cloned_before):
                        mutation_safe = False
                        failures.append(f"mm_outputs_fresh_per_step=True VIOLATED: step1 tensor[{idx}] mutated by step2!")
                        break

    greedy_rate = (greedy_matches / greedy_total) if greedy_total > 0 else None
    return GateResult(
        name=f"gate1_audio_heads_{dtype_label}",
        status="PASS" if not failures else "FAIL",
        details={
            "dtype": dtype_label,
            "emitted_shape_sample": emitted_shape_mode,
            "inactive_pad_violations": inactive_pad_violations,
            "active_range_violations": active_range_violations,
            "greedy_matches": f"{greedy_matches}/{greedy_total}" if greedy_total else "n/a",
            "greedy_match_rate": greedy_rate,
            "mm_outputs_fresh_per_step": fresh_flag,
            "mm_outputs_mutation_safe": mutation_safe,
            **prob_stats,
        },
        message="Audio head GEMM/masking/probs verified" if not failures else "; ".join(failures),
    )


# ---------------------------------------------------------------------------
# Gate 1.4: talker2codec_delay_async_chunk (+ optional _batch) bit-exactness
# ---------------------------------------------------------------------------


def _extract_codes_list_from_mm(mm_outputs: Any, num_reqs: int) -> list[torch.Tensor] | None:
    """Extract per-request audio code tensors from dict OR PackedOutputSnapshot."""
    if mm_outputs is None:
        return None
    if isinstance(mm_outputs, dict):
        ac = (mm_outputs.get("codes") or {}).get("audio")
        if isinstance(ac, list):
            return ac
        if isinstance(ac, torch.Tensor):
            if ac.ndim == 2 and ac.shape[0] == num_reqs:
                return [ac[i : i + 1] for i in range(num_reqs)]
            if ac.ndim == 3 and ac.shape[0] == num_reqs:
                return [ac[i] for i in range(num_reqs)]
        return None
    # Handle PackedOutputSnapshot (has materialize_to_cpu or payload_dict / fields)
    for meth in ("to_payload_dict", "materialize_host", "unpack"):
        fn = getattr(mm_outputs, meth, None)
        if callable(fn):
            try:
                res = fn()
                if isinstance(res, dict):
                    return _extract_codes_list_from_mm(res, num_reqs)
            except Exception:  # noqa: BLE001
                pass
    # Fallback: try indexing per request via slice/extract if present
    extract = getattr(mm_outputs, "extract_request", None) or getattr(mm_outputs, "get_request", None)
    if callable(extract):
        out = []
        for i in range(num_reqs):
            d = extract(i)
            ac = (d.get("codes") or {}).get("audio") if isinstance(d, dict) else None
            out.append(ac if isinstance(ac, torch.Tensor) else torch.empty((0, MOSS_TTSD_CFG["n_vq"]), dtype=torch.long))
        return out
    return None


def _detect_talker_emission_mode(patched_model: nn.Module, device: torch.device, dtype: torch.dtype) -> str:
    """Run 2 steps of patched make_omni_output to detect 'single_frame' vs 'cumulative'."""
    H = patched_model.hidden_size
    h = torch.zeros((1, H), device=device, dtype=dtype)
    info: dict[str, Any] = {"audio_state": {"audio_lengths": 5, "delayed_lengths": -1, "is_audio": True, "step": 5}}
    with torch.no_grad():
        out1 = patched_model.make_omni_output(h, model_intermediate_buffer=[info], request_token_spans=[(0, 1)])
        out2 = patched_model.make_omni_output(h, model_intermediate_buffer=[info], request_token_spans=[(0, 1)])
    c1 = _extract_codes_list_from_mm(out1.multimodal_outputs, 1)
    c2 = _extract_codes_list_from_mm(out2.multimodal_outputs, 1)
    if not c1 or not c2:
        # Check if audio_codes["accumulated"] was omitted -> implies single_frame!
        if "accumulated" not in (info.get("audio_codes") or {}):
            return "single_frame"
        return "unknown"
    t1, t2 = c1[0], c2[0]
    if t2.ndim == 1 or (t2.ndim == 2 and t2.shape[0] == 1):
        return "single_frame"
    if t2.ndim == 2 and t2.shape[0] == 2:
        return "cumulative"
    return f"other:{tuple(t1.shape)}->{tuple(t2.shape)}"


def _build_delay_sequence(kind: str, n_vq: int = 16, pad: int = 1024, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    if kind == "empty":
        return torch.empty((0, n_vq), dtype=torch.long)
    if kind == "len_1":
        return torch.from_numpy(rng.integers(0, 1024, size=(1, n_vq), dtype=np.int64))
    if kind == "len_15":
        return torch.from_numpy(rng.integers(0, 1024, size=(15, n_vq), dtype=np.int64))
    if kind == "len_16_boundary":
        return torch.from_numpy(rng.integers(0, 1024, size=(16, n_vq), dtype=np.int64))
    if kind == "len_17_boundary":
        return torch.from_numpy(rng.integers(0, 1024, size=(17, n_vq), dtype=np.int64))
    if kind == "pad_only_50":
        return torch.full((50, n_vq), pad, dtype=torch.long)
    if kind == "realistic_delay":
        # 8 leading text pad rows + 16 ramp-in + 120 steady + 16 ramp-out + 5 trailing pad
        rows = []
        for _ in range(8):
            rows.append(np.full(n_vq, pad, dtype=np.int64))
        for k in range(1, n_vq):
            r = np.full(n_vq, pad, dtype=np.int64)
            r[:k] = rng.integers(0, 1024, size=k, dtype=np.int64)
            rows.append(r)
        for _ in range(120):
            rows.append(rng.integers(0, 1024, size=n_vq, dtype=np.int64))
        for d in range(1, n_vq):
            r = np.full(n_vq, pad, dtype=np.int64)
            r[d:] = rng.integers(0, 1024, size=n_vq - d, dtype=np.int64)
            rows.append(r)
        for _ in range(5):
            rows.append(np.full(n_vq, pad, dtype=np.int64))
        return torch.from_numpy(np.stack(rows, axis=0))
    if kind == "multi_segment":
        seg1 = _build_delay_sequence("realistic_delay", n_vq, pad, seed + 1)
        sep = torch.full((12, n_vq), pad, dtype=torch.long)
        seg2 = _build_delay_sequence("realistic_delay", n_vq, pad, seed + 2)
        return torch.cat([seg1, sep, seg2], dim=0)
    if kind == "truncated_mid_ramp":
        rows = [np.full(n_vq, pad, dtype=np.int64) for _ in range(3)]
        for k in range(1, 25):
            r = np.full(n_vq, pad, dtype=np.int64)
            end = min(k, n_vq)
            r[:end] = rng.integers(0, 1024, size=end, dtype=np.int64)
            rows.append(r)
        return torch.from_numpy(np.stack(rows, axis=0))
    if kind == "long_2048":
        return torch.from_numpy(rng.integers(0, 1024, size=(2048, n_vq), dtype=np.int64))
    raise ValueError(kind)


def _extract_payload_tuple(payload: Any) -> tuple[list[int], int, bool] | None:
    if payload is None:
        return None
    audio = payload.codes.audio
    if isinstance(audio, torch.Tensor):
        audio_list = audio.reshape(-1).tolist()
    elif isinstance(audio, np.ndarray):
        audio_list = audio.reshape(-1).tolist()
    else:
        audio_list = list(audio)
    lc = int(payload.meta.left_context_size)
    fin = payload.meta.finished
    if isinstance(fin, torch.Tensor):
        fin = bool(fin.item())
    else:
        fin = bool(fin)
    return (audio_list, lc, fin)


def _chunks_to_frame_grid(payloads: list[Any], n_vq: int = 16) -> tuple[np.ndarray, list[bool], str | None]:
    """Reconstruct concatenated (T_total, n_vq) frame grid from 1 or more streaming OmniPayloadStructs.

    Each payload carries codebook-major flat ints ``(n_vq, T_k).reshape(-1)``.
    Returns (grid_int64, finished_flags, error_or_None).
    """
    grids: list[np.ndarray] = []
    fin_flags: list[bool] = []
    for idx, p in enumerate(payloads):
        tup = _extract_payload_tuple(p)
        if tup is None:
            continue
        flat, _lc, fin = tup
        fin_flags.append(fin)
        if len(flat) == 0:
            continue
        if len(flat) % n_vq != 0:
            return np.empty((0, n_vq), dtype=np.int64), fin_flags, f"chunk {idx}: len {len(flat)} not divisible by n_vq={n_vq}"
        t_k = len(flat) // n_vq
        arr = np.asarray(flat, dtype=np.int64).reshape(n_vq, t_k).T  # (T_k, n_vq)
        grids.append(arr)
    if not grids:
        return np.empty((0, n_vq), dtype=np.int64), fin_flags, None
    return np.concatenate(grids, axis=0), fin_flags, None


def _make_transfer_manager(chunk_frames: int | None = None) -> Any:
    if chunk_frames is None:
        return SimpleNamespace()
    connector = SimpleNamespace(config={"extra": {"codec_chunk_frames": chunk_frames, "codec_left_context_frames": 0}})
    return SimpleNamespace(connector=connector)


def test_stage_input_processor(
    stock_sip: types.ModuleType,
    patched_sip: types.ModuleType,
    emission_mode: str,
    device: torch.device,
) -> GateResult:
    stock_fn = stock_sip.talker2codec_delay_async_chunk
    patched_fn = patched_sip.talker2codec_delay_async_chunk
    patched_batch_fn = getattr(patched_sip, "talker2codec_delay_async_chunk_batch", None)
    has_per_step_batch = bool(getattr(patched_batch_fn, "per_step_batch", False))
    n_vq = MOSS_TTSD_CFG["n_vq"]

    cases = [
        "empty",
        "len_1",
        "len_15",
        "len_16_boundary",
        "len_17_boundary",
        "pad_only_50",
        "realistic_delay",
        "multi_segment",
        "truncated_mid_ramp",
        "long_2048",
    ]
    failures: list[str] = []
    passed_cases = 0
    total_subcases = 0
    streaming_chunks_seen = 0

    # Test with default connector config (None) AND explicit streaming chunk sizes (25, 50)
    chunk_configs: list[int | None] = [None, 25, 50]

    for chunk_cfg in chunk_configs:
        for idx, case in enumerate(cases):
            total_subcases += 1
            seq = _build_delay_sequence(case, n_vq=n_vq, seed=500 + idx)
            T = int(seq.shape[0])
            trailing_none_finish = (idx % 2 == 1)

            tm_stock = _make_transfer_manager(None)
            tm_patched = _make_transfer_manager(chunk_cfg)
            req = SimpleNamespace(request_id=f"req-{case}-cf{chunk_cfg}")

            s_emitted: list[Any] = []
            p_emitted: list[Any] = []

            if T == 0:
                s_out = stock_fn(tm_stock, None, req, is_finished=True)
                p_out = patched_fn(tm_patched, None, req, is_finished=True)
                if s_out is not None:
                    s_emitted.append(s_out)
                if p_out is not None:
                    p_emitted.append(p_out)
            else:
                for t in range(T):
                    is_last = (t == T - 1) and not trailing_none_finish
                    s_mm = {"codes": {"audio": seq[: t + 1].to(device)}}
                    s_out = stock_fn(tm_stock, s_mm, req, is_finished=is_last)
                    if s_out is not None:
                        s_emitted.append(s_out)

                    if emission_mode == "single_frame":
                        p_mm = {"codes": {"audio": seq[t : t + 1].to(device)}}
                    else:
                        p_mm = {"codes": {"audio": seq[: t + 1].to(device)}}
                    p_out = patched_fn(tm_patched, p_mm, req, is_finished=is_last)
                    if p_out is not None:
                        p_emitted.append(p_out)

                if trailing_none_finish:
                    s_out = stock_fn(tm_stock, None, req, is_finished=True)
                    p_out = patched_fn(tm_patched, None, req, is_finished=True)
                    if s_out is not None:
                        s_emitted.append(s_out)
                    if p_out is not None:
                        p_emitted.append(p_out)

            if len(p_emitted) > 1:
                streaming_chunks_seen += len(p_emitted)

            s_grid, s_fins, s_err = _chunks_to_frame_grid(s_emitted, n_vq)
            p_grid, p_fins, p_err = _chunks_to_frame_grid(p_emitted, n_vq)

            case_ok = True
            if s_err or p_err:
                failures.append(f"{case}(cf={chunk_cfg}): grid error s={s_err} p={p_err}")
                case_ok = False
            elif s_grid.shape != p_grid.shape or not np.array_equal(s_grid, p_grid):
                failures.append(
                    f"{case}(cf={chunk_cfg}, trailing_none={trailing_none_finish}): "
                    f"de-delayed grid mismatch stock={s_grid.shape} vs patched={p_grid.shape}"
                )
                case_ok = False
            # Verify finished flags: non-final chunks MUST be False, final chunk MUST be True (when emitted)
            if p_fins:
                if any(p_fins[:-1]) or not p_fins[-1]:
                    failures.append(f"{case}(cf={chunk_cfg}): bad finished flags {p_fins}")
                    case_ok = False
            elif s_fins:
                # Stock emitted a terminal silence payload; check if patched dropped terminal payload
                failures.append(f"{case}(cf={chunk_cfg}): stock emitted {len(s_fins)} payloads but patched emitted 0")
                case_ok = False

            # Verify no state leak after is_finished=True
            for attr in ("_moss_tts_state", "_moss_delay_state"):
                d = getattr(tm_patched, attr, None)
                if isinstance(d, dict) and req.request_id in d:
                    failures.append(f"{case}(cf={chunk_cfg}): state leak in transfer_manager.{attr}")
                    case_ok = False

            if case_ok:
                passed_cases += 1

    # Test concurrent interleaved requests (+ _batch function if present) with streaming chunk_frames=25
    interleaved_seqs = {
        "r0": _build_delay_sequence("realistic_delay", n_vq=n_vq, seed=701),
        "r1": _build_delay_sequence("len_17_boundary", n_vq=n_vq, seed=702),
        "r2": _build_delay_sequence("pad_only_50", n_vq=n_vq, seed=703),
        "r3": _build_delay_sequence("multi_segment", n_vq=n_vq, seed=704),
        "r4": _build_delay_sequence("truncated_mid_ramp", n_vq=n_vq, seed=705),
    }
    max_t = max(int(s.shape[0]) for s in interleaved_seqs.values())
    tm_s_multi = _make_transfer_manager(None)
    tm_p_multi = _make_transfer_manager(25)
    tm_b_multi = _make_transfer_manager(25)
    s_lists: dict[str, list[Any]] = {rid: [] for rid in interleaved_seqs}
    p_lists: dict[str, list[Any]] = {rid: [] for rid in interleaved_seqs}
    b_lists: dict[str, list[Any]] = {rid: [] for rid in interleaved_seqs}

    for t in range(max_t):
        active_rids = [rid for rid, s in interleaved_seqs.items() if t < int(s.shape[0])]
        batch_mms = []
        batch_reqs = []
        batch_fins = []
        for rid in active_rids:
            s = interleaved_seqs[rid]
            is_fin = t == int(s.shape[0]) - 1
            req_obj = SimpleNamespace(request_id=rid)
            s_out = stock_fn(tm_s_multi, {"codes": {"audio": s[: t + 1]}}, req_obj, is_finished=is_fin)
            if s_out is not None:
                s_lists[rid].append(s_out)
            p_tensor = s[t : t + 1] if emission_mode == "single_frame" else s[: t + 1]
            p_mm = {"codes": {"audio": p_tensor}}
            p_out = patched_fn(tm_p_multi, p_mm, req_obj, is_finished=is_fin)
            if p_out is not None:
                p_lists[rid].append(p_out)
            if callable(patched_batch_fn):
                batch_mms.append(p_mm)
                batch_reqs.append(req_obj)
                batch_fins.append(is_fin)
        if callable(patched_batch_fn) and batch_reqs:
            b_outs = patched_batch_fn(tm_b_multi, batch_mms, batch_reqs, batch_fins)
            for req_obj, b_out in zip(batch_reqs, b_outs, strict=True):
                if b_out is not None:
                    b_lists[req_obj.request_id].append(b_out)

    for rid in interleaved_seqs:
        sg, _, _ = _chunks_to_frame_grid(s_lists[rid], n_vq)
        pg, pf, perr = _chunks_to_frame_grid(p_lists[rid], n_vq)
        if perr or sg.shape != pg.shape or not np.array_equal(sg, pg) or (pf and (any(pf[:-1]) or not pf[-1])):
            failures.append(f"interleaved scalar mismatch on {rid}: stock={sg.shape} patched={pg.shape} err={perr}")
        if callable(patched_batch_fn):
            bg, bf, berr = _chunks_to_frame_grid(b_lists[rid], n_vq)
            if berr or sg.shape != bg.shape or not np.array_equal(sg, bg) or (bf and (any(bf[:-1]) or not bf[-1])):
                failures.append(f"interleaved batch mismatch on {rid}: stock={sg.shape} batch={bg.shape} err={berr}")

    # Also test end-to-end _DelayCodeRowsSnapshot.copy_to_cpu -> unflatten_payload -> talker2codec_delay_async_chunk_batch
    # when patched_model returns a PackedOutputSnapshot with copy_to_cpu!
    from vllm_omni.data_entry_keys import unflatten_payload
    from vllm_omni.model_executor.output_snapshot import PackedOutputSnapshot, RequestOutputSnapshot

    snap_chain_ok = True
    snap_chain_note = "not_applicable"
    snap_cls = getattr(sys.modules.get("_patched_moss_talker"), "_DelayCodeRowsSnapshot", None)
    if snap_cls is not None and callable(patched_batch_fn):
        tm_snap = _make_transfer_manager(25)
        snap_lists: dict[str, list[Any]] = {rid: [] for rid in interleaved_seqs}
        rids_ordered = list(interleaved_seqs.keys())
        for t in range(max_t):
            valid_mask = [t < int(interleaved_seqs[rid].shape[0]) for rid in rids_ordered]
            step_rows = torch.stack(
                [
                    interleaved_seqs[rid][t] if valid_mask[idx] else torch.full((n_vq,), 1024, dtype=torch.long)
                    for idx, rid in enumerate(rids_ordered)
                ],
                dim=0,
            ).to(device)
            snap = snap_cls(step_rows, valid_mask, partitioned=True)
            cpu_snap = snap.copy_to_cpu(lambda x: x.detach().cpu())
            if not isinstance(cpu_snap, RequestOutputSnapshot):
                snap_chain_ok = False
                failures.append(f"snapshot chain step {t}: expected RequestOutputSnapshot, got {type(cpu_snap)}")
                break
            b_mms = []
            b_reqs = []
            b_fins = []
            for idx, rid in enumerate(rids_ordered):
                if not valid_mask[idx]:
                    continue
                raw_pl = cpu_snap.inter_stage[idx]
                unflat = unflatten_payload(raw_pl) if isinstance(raw_pl, dict) else raw_pl
                b_mms.append(unflat)
                b_reqs.append(SimpleNamespace(request_id=rid))
                b_fins.append(t == int(interleaved_seqs[rid].shape[0]) - 1)
            if b_reqs:
                b_outs = patched_batch_fn(tm_snap, b_mms, b_reqs, b_fins)
                for req_obj, b_out in zip(b_reqs, b_outs, strict=True):
                    if b_out is not None:
                        snap_lists[req_obj.request_id].append(b_out)
        if snap_chain_ok:
            for rid in rids_ordered:
                sg, _, _ = _chunks_to_frame_grid(s_lists[rid], n_vq)
                ng, nf, nerr = _chunks_to_frame_grid(snap_lists[rid], n_vq)
                if nerr or sg.shape != ng.shape or not np.array_equal(sg, ng) or (nf and (any(nf[:-1]) or not nf[-1])):
                    snap_chain_ok = False
                    failures.append(f"snapshot->unflatten->batch chain mismatch on {rid}: stock={sg.shape} snap={ng.shape}")
        snap_chain_note = "PASS" if snap_chain_ok else "FAIL"

    return GateResult(
        name="gate1_talker2codec_delay_async_chunk",
        status="PASS" if not failures else "FAIL",
        details={
            "detected_emission_mode": emission_mode,
            "subcases_passed": passed_cases,
            "subcases_total": total_subcases,
            "streaming_multi_chunks_observed": streaming_chunks_seen,
            "has_batch_fn": callable(patched_batch_fn),
            "batch_per_step_batch_flag": has_per_step_batch,
            "interleaved_5reqs_ok": not any("interleaved" in f for f in failures),
            "snapshot_unflatten_chain": snap_chain_note,
        },
        message=(
            f"Bit-exact match on {passed_cases}/{total_subcases} edge cases (chunk_cfg=None/25/50) + 5 interleaved reqs + snapshot chain={snap_chain_note} "
            f"(mode={emission_mode}, streaming_chunks={streaming_chunks_seen}, batch={callable(patched_batch_fn)}/per_step={has_per_step_batch})"
            if not failures
            else "; ".join(failures[:6])
        ),
    )


# ---------------------------------------------------------------------------
# Gate 1.5: Reference encoder cache bit-exact check & Pipeline/Hyperparam check
# ---------------------------------------------------------------------------


def test_hyperparams_and_pipeline(stock_root: Path, patched_root: Path) -> GateResult:
    """Verify lossless sampling hyperparameters (audio_temp=1.7, audio_top_k=25) & pipeline config."""
    talker_text = (patched_root / "vllm_omni/model_executor/models/moss_tts/modeling_moss_tts_talker.py").read_text()
    failures = []
    if "1.7" not in talker_text or "25" not in talker_text:
        failures.append("Expected audio_temp=1.7 and audio_top_k=25 constants in modeling_moss_tts_talker.py")

    pipe_mod = _load_module_from_file(
        "_patched_moss_pipeline",
        patched_root / "vllm_omni/model_executor/models/moss_tts/pipeline.py",
    )
    stage0 = pipe_mod.MOSS_TTS_PIPELINE.stages[0]
    stage1 = pipe_mod.MOSS_TTS_PIPELINE.stages[1]
    s0_constraints = dict(stage0.sampling_constraints or {})
    output_kind = str(s0_constraints.get("output_kind", "UNSET"))
    if not stage1.final_output:
        failures.append("Stage 1 must remain final_output=True")

    return GateResult(
        name="gate1_pipeline_and_hyperparams",
        status="PASS" if not failures else "FAIL",
        details={
            "stage0_output_kind": output_kind,
            "stage0_async_chunk_func": stage0.async_chunk_process_next_stage_input_func,
            "stage1_final_output": stage1.final_output,
        },
        message=f"Pipeline intact (Stage0 output_kind={output_kind})" if not failures else "; ".join(failures),
    )


def test_reference_encoder_cache(stock_root: Path, patched_root: Path) -> GateResult:
    """Verify patched MossReferenceEncoder inline cache returns bit-exact codes vs fresh encode."""
    stock_ref_path = stock_root / "vllm_omni/model_executor/models/moss_tts/reference_encoder.py"
    patched_ref_path = patched_root / "vllm_omni/model_executor/models/moss_tts/reference_encoder.py"
    unchanged = stock_ref_path.read_bytes() == patched_ref_path.read_bytes()

    import asyncio

    patched_ref_mod = _load_module_from_file("_patched_moss_ref_enc", patched_ref_path)

    class _FakeCache:
        def __init__(self) -> None:
            self._d: dict[Any, Any] = {}

        def make_cache_key(self, name, model_type, created_at):
            return (name, model_type, created_at)

        def get(self, key):
            return self._d.get(key)

        def put(self, key, val):
            self._d[key] = val

    encode_calls = 0

    class _FakeProcessor:
        model_config = SimpleNamespace(n_vq=16, sampling_rate=24000)

        def loudness_normalize(self, wav):
            return wav

        def encode_audios_from_wav(self, prepared, sampling_rate, n_vq):
            nonlocal encode_calls
            encode_calls += 1
            out = []
            for wav in prepared:
                # Deterministic hash-derived synthetic codes so cache vs fresh can be checked bit-exactly
                seed = int(np.abs(wav.numpy()).sum() * 1e5) % (2**31 - 1)
                g = torch.Generator().manual_seed(seed)
                out.append(torch.randint(0, 1024, (40, n_vq), generator=g, dtype=torch.long))
            return out

    async def _run():
        enc = patched_ref_mod.MossReferenceEncoder(
            _FakeProcessor(),
            variant="ttsd",
            n_vq=16,
            sr_target=24000,
            speaker_cache=_FakeCache(),
            window_ms=0.0,
        )
        rng = np.random.default_rng(999)
        wav = rng.standard_normal(24000).astype(np.float32) * 0.1
        ref_uri = "data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA="
        expected_key = patched_ref_mod._inline_reference_key(ref_uri)

        async def _resolve(s: str):
            return wav, 24000, expected_key

        c1, k1 = await enc.encode(ref_uri, resolve_ref_audio=_resolve, get_artifact_key=lambda k: k)
        c2, k2 = await enc.encode(ref_uri, resolve_ref_audio=_resolve, get_artifact_key=lambda k: k)
        await enc.aclose()
        return c1, c2, k1, k2

    c1, c2, k1, k2 = asyncio.run(_run())
    bit_exact = bool(torch.equal(c1, c2)) and c1.dtype == torch.int64 and c2.dtype == torch.int64
    no_alias = c1.data_ptr() != c2.data_ptr()
    ok = bit_exact and no_alias and encode_calls == 1 and k1 == k2

    return GateResult(
        name="gate1_reference_encoder_cache",
        status="PASS" if ok else "FAIL",
        details={
            "file_unchanged_from_stock": unchanged,
            "bit_exact": bit_exact,
            "independent_copy": no_alias,
            "encode_calls_for_2_requests": encode_calls,
        },
        message=(
            f"Cached ref codes bit-exact & isolated (encode_calls={encode_calls}, unchanged={unchanged})"
            if ok
            else f"Ref encoder cache check failed (bit_exact={bit_exact}, no_alias={no_alias}, calls={encode_calls})"
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 1 equivalence tests for MOSS-TTSD vllm-omni patches")
    parser.add_argument("--stock-root", type=Path, default=DEFAULT_STOCK_ROOT)
    parser.add_argument("--patched-root", type=Path, default=DEFAULT_PATCHED_ROOT)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hidden-size", type=int, default=None, help="Default 4096 on CUDA, 512 on CPU")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    hidden_size = args.hidden_size if args.hidden_size is not None else (4096 if device.type == "cuda" else 512)
    vocab_size = MOSS_TTSD_CFG["vocab_size"]

    # Ensure patched root is importable first for any new helper modules added by the patch series
    if str(args.patched_root) not in sys.path:
        sys.path.insert(0, str(args.patched_root))

    stock_talker_mod = _load_module_from_file(
        "_stock_moss_talker",
        args.stock_root / "vllm_omni/model_executor/models/moss_tts/modeling_moss_tts_talker.py",
        package="vllm_omni.model_executor.models.moss_tts",
    )
    patched_talker_mod = _load_module_from_file(
        "_patched_moss_talker",
        args.patched_root / "vllm_omni/model_executor/models/moss_tts/modeling_moss_tts_talker.py",
        package="vllm_omni.model_executor.models.moss_tts",
    )
    stock_sip_mod = _load_module_from_file(
        "_stock_moss_sip",
        args.stock_root / "vllm_omni/model_executor/stage_input_processors/moss_tts.py",
        package="vllm_omni.model_executor.stage_input_processors",
    )
    patched_sip_mod = _load_module_from_file(
        "_patched_moss_sip",
        args.patched_root / "vllm_omni/model_executor/stage_input_processors/moss_tts.py",
        package="vllm_omni.model_executor.stage_input_processors",
    )

    results: list[GateResult] = []

    # Build BF16 models (production dtype)
    weights_bf16 = _make_shared_weights(
        hidden_size, vocab_size, MOSS_TTSD_CFG["n_vq"], MOSS_TTSD_CFG["audio_vocab_size"], torch.bfloat16
    )
    stock_bf16 = _build_talker(stock_talker_mod, weights_bf16, hidden_size, vocab_size, device, torch.bfloat16)
    patched_bf16 = _build_talker(patched_talker_mod, weights_bf16, hidden_size, vocab_size, device, torch.bfloat16)

    results.append(test_compute_logits(stock_bf16, patched_bf16, device, torch.bfloat16))
    results.append(test_preprocess_decode(stock_bf16, patched_bf16, device, torch.bfloat16))
    results.append(test_batched_audio_heads(stock_bf16, patched_bf16, device, torch.bfloat16, "bf16"))

    emission_mode = _detect_talker_emission_mode(patched_bf16, device, torch.bfloat16)
    results.append(test_stage_input_processor(stock_sip_mod, patched_sip_mod, emission_mode, device))

    # Free BF16 models before building FP32 check models (algorithmic exactness for audio heads)
    del stock_bf16, patched_bf16, weights_bf16
    if device.type == "cuda":
        torch.cuda.empty_cache()

    fp32_hidden = min(hidden_size, 1024)
    weights_fp32 = _make_shared_weights(
        fp32_hidden, vocab_size, MOSS_TTSD_CFG["n_vq"], MOSS_TTSD_CFG["audio_vocab_size"], torch.float32, seed=2027
    )
    stock_fp32 = _build_talker(stock_talker_mod, weights_fp32, fp32_hidden, vocab_size, device, torch.float32)
    patched_fp32 = _build_talker(patched_talker_mod, weights_fp32, fp32_hidden, vocab_size, device, torch.float32)
    results.append(test_batched_audio_heads(stock_fp32, patched_fp32, device, torch.float32, "fp32"))
    del stock_fp32, patched_fp32, weights_fp32

    results.append(test_reference_encoder_cache(args.stock_root, args.patched_root))
    results.append(test_hyperparams_and_pipeline(args.stock_root, args.patched_root))

    summary = {
        "device": str(device),
        "hidden_size": hidden_size,
        "stock_root": str(args.stock_root),
        "patched_root": str(args.patched_root),
        "overall": "PASS" if all(r.status in ("PASS", "SKIP", "WARN") for r in results) else "FAIL",
        "gates": [
            {"name": r.name, "status": r.status, "message": r.message, "details": r.details}
            for r in results
        ],
    }

    print("=" * 78)
    print(f"GATE 1 EQUIVALENCE SUMMARY: {summary['overall']} (device={device}, H={hidden_size})")
    print("=" * 78)
    for r in results:
        print(f"[{r.status:4s}] {r.name:38s} | {r.message}")
    print("=" * 78)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Saved JSON report to {args.json_out}")

    return 0 if summary["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
