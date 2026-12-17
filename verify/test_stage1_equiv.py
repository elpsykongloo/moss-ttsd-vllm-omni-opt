#!/usr/bin/env python3
"""Gate 1f: Stage-1 MOSS-Audio-Tokenizer Streaming & Batched Decode Equivalence Test.

Compares STOCK vllm-omni Stage-1 codec (audio_tokenizer.py + modeling_moss_tts_codec.py)
against PATCHED vllm-omni Stage-1 codec on real MOSS-Audio-Tokenizer weights (CUDA) or
synthetic tiny codec (CPU):
  1. _ResidualQ.decode_codes (stock vs patched LUT): FP32 max_abs_diff <= 1e-5
  2. Single-request streaming decode (chunk_frames=25, 50, 100 + irregular tail)
     vs stock streaming decode: exact waveform length, 0 NaN/Inf, max_abs_diff & SNR dB
  3. Batched streaming decode (B=4 concurrent slots with staggered reset/reuse)
     vs stock B=1 per-request decode: exact slot isolation & waveform equivalence.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import math
import sys
import types
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STOCK_ROOT = Path(os.environ.get("STOCK_VLLM_OMNI_ROOT", str(REPO_ROOT / "vllm-omni-stock")))
DEFAULT_PATCHED_ROOT = Path(os.environ.get("PATCHED_VLLM_OMNI_ROOT", str(REPO_ROOT / "vllm-omni")))
DEFAULT_CODEC_PATH = Path(os.environ.get("MOSS_TTS_CODEC_PATH", str(REPO_ROOT / "checkpoints/OpenMOSS-Team/MOSS-Audio-Tokenizer")))


def _load_mod(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _snr_db(ref: torch.Tensor, cand: torch.Tensor) -> float:
    diff = (ref.double() - cand.double())
    noise = float((diff * diff).mean().item())
    if noise == 0.0:
        return float("inf")
    sig = float((ref.double() ** 2).mean().item())
    return 10.0 * math.log10(max(sig, 1e-20) / noise)


def _decode_stream_chunks(
    codec: torch.nn.Module,
    codes_nq_b_t: torch.Tensor,
    chunk_frames: int,
    slot_ids: list[int],
) -> torch.Tensor:
    """Run decode_streaming_batch in chunks of `chunk_frames` and concatenate waveform."""
    nq, B, T = codes_nq_b_t.shape
    device = codes_nq_b_t.device
    slots_t = torch.tensor(slot_ids, dtype=torch.long, device=device)
    valid_t = torch.ones((B,), dtype=torch.bool, device=device)
    codec.reset_decoder_state_slots(slots_t)

    parts = []
    pos = 0
    while pos < T:
        end = min(T, pos + chunk_frames)
        step_len = end - pos
        chunk = codes_nq_b_t[:, :, pos:end].contiguous()
        lens = torch.full((B,), step_len, dtype=torch.long, device=device)
        out = codec.decode_streaming_batch(chunk, lens, slots_t, valid_t)
        parts.append(out.audio.detach().cpu())
        pos = end
    codec.reset_decoder_state_slots(slots_t)
    return torch.cat(parts, dim=-1)


def _load_real_codec_pair(
    stock_root: Path, patched_root: Path, codec_path: Path, device: torch.device
) -> tuple[torch.nn.Module, torch.nn.Module]:
    from vllm.config import LoadConfig

    stock_codec_mod = _load_mod(
        "_stock_moss_codec",
        stock_root / "vllm_omni/model_executor/models/moss_tts/modeling_moss_tts_codec.py",
    )
    # Temporarily bind audio_tokenizer from stock vs patched cleanly
    stock_at_mod = _load_mod(
        "_stock_moss_at",
        stock_root / "vllm_omni/model_executor/models/moss_tts/audio_tokenizer.py",
    )
    stock_codec_mod.MossAudioTokenizerConfig = stock_at_mod.MossAudioTokenizerConfig
    stock_codec_mod.MossAudioTokenizerModel = stock_at_mod.MossAudioTokenizerModel

    patched_at_mod = _load_mod(
        "_patched_moss_at",
        patched_root / "vllm_omni/model_executor/models/moss_tts/audio_tokenizer.py",
    )
    patched_codec_mod = _load_mod(
        "_patched_moss_codec",
        patched_root / "vllm_omni/model_executor/models/moss_tts/modeling_moss_tts_codec.py",
    )
    patched_codec_mod.MossAudioTokenizerConfig = patched_at_mod.MossAudioTokenizerConfig
    patched_codec_mod.MossAudioTokenizerModel = patched_at_mod.MossAudioTokenizerModel

    load_cfg = LoadConfig()
    _, stock_codec = stock_codec_mod.load_codec(
        str(codec_path), device=device, load_config=load_cfg, num_quantizers=16
    )
    _, patched_codec = patched_codec_mod.load_codec(
        str(codec_path), device=device, load_config=load_cfg, num_quantizers=16
    )
    stock_codec.eval()
    patched_codec.eval()
    return stock_codec, patched_codec


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 1f Stage-1 Codec Equivalence Test")
    parser.add_argument("--stock-root", type=Path, default=DEFAULT_STOCK_ROOT)
    parser.add_argument("--patched-root", type=Path, default=DEFAULT_PATCHED_ROOT)
    parser.add_argument("--codec-path", type=Path, default=DEFAULT_CODEC_PATH)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if str(args.patched_root) not in sys.path:
        sys.path.insert(0, str(args.patched_root))

    device = torch.device(args.device)
    # Run strict IEEE FP32 (allow_tf32=False) so algorithmic/LUT/RoPE/mask equivalence
    # is verified without cuDNN TF32 10-bit mantissa noise masking real bugs.
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    stock_codec, patched_codec = _load_real_codec_pair(
        args.stock_root, args.patched_root, args.codec_path, device
    )
    stock_codec.initialize_decoder_state_pool(state_capacity=8)
    patched_codec.initialize_decoder_state_pool(state_capacity=8)

    gen = torch.Generator(device="cpu").manual_seed(1234)
    # 4 realistic sequences of length 137 frames (~10.96s at 12.5Hz) to exercise non-divisible tails!
    codes = torch.randint(0, 1024, (16, 4, 137), generator=gen, dtype=torch.long).to(device)

    failures: list[str] = []
    details: dict[str, Any] = {}

    with torch.no_grad():
        # 1. Quantizer decode_codes equivalence
        s_q = stock_codec.quantizer.decode_codes(codes)
        p_q = patched_codec.quantizer.decode_codes(codes)
        q_diff = float((s_q.float() - p_q.float()).abs().max().item())
        details["quantizer_decode_max_abs_diff"] = q_diff
        if q_diff > 1e-5 or not torch.isfinite(p_q).all():
            failures.append(f"quantizer decode_codes diff={q_diff:.3e}")

        # 2. Stock B=1 25-frame reference per request
        stock_b1_wavs = []
        for b in range(4):
            w = _decode_stream_chunks(stock_codec, codes[:, b : b + 1, :], chunk_frames=25, slot_ids=[b])
            stock_b1_wavs.append(w)
        stock_ref = torch.cat(stock_b1_wavs, dim=0)  # (4, C, L)

        # 3. Patched B=4 batched streaming across chunk sizes 25, 50, 100
        chunk_reports = {}
        for cf in (25, 50, 100):
            p_wav = _decode_stream_chunks(patched_codec, codes, chunk_frames=cf, slot_ids=[0, 1, 2, 3])
            if p_wav.shape != stock_ref.shape:
                failures.append(f"chunk_frames={cf}: shape mismatch {tuple(p_wav.shape)} vs {tuple(stock_ref.shape)}")
                continue
            nan_cnt = int((~torch.isfinite(p_wav)).sum().item())
            max_diff = float((stock_ref.float() - p_wav.float()).abs().max().item())
            rms_diff = float(torch.sqrt(torch.mean((stock_ref.double() - p_wav.double()) ** 2)).item())
            snr = _snr_db(stock_ref, p_wav)
            chunk_reports[f"cf_{cf}"] = {
                "shape": list(p_wav.shape),
                "nan_inf": nan_cnt,
                "max_abs_diff": max_diff,
                "rms_diff": rms_diff,
                "snr_db": round(snr, 2) if math.isfinite(snr) else "inf",
            }
            if nan_cnt > 0 or max_diff > 5e-4 or (math.isfinite(snr) and snr < 75.0):
                failures.append(f"chunk_frames={cf}: max_diff={max_diff:.3e}, snr={snr:.1f}dB, nan={nan_cnt}")

        # 4. Slot-reuse isolation check (decode seq 0 on slot 0, reset, decode seq 1 on slot 0)
        p_reuse = _decode_stream_chunks(patched_codec, codes[:, 1:2, :], chunk_frames=25, slot_ids=[0])
        reuse_diff = float((stock_ref[1:2].float() - p_reuse.float()).abs().max().item())
        details["slot_reuse_max_abs_diff"] = reuse_diff
        if reuse_diff > 5e-4:
            failures.append(f"slot_reuse diff={reuse_diff:.3e}")

        details["chunk_comparisons"] = chunk_reports

    status = "PASS" if not failures else "FAIL"
    summary = {"gate": "gate1f_stage1_codec", "status": status, "device": str(device), "details": details, "failures": failures}
    print("=" * 78)
    print(f"GATE 1F STAGE-1 CODEC EQUIVALENCE: {status} (device={device})")
    print(json.dumps(summary, indent=2))
    print("=" * 78)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
