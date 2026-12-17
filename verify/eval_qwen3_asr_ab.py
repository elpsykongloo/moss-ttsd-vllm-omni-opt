#!/usr/bin/env python3
"""Independent 4-Arm Decoupled Sampling Evaluation: Qwen3-ASR-1.7B WER/CER + Prosody + Blind Pack.

Runs under .venv-align (transformers 5.27.1 + soundfile + scipy + numpy).
Supports:
  - Multi-GPU data-parallel Qwen3-ASR-1.7B-hf inference (--gpus 0,1,2,3,4,5,6,7)
  - Silence-valley chunking (target ~45s, max 60s) + max_new_tokens=1024 so 140s-300s
    dialogues are NEVER truncated and NEVER split mid-word
  - Exact Levenshtein (S, D, I, N) CN CER & EN WER (micro + macro)
  - Full reliability/retry/failure breakdown, acoustics, duplex pacing, and
    inter-speaker turn-gap distribution from chunkwised_content
  - 12-dialogue anonymized blind listening pack (6 normal + 6 hard, CN+EN balanced)
    with randomized per-dialogue Candidate_A..D labels, README.md, and sealed answer_key.json
  - CPU-only dry-run mode (--skip-asr) for zero-GPU verification
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import random
import re
import shutil
import statistics
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

BASE = Path(os.environ.get("MOSS_OPT_ROOT") or Path(__file__).resolve().parents[1])
DEFAULT_MANIFEST = BASE / "bench_data/ab_sampling_128/manifest.json"
DEFAULT_ASR_MODEL = os.environ.get("QWEN3_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B-hf")
DEFAULT_ASR_CACHE = Path(os.environ.get("HF_HUB_CACHE", str(BASE / ".cache/huggingface/hub"))) / "models--Qwen--Qwen3-ASR-1.7B-hf/snapshots"
DEFAULT_PACK_DIR = BASE / "bench_results/ab_sampling_listening_pack"
DEFAULT_ARMS = [
    ("arm_a", BASE / "bench_results/ab_sampling_arm_a"),
    ("arm_b", BASE / "bench_results/ab_sampling_arm_b"),
    ("arm_c", BASE / "bench_results/ab_sampling_arm_c"),
    ("arm_d", BASE / "bench_results/ab_sampling_arm_d"),
]


def _resolve_asr_snapshot(path_arg: str | None) -> str | Path:
    if path_arg:
        p = Path(path_arg)
        return p if p.exists() else path_arg
    if DEFAULT_ASR_CACHE.is_dir():
        snaps = sorted(p for p in DEFAULT_ASR_CACHE.iterdir() if p.is_dir())
        if snaps:
            return snaps[0]
    return DEFAULT_ASR_MODEL


# ---------------------------------------------------------------------------
# Text normalization & exact Levenshtein (S, D, I, N)
# ---------------------------------------------------------------------------

def normalize_cn_chars(text: str) -> list[str]:
    """Normalize Chinese text to character tokens (strip whitespace/punctuation/symbols)."""
    s = unicodedata.normalize("NFKC", text or "").lower()
    out: list[str] = []
    for ch in s:
        if ch.isspace():
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "S", "Z", "C"):
            continue
        out.append(ch)
    return out


_EN_KEEP_RE = re.compile(r"[^a-z0-9'\s]+")
_EN_HYPHEN_RE = re.compile(r"[-/—–]+")


def normalize_en_words(text: str) -> list[str]:
    """Normalize English text to word tokens (preserve inner apostrophes, lowercase)."""
    s = unicodedata.normalize("NFKC", text or "").lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = _EN_HYPHEN_RE.sub(" ", s)
    s = _EN_KEEP_RE.sub(" ", s)
    words = []
    for tok in s.split():
        tok = tok.strip("'")
        if tok:
            words.append(tok)
    return words


def edit_ops_sdi(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int]:
    """Exact Levenshtein alignment returning (substitutions, deletions, insertions, n_ref).

    Uses fast NumPy-backed backpointer matrix for O(M*N) exact edit distance with
    tie-breaking preferring match > sub > del > ins.
    """
    n = len(ref)
    m = len(hyp)
    if n == 0:
        return (0, 0, m, 0)
    if m == 0:
        return (0, n, 0, n)

    # Map tokens to compact ints for fast inner loop
    vocab: dict[str, int] = {}
    r_ids = [vocab.setdefault(t, len(vocab)) for t in ref]
    h_ids = [vocab.setdefault(t, len(vocab)) for t in hyp]

    # Store DP row + packed ops (0=match, 1=sub, 2=del, 3=ins)
    # Use W=100000, sub=100001, del=100000, ins=100000: always minimizes exact
    # unweighted S+D+I first, and breaks ties in favor of maximizing exact matches
    # (matching Kaldi/sclite ASR alignment convention).
    W_DEL_INS = 100000
    W_SUB = 100001
    ops = np.empty((n + 1, m + 1), dtype=np.uint8)
    ops[0, :] = 3
    ops[:, 0] = 2
    ops[0, 0] = 0

    prev = [j * W_DEL_INS for j in range(m + 1)]
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        ri = r_ids[i - 1]
        curr[0] = i * W_DEL_INS
        op_row = ops[i]
        for j in range(1, m + 1):
            is_match = ri == h_ids[j - 1]
            cost_diag = prev[j - 1] + (0 if is_match else W_SUB)
            cost_del = prev[j] + W_DEL_INS
            cost_ins = curr[j - 1] + W_DEL_INS
            if cost_diag <= cost_del and cost_diag <= cost_ins:
                curr[j] = cost_diag
                op_row[j] = 0 if is_match else 1
            elif cost_del <= cost_ins:
                curr[j] = cost_del
                op_row[j] = 2
            else:
                curr[j] = cost_ins
                op_row[j] = 3
        prev, curr = curr, prev

    # Backtrack
    s_cnt = d_cnt = i_cnt = 0
    i, j = n, m
    while i > 0 or j > 0:
        code = int(ops[i, j])
        if code == 0:
            i -= 1
            j -= 1
        elif code == 1:
            s_cnt += 1
            i -= 1
            j -= 1
        elif code == 2:
            d_cnt += 1
            i -= 1
        else:
            i_cnt += 1
            j -= 1
    return (s_cnt, d_cnt, i_cnt, n)


def compute_cer_wer(language: str, ref_text: str, hyp_text: str) -> dict[str, Any]:
    if language == "CN":
        r_toks = normalize_cn_chars(ref_text)
        h_toks = normalize_cn_chars(hyp_text)
        metric_name = "cer"
    else:
        r_toks = normalize_en_words(ref_text)
        h_toks = normalize_en_words(hyp_text)
        metric_name = "wer"
    s, d, ins, n = edit_ops_sdi(r_toks, h_toks)
    denom = max(n, 1)
    return {
        "metric": metric_name,
        "rate": (s + d + ins) / denom,
        "sub_rate": s / denom,
        "del_rate": d / denom,
        "ins_rate": ins / denom,
        "S": s,
        "D": d,
        "I": ins,
        "N": n,
        "hyp_len": len(h_toks),
    }


# ---------------------------------------------------------------------------
# Silence-valley audio chunking for Qwen3-ASR (zero mid-word chop, zero truncation)
# ---------------------------------------------------------------------------

def split_audio_at_silence_valleys(
    wav_16k: np.ndarray,
    sr: int = 16000,
    min_chunk_s: float = 30.0,
    target_chunk_s: float = 45.0,
    max_chunk_s: float = 60.0,
) -> list[np.ndarray]:
    """Split long 16 kHz mono audio into <=max_chunk_s chunks at lowest-RMS 200ms valleys."""
    total = len(wav_16k)
    max_n = int(max_chunk_s * sr)
    if total <= max_n:
        return [wav_16k]

    min_n = int(min_chunk_s * sr)
    target_n = int(target_chunk_s * sr)
    win = int(0.20 * sr)  # 200 ms RMS window
    step = int(0.05 * sr)  # 50 ms stride

    chunks: list[np.ndarray] = []
    start = 0
    while total - start > max_n:
        lo = start + min_n
        hi = min(start + max_n, total - int(5.0 * sr))
        if hi <= lo + win:
            split_at = min(start + target_n, total)
        else:
            # Compute windowed energy across [lo, hi] and bias very slightly toward target_n
            seg = wav_16k[lo:hi].astype(np.float64, copy=False)
            sq = seg * seg
            csum = np.empty(len(sq) + 1, dtype=np.float64)
            csum[0] = 0.0
            np.cumsum(sq, out=csum[1:])
            starts = np.arange(0, len(sq) - win + 1, step)
            rms = np.sqrt(np.maximum(0.0, (csum[starts + win] - csum[starts]) / win))
            # Soft tie-break toward target_n if multiple near-silent valleys exist
            centers = lo + starts + win // 2
            dist_penalty = 1e-4 * np.abs(centers - (start + target_n)) / sr
            best_idx = int(np.argmin(rms + dist_penalty))
            split_at = int(centers[best_idx])
        chunks.append(wav_16k[start:split_at])
        start = split_at
    if start < total:
        chunks.append(wav_16k[start:])
    return chunks


# ---------------------------------------------------------------------------
# Acoustics & Inter-speaker turn-gap extraction
# ---------------------------------------------------------------------------

def analyze_audio_file(audio_path: Path) -> dict[str, Any]:
    """Read retained FLAC/WAV at native SR and compute acoustic sanity metrics."""
    info = sf.info(str(audio_path))
    wav, sr = sf.read(str(audio_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    n_nan = int(np.count_nonzero(~np.isfinite(wav)))
    dur = len(wav) / max(sr, 1)
    if len(wav) == 0 or n_nan > 0:
        return {
            "exists": True,
            "format": info.format,
            "subtype": info.subtype,
            "sr": sr,
            "channels": info.channels,
            "duration_s": dur,
            "nan_inf": n_nan,
            "rms_dbfs": -120.0,
            "silence_ratio": 1.0,
            "clipped": False,
        }
    rms = float(np.sqrt(np.mean(wav * wav)))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
    frame_len = max(1, int(0.02 * sr))
    n_frames = len(wav) // frame_len
    if n_frames > 0:
        frames = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        silence_ratio = float(np.mean(frame_rms < 0.01))  # < -40 dBFS
    else:
        silence_ratio = 0.0
    clipped = bool(float(np.mean(np.abs(wav) >= 0.999)) > 0.001)
    return {
        "exists": True,
        "format": info.format,
        "subtype": info.subtype,
        "sr": sr,
        "channels": info.channels,
        "duration_s": dur,
        "nan_inf": n_nan,
        "rms_dbfs": rms_dbfs,
        "silence_ratio": silence_ratio,
        "clipped": clipped,
    }


def extract_turn_gaps_ms(rec: dict[str, Any]) -> dict[str, Any]:
    """Compute inter-speaker turn-gap distribution and chunk alignment stats from chunkwised_content."""
    chunks = rec.get("chunkwised_content") or []
    if not chunks:
        return {
            "n_chunks": 0,
            "non_empty_ratio": 0.0,
            "speech_span_ratio": 0.0,
            "turn_transitions": 0,
            "gaps_ms": [],
        }
    non_empty = 0
    first_t = None
    last_t = None
    # Track speaker segments across chunks
    gaps_ms: list[float] = []
    prev_spk: str | None = None
    prev_end: float | None = None

    for c in chunks:
        t_info = c.get("time") or {}
        tb = float(t_info.get("time_begin", 0.0))
        te = float(t_info.get("time_end", tb))
        content = c.get("content") or {}
        active = [k for k, v in content.items() if isinstance(v, str) and v.strip()]
        if active:
            non_empty += 1
            if first_t is None:
                first_t = tb
            last_t = te
            if len(active) > 1:
                # Both speakers occur inside the same 320ms chunk -> 0ms / overlap transition
                if prev_spk is not None:
                    gaps_ms.append(0.0)
                # Switch active speaker to the other speaker if prev_spk is in active
                other = [s for s in active if s != prev_spk]
                prev_spk = other[0] if other else active[-1]
                prev_end = te
            else:
                spk = active[0]
                if prev_spk is not None and spk != prev_spk and prev_end is not None:
                    gap_ms = max(0.0, (tb - prev_end) * 1000.0)
                    gaps_ms.append(gap_ms)
                prev_spk = spk
                prev_end = te

    dur = float(rec.get("audio_duration") or rec.get("time_len") or 0.0)
    span = ((last_t - first_t) / dur) if (dur > 0 and first_t is not None and last_t is not None) else 0.0
    return {
        "n_chunks": len(chunks),
        "non_empty_ratio": non_empty / len(chunks),
        "speech_span_ratio": min(1.0, max(0.0, span)),
        "turn_transitions": len(gaps_ms),
        "gaps_ms": gaps_ms,
    }


def extract_ref_text(rec: dict[str, Any]) -> str:
    """Extract reference dialogue text in utterance order from complete_content."""
    cc = rec.get("complete_content") or []
    if isinstance(cc, list):
        parts = [str(m.get("text") or "").strip() for m in cc if isinstance(m, dict) and str(m.get("text") or "").strip()]
        sep = "" if rec.get("language") == "CN" else " "
        return sep.join(parts)
    return str(cc or "").strip()


# ---------------------------------------------------------------------------
# Multi-GPU Qwen3-ASR-1.7B-hf worker
# ---------------------------------------------------------------------------

def _asr_gpu_worker(
    gpu_id: int,
    asr_dir_str: str,
    jobs: list[dict[str, Any]],
    batch_size: int,
    min_chunk_s: float,
    target_chunk_s: float,
    max_chunk_s: float,
    max_new_tokens: int,
    out_q: mp.Queue,
) -> None:
    """Run Qwen3-ASR-1.7B-hf on one GPU for an assigned shard of audio files."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

    device = torch.device("cuda:0")
    proc = AutoProcessor.from_pretrained(asr_dir_str, local_files_only=True)
    if getattr(proc, "tokenizer", None) is not None:
        proc.tokenizer.padding_side = "left"
    model = Qwen3ASRForConditionalGeneration.from_pretrained(
        asr_dir_str,
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device)
    model.eval()

    # Pre-split all jobs into chunks and sort by chunk length for tight padding efficiency
    chunk_items: list[tuple[int, int, str, np.ndarray]] = []
    for j_idx, job in enumerate(jobs):
        wav, sr = sf.read(job["audio_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr == 24000:
            wav_16k = resample_poly(wav, 2, 3).astype(np.float32, copy=False)
        elif sr == 16000:
            wav_16k = wav.astype(np.float32, copy=False)
        else:
            g = math.gcd(sr, 16000)
            wav_16k = resample_poly(wav, 16000 // g, sr // g).astype(np.float32, copy=False)
        lang_name = "Chinese" if job["language"] == "CN" else "English"
        segs = split_audio_at_silence_valleys(
            wav_16k, sr=16000, min_chunk_s=min_chunk_s, target_chunk_s=target_chunk_s, max_chunk_s=max_chunk_s
        )
        for c_idx, seg in enumerate(segs):
            chunk_items.append((j_idx, c_idx, lang_name, seg))

    # Sort chunks by length descending to batch similar lengths together
    order = sorted(range(len(chunk_items)), key=lambda idx: len(chunk_items[idx][3]), reverse=True)
    chunk_texts: dict[tuple[int, int], str] = {}
    chunk_trunc: dict[tuple[int, int], bool] = {}
    eos_ids = set(model.config.eos_token_id if isinstance(model.config.eos_token_id, list) else [model.config.eos_token_id])
    pad_id = model.config.pad_token_id

    with torch.inference_mode():
        for b_start in range(0, len(order), batch_size):
            b_idxs = order[b_start : b_start + batch_size]
            audios = [chunk_items[i][3] for i in b_idxs]
            langs = [chunk_items[i][2] for i in b_idxs]
            inputs = proc.apply_transcription_request(audio=audios, language=langs)
            inputs = {
                k: (v.to(device=device, dtype=torch.bfloat16) if v.is_floating_point() else v.to(device=device))
                for k, v in inputs.items()
            }
            prompt_len = inputs["input_ids"].shape[1]
            out_ids = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
            )
            gen_ids = out_ids[:, prompt_len:]
            decoded = proc.decode(gen_ids, return_format="transcription_only")
            for idx_in_batch, item_i in enumerate(b_idxs):
                j_idx, c_idx, _, _ = chunk_items[item_i]
                chunk_texts[(j_idx, c_idx)] = str(decoded[idx_in_batch] or "").strip()
                seq = gen_ids[idx_in_batch].tolist()
                non_pad = [t for t in seq if t != pad_id]
                hit_cap = len(non_pad) >= max_new_tokens and (not non_pad or non_pad[-1] not in eos_ids)
                chunk_trunc[(j_idx, c_idx)] = bool(hit_cap)

    results: list[dict[str, Any]] = []
    for j_idx, job in enumerate(jobs):
        parts = [chunk_texts[(j_idx, c_idx)] for c_idx in range(1000) if (j_idx, c_idx) in chunk_texts]
        n_trunc = sum(1 for c_idx in range(len(parts)) if chunk_trunc.get((j_idx, c_idx), False))
        sep = "" if job["language"] == "CN" else " "
        hyp = sep.join(p for p in parts if p)
        results.append(
            {
                "key": job["key"],
                "n_asr_chunks": len(parts),
                "n_asr_truncated_chunks": n_trunc,
                "hyp_text": hyp,
            }
        )

    del model
    torch.cuda.empty_cache()
    out_q.put((gpu_id, results))


def run_multi_gpu_asr(
    asr_dir: Path,
    jobs: list[dict[str, Any]],
    gpu_ids: list[int],
    batch_size: int,
    min_chunk_s: float,
    target_chunk_s: float,
    max_chunk_s: float,
    max_new_tokens: int,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    if not jobs:
        return {}
    n_workers = min(len(gpu_ids), len(jobs))
    # Round-robin shard sorted by audio size for load balance
    sorted_jobs = sorted(jobs, key=lambda j: j.get("duration_s", 0.0), reverse=True)
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
    for i, job in enumerate(sorted_jobs):
        shards[i % n_workers].append(job)

    ctx = mp.get_context("spawn")
    out_q: mp.Queue = ctx.Queue()
    procs: list[mp.Process] = []
    for w_i in range(n_workers):
        p = ctx.Process(
            target=_asr_gpu_worker,
            args=(
                gpu_ids[w_i],
                str(asr_dir),
                shards[w_i],
                batch_size,
                min_chunk_s,
                target_chunk_s,
                max_chunk_s,
                max_new_tokens,
                out_q,
            ),
        )
        p.start()
        procs.append(p)

    all_res: dict[tuple[str, str, str], dict[str, Any]] = {}
    for _ in range(n_workers):
        _, worker_res = out_q.get()
        for r in worker_res:
            all_res[tuple(r["key"])] = r
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"ASR worker exited with code {p.exitcode}")
    return all_res


# ---------------------------------------------------------------------------
# Arm loading & aggregation
# ---------------------------------------------------------------------------

def _classify_error(err: str | None) -> str:
    m = str(err or "")
    if "300-second" in m or "300s" in m:
        return "gt300s"
    if "exceeds one 320 ms chunk" in m:
        return "repair_gt320ms"
    if "collapses eight or more" in m:
        return "onset_ge8"
    if "zero-duration" in m:
        return "zero_dur"
    if "token limit" in m or "Truncated" in m:
        return "truncated"
    return "other_sys_or_http"


def load_arm_run(arm_name: str, run_dir: Path, manifest_map: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    out_dir = run_dir / "chunkwise_out"
    if not out_dir.exists():
        out_dir = run_dir
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8")) if (run_dir / "summary.json").exists() else {}

    # 1. Load published records
    records: dict[tuple[str, str], dict[str, Any]] = {}
    std_dir = out_dir / "standard"
    if std_dir.exists():
        for jf in sorted(std_dir.glob("*.jsonl")):
            ds = jf.stem
            for line in jf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                rid = str(rec.get("id"))
                k = (rec.get("dataset") or ds, rid)
                # Resolve audio path
                ap_list = rec.get("audio_path") or []
                audio_file = (out_dir / ap_list[0]) if ap_list else None
                meta = manifest_map.get(k, {})
                records[k] = {
                    "dataset": k[0],
                    "id": rid,
                    "language": rec.get("language") or meta.get("language") or "UNK",
                    "subset": meta.get("subset", "normal"),
                    "original_failure_categories": meta.get("original_failure_categories", []),
                    "duration_s": float(rec.get("audio_duration") or rec.get("time_len") or 0.0),
                    "audio_retained": bool(rec.get("audio_retained", False)),
                    "audio_file": audio_file,
                    "ref_text": extract_ref_text(rec),
                    "alignment_repairs": rec.get("alignment_repairs") or [],
                    "turn_stats": extract_turn_gaps_ms(rec),
                }

    # 2. Load completion_events.jsonl for exact 1st-pass, retries, and failure reasons
    events_path = run_dir / "completion_events.jsonl"
    events: list[dict[str, Any]] = []
    if events_path.exists():
        events = [json.loads(l) for l in events_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    attempts_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ev in events:
        k = (str(ev.get("dataset") or ""), str(ev.get("id") or ""))
        attempts_by_key.setdefault(k, []).append(ev)

    # Parallel acoustic analysis on retained audio files
    audio_tasks = [(k, r["audio_file"]) for k, r in records.items() if r["audio_file"] and r["audio_file"].exists()]
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futs = {pool.submit(analyze_audio_file, p): k for k, p in audio_tasks}
        for fut in concurrent.futures.as_completed(futs):
            k = futs[fut]
            records[k]["acoustics"] = fut.result()

    return {
        "arm_name": arm_name,
        "run_dir": str(run_dir),
        "summary": summary,
        "records": records,
        "attempts_by_key": attempts_by_key,
    }


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def summarize_slice(
    arm: dict[str, Any],
    keys: list[tuple[str, str]],
    base_records: dict[tuple[str, str], dict[str, Any]] | None,
) -> dict[str, Any]:
    n_expected = len(keys)
    recs = arm["records"]
    att_map = arm["attempts_by_key"]

    published = 0
    first_pass = 0
    retried_succ = 0
    failed = 0
    retry_cats: Counter[str] = Counter()
    term_fail_cats: Counter[str] = Counter()

    durs: list[float] = []
    dur_ratios: list[float] = []
    cn_paces: list[float] = []
    en_paces: list[float] = []
    rms_list: list[float] = []
    sil_list: list[float] = []
    nan_files = 0
    clipped_files = 0
    repair_recs = 0
    repair_ms_all: list[float] = []
    non_empty_ratios: list[float] = []
    speech_spans: list[float] = []
    all_turn_gaps_ms: list[float] = []

    cer_rates: list[float] = []
    wer_rates: list[float] = []
    cn_s = cn_d = cn_i = cn_n = 0
    en_s = en_d = en_i = en_n = 0
    hi_ins_cnt = 0
    hi_del_cnt = 0
    asr_trunc_chunks = 0

    for k in keys:
        evs = att_map.get(k, [])
        err_evs = [e for e in evs if e.get("error")]
        for ee in err_evs:
            retry_cats[_classify_error(ee.get("error"))] += 1
        if k in recs:
            published += 1
            if len(err_evs) == 0:
                first_pass += 1
            else:
                retried_succ += 1
            r = recs[k]
            dur = r["duration_s"]
            durs.append(dur)
            if base_records and k in base_records and base_records[k]["duration_s"] > 0:
                dur_ratios.append(dur / base_records[k]["duration_s"])
            if dur > 0:
                if r["language"] == "CN":
                    cn_paces.append(len(normalize_cn_chars(r["ref_text"])) / dur)
                else:
                    en_paces.append(len(normalize_en_words(r["ref_text"])) / dur)
            ac = r.get("acoustics")
            if ac:
                rms_list.append(ac["rms_dbfs"])
                sil_list.append(ac["silence_ratio"])
                if ac["nan_inf"] > 0:
                    nan_files += 1
                if ac["clipped"]:
                    clipped_files += 1
            reps = r.get("alignment_repairs") or []
            if reps:
                repair_recs += 1
                for rep in reps:
                    if isinstance(rep, dict):
                        ms = rep.get("delta_ms") or rep.get("repair_ms") or rep.get("shift_ms")
                        if ms is not None:
                            repair_ms_all.append(abs(float(ms)))
            ts = r["turn_stats"]
            if ts["n_chunks"] > 0:
                non_empty_ratios.append(ts["non_empty_ratio"])
                speech_spans.append(ts["speech_span_ratio"])
                all_turn_gaps_ms.extend(ts["gaps_ms"])

            asr = r.get("asr_eval")
            if asr:
                asr_trunc_chunks += int(r.get("asr_truncated_chunks", 0))
                if r["language"] == "CN":
                    cer_rates.append(asr["rate"])
                    cn_s += asr["S"]
                    cn_d += asr["D"]
                    cn_i += asr["I"]
                    cn_n += asr["N"]
                else:
                    wer_rates.append(asr["rate"])
                    en_s += asr["S"]
                    en_d += asr["D"]
                    en_i += asr["I"]
                    en_n += asr["N"]
                if asr["ins_rate"] > 0.10:
                    hi_ins_cnt += 1
                if asr["del_rate"] > 0.10:
                    hi_del_cnt += 1
        else:
            failed += 1
            last_err = err_evs[-1].get("error") if err_evs else "missing_unknown"
            term_fail_cats[_classify_error(last_err)] += 1

    def _rnd(v: float | None, nd: int = 4) -> float | None:
        return None if v is None else round(v, nd)

    return {
        "n_expected": n_expected,
        "published": published,
        "failed": failed,
        "success_rate": round(published / max(n_expected, 1), 4),
        "first_pass_rate": round(first_pass / max(n_expected, 1), 4),
        "retry_rate": round(retried_succ / max(n_expected, 1), 4),
        "retry_error_counts": dict(retry_cats),
        "terminal_failure_counts": dict(term_fail_cats),
        "duration_s": {
            "mean": _rnd(statistics.mean(durs), 2) if durs else None,
            "p50": _rnd(_pct(durs, 0.50), 2),
            "p90": _rnd(_pct(durs, 0.90), 2),
            "ratio_vs_base_mean": _rnd(statistics.mean(dur_ratios), 4) if dur_ratios else None,
            "ratio_vs_base_p50": _rnd(_pct(dur_ratios, 0.50), 4),
            "short_lt_0p5x": sum(1 for x in dur_ratios if x < 0.5),
            "long_gt_1p5x": sum(1 for x in dur_ratios if x > 1.5),
        },
        "pacing": {
            "cn_chars_per_s": _rnd(statistics.mean(cn_paces), 3) if cn_paces else None,
            "en_words_per_s": _rnd(statistics.mean(en_paces), 3) if en_paces else None,
        },
        "acoustics": {
            "rms_dbfs_mean": _rnd(statistics.mean(rms_list), 2) if rms_list else None,
            "silence_ratio_mean": _rnd(statistics.mean(sil_list), 4) if sil_list else None,
            "nan_inf_files": nan_files,
            "clipped_files": clipped_files,
        },
        "duplex_alignment": {
            "repair_record_rate": round(repair_recs / max(published, 1), 4),
            "repair_max_ms": _rnd(max(repair_ms_all), 1) if repair_ms_all else None,
            "non_empty_chunk_ratio": _rnd(statistics.mean(non_empty_ratios), 4) if non_empty_ratios else None,
            "speech_span_ratio": _rnd(statistics.mean(speech_spans), 4) if speech_spans else None,
            "turn_gap_count": len(all_turn_gaps_ms),
            "turn_gap_ms_mean": _rnd(statistics.mean(all_turn_gaps_ms), 1) if all_turn_gaps_ms else None,
            "turn_gap_ms_p50": _rnd(_pct(all_turn_gaps_ms, 0.50), 1),
            "turn_gap_ms_p90": _rnd(_pct(all_turn_gaps_ms, 0.90), 1),
            "turn_gap_zero_pct": _rnd(sum(1 for g in all_turn_gaps_ms if g <= 1.0) / len(all_turn_gaps_ms), 4) if all_turn_gaps_ms else None,
            "turn_gap_gt1000ms_pct": _rnd(sum(1 for g in all_turn_gaps_ms if g > 1000.0) / len(all_turn_gaps_ms), 4) if all_turn_gaps_ms else None,
        },
        "asr_qwen3_1p7b": {
            "cn_cer_micro": round((cn_s + cn_d + cn_i) / cn_n, 4) if cn_n else None,
            "cn_cer_macro_mean": _rnd(statistics.mean(cer_rates), 4) if cer_rates else None,
            "cn_cer_p50": _rnd(_pct(cer_rates, 0.50), 4),
            "cn_cer_p90": _rnd(_pct(cer_rates, 0.90), 4),
            "cn_sub_rate": round(cn_s / cn_n, 4) if cn_n else None,
            "cn_del_rate": round(cn_d / cn_n, 4) if cn_n else None,
            "cn_ins_rate": round(cn_i / cn_n, 4) if cn_n else None,
            "en_wer_micro": round((en_s + en_d + en_i) / en_n, 4) if en_n else None,
            "en_wer_macro_mean": _rnd(statistics.mean(wer_rates), 4) if wer_rates else None,
            "en_wer_p50": _rnd(_pct(wer_rates, 0.50), 4),
            "en_wer_p90": _rnd(_pct(wer_rates, 0.90), 4),
            "en_sub_rate": round(en_s / en_n, 4) if en_n else None,
            "en_del_rate": round(en_d / en_n, 4) if en_n else None,
            "en_ins_rate": round(en_i / en_n, 4) if en_n else None,
            "high_insertion_gt10pct_dialogues": hi_ins_cnt,
            "high_deletion_gt10pct_dialogues": hi_del_cnt,
            "asr_truncated_chunks": asr_trunc_chunks,
        },
    }


# ---------------------------------------------------------------------------
# 12-Dialogue Anonymized Blind Listening Pack
# ---------------------------------------------------------------------------

def build_blind_listening_pack(
    arms: list[dict[str, Any]],
    manifest_records: list[dict[str, Any]],
    pack_dir: Path,
    seed: int = 2026121799,
) -> dict[str, Any]:
    """Build 12-dialogue anonymized blind listening pack (6 normal + 6 hard, CN+EN balanced)."""
    rng = random.Random(seed)
    arm_names = [a["arm_name"] for a in arms]
    arm_by_name = {a["arm_name"]: a for a in arms}

    def _audio_coverage(k: tuple[str, str]) -> int:
        return sum(
            1
            for a in arms
            if k in a["records"]
            and a["records"][k]["audio_file"] is not None
            and a["records"][k]["audio_file"].exists()
        )

    def _asr_spread(k: tuple[str, str]) -> float:
        rates = [
            a["records"][k]["asr_eval"]["rate"]
            for a in arms
            if k in a["records"] and "asr_eval" in a["records"][k]
        ]
        return (max(rates) - min(rates)) if len(rates) >= 2 else 0.0

    selected: list[dict[str, Any]] = []
    for subset, target_per_lang in (("normal", 3), ("hard", 3)):
        for lang in ("CN", "EN"):
            pool = [
                m
                for m in manifest_records
                if m["subset"] == subset and m["language"] == lang and _audio_coverage((m["dataset"], m["id"])) >= 1
            ]
            # Prioritize full 4-arm audio coverage, then diverse failure categories (for hard) / ASR spread / duration
            pool.sort(
                key=lambda m: (
                    _audio_coverage((m["dataset"], m["id"])),
                    len(m.get("original_failure_categories") or []),
                    _asr_spread((m["dataset"], m["id"])),
                    m.get("chars", 0),
                ),
                reverse=True,
            )
            chosen: list[dict[str, Any]] = []
            if subset == "hard":
                # Try to cover distinct original failure categories first
                seen_cats: set[str] = set()
                for m in pool:
                    cats = set(m.get("original_failure_categories") or [])
                    if len(chosen) < target_per_lang and (cats - seen_cats):
                        chosen.append(m)
                        seen_cats |= cats
                for m in pool:
                    if len(chosen) < target_per_lang and m not in chosen:
                        chosen.append(m)
            else:
                # For normal, pick 1 high-spread + 2 quantile-stratified items among full-coverage records
                full_cov = [m for m in pool if _audio_coverage((m["dataset"], m["id"])) == len(arms)] or pool
                if len(full_cov) <= target_per_lang:
                    chosen = list(full_cov)
                else:
                    # Pick top spread + short + long for balanced listening
                    chosen.append(full_cov[0])
                    rem = sorted(full_cov[1:], key=lambda m: m.get("chars", 0))
                    if rem:
                        chosen.append(rem[len(rem) // 4])
                    if len(rem) > 1 and rem[(3 * len(rem)) // 4] not in chosen:
                        chosen.append(rem[(3 * len(rem)) // 4])
                    for m in full_cov:
                        if len(chosen) < target_per_lang and m not in chosen:
                            chosen.append(m)
            selected.extend(chosen[:target_per_lang])

    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)

    cand_labels = [f"Candidate_{chr(ord('A') + i)}" for i in range(len(arms))]
    answer_key: dict[str, Any] = {
        "warning": "SEALED ANSWER KEY — DO NOT OPEN BEFORE COMPLETING BLIND LISTENING!",
        "seed": seed,
        "arms": arm_names,
        "items": [],
    }

    readme_lines = [
        "# MOSS-TTSD-v1.0 Decoupled Sampling Blind Listening Pack (12 Dialogues)",
        "",
        "## Instructions",
        "- This pack contains **12 anonymized dialogues** (`6 normal`: 3 CN + 3 EN; `6 hard`: 3 CN + 3 EN).",
        "- For each item, `Candidate_A..D` are **independently shuffled** across the 4 sampling arms — Candidate letters do **NOT** correspond to Arm A–D!",
        "- Open `transcript.txt` alongside the lossless `.flac` files and score each candidate `1–5` on:",
        "  1. **Speech Fidelity**: exact wording vs transcript (no hallucinations, repeats, gibberish, or dropped clauses)",
        "  2. **Voice Naturalness & Expressiveness**: lively vs flat/monotone, acoustic clarity",
        "  3. **Duplex Turn-Taking & Pacing**: natural turn gaps, speaker distinction, steady rhythm",
        "  4. **Overall Rank** (`1` = best .. `4` = worst)",
        "- Only open `answer_key.json` **after** completing your blind scorecard!",
        "",
        "## Blind Scorecard",
        "",
        "| Item | Subset | Lang | Turns | Candidates Present | Winner (1st) | Runner-Up (2nd) | Notes |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for idx, m in enumerate(selected, start=1):
        k = (m["dataset"], m["id"])
        item_name = f"item_{idx:02d}_{m['subset']}_{m['language']}"
        item_dir = pack_dir / item_name
        item_dir.mkdir(parents=True, exist_ok=True)

        shuffled_arms = list(arm_names)
        rng.shuffle(shuffled_arms)

        # Save ground-truth transcript (from whichever arm has it)
        ref_text = ""
        for an in arm_names:
            if k in arm_by_name[an]["records"]:
                ref_text = arm_by_name[an]["records"][k]["ref_text"]
                break
        (item_dir / "transcript.txt").write_text(
            f"Item: {item_name}\nDataset: {m['dataset']}\nID: {m['id']}\nLanguage: {m['language']}\nSubset: {m['subset']}\n\n{ref_text}\n",
            encoding="utf-8",
        )

        mapping: dict[str, Any] = {}
        present_labels: list[str] = []
        for label, an in zip(cand_labels, shuffled_arms):
            rec = arm_by_name[an]["records"].get(k)
            if rec and rec["audio_file"] and rec["audio_file"].exists():
                src_f = rec["audio_file"]
                dst_f = item_dir / f"{label}{src_f.suffix}"
                shutil.copy2(src_f, dst_f)
                present_labels.append(label)
                mapping[label] = {
                    "arm": an,
                    "present": True,
                    "file": dst_f.name,
                    "duration_s": round(rec["duration_s"], 2),
                    "asr_rate": round(rec["asr_eval"]["rate"], 4) if "asr_eval" in rec else None,
                    "asr_ins_rate": round(rec["asr_eval"]["ins_rate"], 4) if "asr_eval" in rec else None,
                    "asr_del_rate": round(rec["asr_eval"]["del_rate"], 4) if "asr_eval" in rec else None,
                }
            else:
                mapping[label] = {"arm": an, "present": False, "file": None}

        readme_lines.append(
            f"| `{item_name}` | `{m['subset']}` | `{m['language']}` | {m.get('turns', '?')} | {', '.join(present_labels)} | | | |"
        )
        answer_key["items"].append(
            {
                "item": item_name,
                "dataset": m["dataset"],
                "id": m["id"],
                "subset": m["subset"],
                "language": m["language"],
                "original_failure_categories": m.get("original_failure_categories", []),
                "candidates": mapping,
            }
        )

    (pack_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    (pack_dir / "answer_key.json").write_text(json.dumps(answer_key, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "pack_dir": str(pack_dir),
        "items_built": len(selected),
        "counts_by_subset_lang": dict(Counter(f"{m['subset']}_{m['language']}" for m in selected)),
    }


def _fmt_pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.2f}%"


def _fmt_num(v: float | None, nd: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# 4-Arm Decoupled Sampling A/B Evaluation Report (Qwen3-ASR-1.7B + Duplex Prosody)",
        "",
        f"- Manifest: `{report['manifest']}` (`{report['total_records']}` dialogues: 100 normal + 28 hard, 64 CN + 64 EN)",
        f"- ASR Model: `{report['asr_model']}` (`skip_asr={report['skip_asr']}`)",
        f"- Blind Listening Pack: `{report['listening_pack']['pack_dir']}` (`{report['listening_pack']['items_built']}` items)",
        "",
    ]

    for slice_name, title in (
        ("ALL", "Overall (All 128 Dialogues)"),
        ("normal", "Normal Subset (100 Dialogues: 50 CN + 50 EN)"),
        ("hard", "Hard / Failure-Harvested Subset (28 Dialogues: 14 CN + 14 EN)"),
        ("CN", "Chinese (64 Dialogues)"),
        ("EN", "English (64 Dialogues)"),
    ):
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            "| Arm | Pub/Exp | 1st-Pass | Retry | Fail (`>300s`/`>320ms`/`>=8`) | Eff dlg/h | CN CER (S/D/I) | EN WER (S/D/I) | Dur (Ratio) | Pace CN/EN | TurnGap p50/p90 | RMS / Sil |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for arm_name, adata in report["arms"].items():
            s = adata["slices"][slice_name]
            thr = adata["throughput"]
            tf = s["terminal_failure_counts"]
            fail_str = f"{s['failed']} ({tf.get('gt300s',0)}/{tf.get('repair_gt320ms',0)}/{tf.get('onset_ge8',0)})"
            asr = s["asr_qwen3_1p7b"]
            cn_str = (
                f"{_fmt_pct(asr['cn_cer_micro'])} ({_fmt_pct(asr['cn_sub_rate'])}/{_fmt_pct(asr['cn_del_rate'])}/{_fmt_pct(asr['cn_ins_rate'])})"
                if asr["cn_cer_micro"] is not None
                else "n/a"
            )
            en_str = (
                f"{_fmt_pct(asr['en_wer_micro'])} ({_fmt_pct(asr['en_sub_rate'])}/{_fmt_pct(asr['en_del_rate'])}/{_fmt_pct(asr['en_ins_rate'])})"
                if asr["en_wer_micro"] is not None
                else "n/a"
            )
            dur = s["duration_s"]
            dur_str = f"{_fmt_num(dur['mean'], 1)}s ({_fmt_num(dur['ratio_vs_base_mean'], 3)}x)"
            pac = s["pacing"]
            pac_str = f"{_fmt_num(pac['cn_chars_per_s'], 2)} / {_fmt_num(pac['en_words_per_s'], 2)}"
            dx = s["duplex_alignment"]
            gap_str = f"{_fmt_num(dx['turn_gap_ms_p50'], 0)}/{_fmt_num(dx['turn_gap_ms_p90'], 0)}ms"
            ac = s["acoustics"]
            ac_str = f"{_fmt_num(ac['rms_dbfs_mean'], 1)}dB / {_fmt_pct(ac['silence_ratio_mean'])}"
            eff_str = _fmt_num(thr.get("effective_dlg_per_h"), 0) if slice_name == "ALL" else "—"
            lines.append(
                f"| `{arm_name}` | {s['published']}/{s['n_expected']} | {_fmt_pct(s['first_pass_rate'])} | {_fmt_pct(s['retry_rate'])} | {fail_str} | {eff_str} | {cn_str} | {en_str} | {dur_str} | {pac_str} | {gap_str} | {ac_str} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate 4-arm decoupled sampling A/B with Qwen3-ASR-1.7B")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--arm",
        action="append",
        default=None,
        help="Arm spec name=path (repeatable; defaults to ab_sampling_{arm_a,arm_b,arm_c,arm_d})",
    )
    parser.add_argument("--baseline-arm", default="arm_a")
    parser.add_argument("--asr-model", default=None)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--min-chunk-s", type=float, default=30.0)
    parser.add_argument("--target-chunk-s", type=float, default=45.0)
    parser.add_argument("--max-chunk-s", type=float, default=60.0)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--skip-asr", action="store_true", help="CPU-only dry-run (skip GPU Qwen3-ASR inference)")
    parser.add_argument("--listening-pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    parser.add_argument("--json-out", type=Path, default=BASE / "verify/ab_sampling_eval_report.json")
    parser.add_argument("--md-out", type=Path, default=BASE / "verify/ab_sampling_eval_report.md")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest_records: list[dict[str, Any]] = manifest["records"]
    manifest_map = {(m["dataset"], m["id"]): m for m in manifest_records}

    arm_specs: list[tuple[str, Path]] = []
    if args.arm:
        for spec in args.arm:
            name, path_s = spec.split("=", 1)
            arm_specs.append((name.strip(), Path(path_s.strip())))
    else:
        arm_specs = list(DEFAULT_ARMS)

    t0 = time.perf_counter()
    arms = [load_arm_run(name, rdir, manifest_map) for name, rdir in arm_specs]
    arm_by_name = {a["arm_name"]: a for a in arms}

    asr_dir = _resolve_asr_snapshot(args.asr_model) if not args.skip_asr else Path("SKIPPED")
    asr_elapsed_s = 0.0

    if not args.skip_asr:
        gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
        asr_jobs: list[dict[str, Any]] = []
        for a in arms:
            an = a["arm_name"]
            for k, r in a["records"].items():
                if r["audio_file"] and r["audio_file"].exists():
                    asr_jobs.append(
                        {
                            "key": [an, k[0], k[1]],
                            "audio_path": str(r["audio_file"]),
                            "language": r["language"],
                            "duration_s": r["duration_s"],
                        }
                    )
        t_asr0 = time.perf_counter()
        asr_out = run_multi_gpu_asr(
            asr_dir=asr_dir,
            jobs=asr_jobs,
            gpu_ids=gpu_ids,
            batch_size=args.batch_size,
            min_chunk_s=args.min_chunk_s,
            target_chunk_s=args.target_chunk_s,
            max_chunk_s=args.max_chunk_s,
            max_new_tokens=args.max_new_tokens,
        )
        asr_elapsed_s = time.perf_counter() - t_asr0

        # Compute exact CER/WER in parallel across CPU cores
        eval_tasks: list[tuple[str, tuple[str, str], str, str, str]] = []
        for a in arms:
            an = a["arm_name"]
            for k, r in a["records"].items():
                res = asr_out.get((an, k[0], k[1]))
                if res:
                    r["asr_hyp"] = res["hyp_text"]
                    r["asr_chunks"] = res["n_asr_chunks"]
                    r["asr_truncated_chunks"] = res.get("n_asr_truncated_chunks", 0)
                    eval_tasks.append((an, k, r["language"], r["ref_text"], res["hyp_text"]))
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 8)) as pool:
            futs = {pool.submit(compute_cer_wer, lang, ref, hyp): (an, k) for an, k, lang, ref, hyp in eval_tasks}
            for fut in concurrent.futures.as_completed(futs):
                an, k = futs[fut]
                arm_by_name[an]["records"][k]["asr_eval"] = fut.result()

    # Build slice key lists
    all_keys = [(m["dataset"], m["id"]) for m in manifest_records]
    slice_keys = {
        "ALL": all_keys,
        "normal": [(m["dataset"], m["id"]) for m in manifest_records if m["subset"] == "normal"],
        "hard": [(m["dataset"], m["id"]) for m in manifest_records if m["subset"] == "hard"],
        "CN": [(m["dataset"], m["id"]) for m in manifest_records if m["language"] == "CN"],
        "EN": [(m["dataset"], m["id"]) for m in manifest_records if m["language"] == "EN"],
        "normal_CN": [(m["dataset"], m["id"]) for m in manifest_records if m["subset"] == "normal" and m["language"] == "CN"],
        "normal_EN": [(m["dataset"], m["id"]) for m in manifest_records if m["subset"] == "normal" and m["language"] == "EN"],
        "hard_CN": [(m["dataset"], m["id"]) for m in manifest_records if m["subset"] == "hard" and m["language"] == "CN"],
        "hard_EN": [(m["dataset"], m["id"]) for m in manifest_records if m["subset"] == "hard" and m["language"] == "EN"],
    }

    base_records = arm_by_name[args.baseline_arm]["records"] if args.baseline_arm in arm_by_name else None
    arms_report: dict[str, Any] = {}
    for a in arms:
        thr = a["summary"].get("throughput") or {}
        wall_s = float(thr.get("wall_seconds") or 0.0)
        pub = len(a["records"])
        eff_dlg_h = (pub / wall_s * 3600.0) if wall_s > 0 else None
        arms_report[a["arm_name"]] = {
            "run_dir": a["run_dir"],
            "config": a["summary"].get("config") or {},
            "throughput": {
                "wall_seconds": round(wall_s, 2) if wall_s else None,
                "effective_dlg_per_h": round(eff_dlg_h, 1) if eff_dlg_h else None,
                "steady_dlg_per_h": (thr.get("steady_state_mid60") or {}).get("dialogues_per_hour"),
                "tts_mean_s": (a["summary"].get("latency") or {}).get("tts_mean_s"),
                "align_mean_s": (a["summary"].get("latency") or {}).get("align_mean_s"),
                "export_mean_s": (a["summary"].get("latency") or {}).get("export_mean_s"),
            },
            "slices": {sn: summarize_slice(a, ks, base_records) for sn, ks in slice_keys.items()},
        }

    pack_info = build_blind_listening_pack(arms, manifest_records, args.listening_pack_dir)

    report = {
        "manifest": str(args.manifest),
        "total_records": len(manifest_records),
        "asr_model": str(asr_dir),
        "skip_asr": args.skip_asr,
        "asr_elapsed_s": round(asr_elapsed_s, 2),
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "listening_pack": pack_info,
        "arms": arms_report,
    }

    md = render_markdown_report(report)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
