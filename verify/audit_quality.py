#!/usr/bin/env python3
"""Gate 2: End-to-End Deterministic & Distributional Quality Audit for MOSS-TTSD.

Audits one run or compares Baseline vs Optimized (Candidate) outputs on the EXACT
SAME frozen benchmark dataset (golden_8, dev_32, prod_384, prod_512):
  - Completeness, first-attempt pass rate, final success rate, retry & failure breakdown
  - Duration distribution (mean / std / p10 / p50 / p90 / p95 / p99, Overall + CN + EN)
    + premature EOS & runaway detection + two-sample KS distance
  - Speech pacing & completeness (CN chars/sec, EN words/sec, speech span ratio)
  - Alignment integrity: 100% speaker text round-trip check, repair rate, max/p95 repair ms,
    chunk count, speaker-turn count, non-empty chunk ratio, audio_retained check
  - Waveform acoustics sanity (soundfile + numpy across ALL retained WAVs):
    24 kHz check, NaN/Inf count, WAV vs JSON duration match, RMS dBFS distribution,
    peak/clipping rate, frame-wise silence ratio, DC offset.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def _pcts(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p10": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    q = np.percentile(arr, [10, 25, 50, 75, 90, 95, 99])
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 4),
        "min": round(float(arr.min()), 4),
        "p10": round(float(q[0]), 4),
        "p25": round(float(q[1]), 4),
        "p50": round(float(q[2]), 4),
        "p75": round(float(q[3]), 4),
        "p90": round(float(q[4]), 4),
        "p95": round(float(q[5]), 4),
        "p99": round(float(q[6]), 4),
        "max": round(float(arr.max()), 4),
    }


def _ks_2samp_stat(a: list[float], b: list[float]) -> dict[str, float | None]:
    """Pure-numpy two-sample Kolmogorov-Smirnov D statistic and asymptotic p-value."""
    if not a or not b:
        return {"D": None, "p_approx": None}
    xa = np.sort(np.asarray(a, dtype=np.float64))
    xb = np.sort(np.asarray(b, dtype=np.float64))
    all_v = np.concatenate([xa, xb])
    cdf_a = np.searchsorted(xa, all_v, side="right") / xa.size
    cdf_b = np.searchsorted(xb, all_v, side="right") / xb.size
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    en = math.sqrt(xa.size * xb.size / (xa.size + xb.size))
    lam = (en + 0.12 + 0.11 / en) * d
    # Asymptotic Kolmogorov distribution survival function
    if lam <= 0:
        p = 1.0
    else:
        p = 0.0
        for k in range(1, 100):
            term = 2.0 * ((-1) ** (k - 1)) * math.exp(-2.0 * (k * lam) ** 2)
            p += term
            if abs(term) < 1e-12:
                break
        p = max(0.0, min(1.0, p))
    return {"D": round(d, 4), "p_approx": round(p, 4)}


def _count_text_units(messages: list[dict[str, Any]], language: str) -> int:
    text = " ".join(str(m.get("text", "")) for m in messages)
    if language == "CN":
        return sum(1 for ch in text if unicodedata.category(ch)[0] in ("L", "N"))
    return len(re.findall(r"[A-Za-z0-9']+", text))


def _load_frozen_dataset(dataset_dir: Path | None) -> dict[tuple[str, str], dict[str, Any]]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    if dataset_dir is None or not dataset_dir.exists():
        return records
    paths = sorted(dataset_dir.glob("*/distilled*.jsonl"))
    if not paths:
        paths = sorted(dataset_dir.glob("*.jsonl"))
    for path in paths:
        dataset = path.parent.name if path.parent != dataset_dir else path.stem
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                records[(dataset, str(rec["id"]))] = rec
    return records


def _categorize_error(msg: str) -> str:
    low = msg.lower()
    if "token limit" in low or "truncated" in low:
        return "tts_token_limit_truncated"
    if "300-second" in low or "aligner limit" in low:
        return "audio_exceeds_300s"
    if "silent audio" in low or "invalid or silent" in low:
        return "invalid_or_silent_audio"
    if "exceeds one 320 ms chunk" in low:
        return "align_repair_gt_320ms"
    if "widespread timestamp repair" in low:
        return "align_widespread_repair"
    if "collapses eight or more" in low:
        return "align_onset_collapse"
    if "zero-duration" in low:
        return "align_excessive_zero_dur"
    if "text coverage" in low:
        return "align_text_coverage_mismatch"
    if "crosses a source message boundary" in low:
        return "align_boundary_crossing"
    if "tts http" in low:
        return "tts_http_error"
    if "forcedalign http" in low:
        return "align_http_error"
    if "timeout" in low or "timed out" in low:
        return "http_timeout"
    return "other"


def _resolve_chunkwise_root(run_dir: Path) -> Path:
    """Accept either bench_results/<run> (with chunkwise_out/) or a direct chunkwise_out dir."""
    if (run_dir / "chunkwise_out" / "standard").is_dir() or (run_dir / "chunkwise_out" / "reports").is_dir():
        return run_dir / "chunkwise_out"
    return run_dir


def _parse_run_logs(run_dir: Path) -> dict[str, Any]:
    """Parse per-record metrics & retry errors from reports/*.json, completion_events.jsonl, and *.log."""
    cw_root = _resolve_chunkwise_root(run_dir)
    latest_report = None
    reports_dir = cw_root / "reports"
    if reports_dir.is_dir():
        rfiles = sorted(reports_dir.glob("*.json"))
        if rfiles:
            latest_report = json.loads(rfiles[-1].read_text(encoding="utf-8"))

    # Scan candidate log files for tqdm JSON lines / completion_events.jsonl
    retry_errors_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    success_metrics_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    log_candidates: list[Path] = []
    # Prefer bench_harness completion_events.jsonl first so we don't double-count with stdout.log
    comp_events = run_dir / "completion_events.jsonl"
    if comp_events.is_file():
        log_candidates.append(comp_events)
    else:
        for base_d in dict.fromkeys([run_dir, cw_root]):
            for pat in ("*.log", "*.jsonl", "logs/*.log", "logs/*.jsonl"):
                for p in sorted(base_d.glob(pat)):
                    if "standard" not in p.parts and p.name != "gpu_samples.jsonl":
                        log_candidates.append(p)

    for log_path in log_candidates:
        try:
            with log_path.open(encoding="utf-8", errors="replace") as f:
                for raw in f:
                    raw = raw.strip()
                    if not raw.startswith("{") or not raw.endswith("}"):
                        continue
                    try:
                        obj = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict) or "id" not in obj or "dataset" not in obj:
                        continue
                    key = (str(obj["dataset"]), str(obj["id"]))
                    if "attempt" in obj and "error" in obj:
                        retry_errors_by_key[key].append(obj)
                    elif obj.get("status") == "success":
                        success_metrics_by_key[key] = obj
        except OSError:
            continue

    return {
        "report": latest_report,
        "retry_errors_by_key": dict(retry_errors_by_key),
        "success_metrics_by_key": success_metrics_by_key,
    }


def _resolve_audio_path(cw_root: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    cand = cw_root / p
    if cand.exists():
        return cand
    return cw_root / "standard" / p


def _analyze_wav(task: tuple[tuple[str, str], Path, float]) -> dict[str, Any]:
    key, wav_path, json_dur = task
    if not wav_path.is_file():
        return {"key": key, "exists": False, "path": str(wav_path)}
    try:
        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    except Exception as exc:  # noqa: BLE001
        return {"key": key, "exists": True, "read_error": str(exc), "path": str(wav_path)}

    channels = 1 if data.ndim == 1 else int(data.shape[1])
    mono = data if data.ndim == 1 else data.mean(axis=1)
    n_samples = int(mono.shape[0])
    wav_dur = (n_samples / sr) if sr > 0 else 0.0
    nonfinite = int((~np.isfinite(mono)).sum())

    if n_samples == 0 or nonfinite > 0:
        return {
            "key": key,
            "exists": True,
            "sample_rate": int(sr),
            "channels": channels,
            "wav_duration": wav_dur,
            "dur_diff": abs(wav_dur - json_dur),
            "nonfinite_samples": nonfinite,
            "rms_dbfs": None,
            "peak": None,
            "clip_ratio": None,
            "silence_ratio": None,
            "dc_offset": None,
        }

    abs_x = np.abs(mono)
    peak = float(abs_x.max())
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
    clip_ratio = float((abs_x >= 0.999).mean())
    dc_offset = float(abs(float(np.mean(mono.astype(np.float64)))))

    # 50 ms frame silence ratio (RMS < -45 dBFS => amplitude < 10^(-45/20) = 0.0056234)
    frame_len = max(1, int(sr * 0.05))
    n_frames = n_samples // frame_len
    if n_frames > 0:
        frames = mono[: n_frames * frame_len].reshape(n_frames, frame_len).astype(np.float64)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        silence_ratio = float((frame_rms < 10.0 ** (-45.0 / 20.0)).mean())
    else:
        silence_ratio = 1.0 if rms_dbfs < -45.0 else 0.0

    return {
        "key": key,
        "exists": True,
        "sample_rate": int(sr),
        "channels": channels,
        "wav_duration": wav_dur,
        "dur_diff": abs(wav_dur - json_dur),
        "nonfinite_samples": 0,
        "rms_dbfs": rms_dbfs,
        "peak": peak,
        "clip_ratio": clip_ratio,
        "silence_ratio": silence_ratio,
        "dc_offset": dc_offset,
    }


def audit_single_run(
    run_dir: Path,
    source_records: dict[tuple[str, str], dict[str, Any]],
    max_wavs: int | None = None,
    wav_workers: int = 16,
) -> dict[str, Any]:
    cw_root = _resolve_chunkwise_root(run_dir)
    standard_dir = cw_root / "standard"
    published: dict[tuple[str, str], dict[str, Any]] = {}
    duplicate_ids: list[tuple[str, str]] = []

    if standard_dir.is_dir():
        for jsonl_path in sorted(standard_dir.glob("*.jsonl")):
            dataset = jsonl_path.stem
            with jsonl_path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    key = (dataset, str(rec["id"]))
                    if key in published:
                        duplicate_ids.append(key)
                    published[key] = rec

    logs_info = _parse_run_logs(run_dir)
    report = logs_info["report"]
    retry_errors_by_key = logs_info["retry_errors_by_key"]
    success_metrics_by_key = logs_info["success_metrics_by_key"]

    # Reliability & retry stats
    total_expected = len(source_records) if source_records else len(published)
    missing_keys = sorted(set(source_records.keys()) - set(published.keys())) if source_records else []
    extra_keys = sorted(set(published.keys()) - set(source_records.keys())) if source_records else []

    failure_reasons: Counter[str] = Counter()
    if report and isinstance(report.get("failures"), list):
        for fail in report["failures"]:
            failure_reasons[_categorize_error(str(fail.get("error", "")))] += 1

    retry_reasons: Counter[str] = Counter()
    retried_records = 0
    for key, errs in retry_errors_by_key.items():
        if errs:
            retried_records += 1
            for e in errs:
                retry_reasons[_categorize_error(str(e.get("error", "")))] += 1

    first_pass_count = 0
    for key in published:
        if key not in retry_errors_by_key:
            first_pass_count += 1

    # Per-record alignment, duration, pacing & text-integrity stats
    durations_all: list[float] = []
    durations_by_lang: dict[str, list[float]] = defaultdict(list)
    pacing_by_lang: dict[str, list[float]] = defaultdict(list)  # CN chars/s, EN words/s
    speech_span_ratios: list[float] = []
    chunk_counts: list[float] = []
    non_empty_chunk_ratios: list[float] = []
    overlap_chunk_ratios: list[float] = []
    speaker_turn_counts: list[float] = []
    repair_counts: list[float] = []
    repair_deltas_ms: list[float] = []
    records_with_repairs = 0

    integrity_errors = {
        "invalid_format_flag": 0,
        "not_ready_flag": 0,
        "audio_not_retained": 0,
        "text_roundtrip_mismatch": 0,
        "non_monotonic_chunks": 0,
        "premature_lt_5s": 0,
        "runaway_gt_280s": 0,
    }

    per_record_summary: dict[str, dict[str, Any]] = {}
    wav_tasks: list[tuple[tuple[str, str], Path, float]] = []

    for key in sorted(published.keys()):
        dataset, rec_id = key
        rec = published[key]
        lang = str(rec.get("language", "UNK"))
        dur = float(rec.get("audio_duration", 0.0))
        durations_all.append(dur)
        durations_by_lang[lang].append(dur)
        if dur < 5.0:
            integrity_errors["premature_lt_5s"] += 1
        if dur > 280.0:
            integrity_errors["runaway_gt_280s"] += 1

        if rec.get("valid_format") is not True:
            integrity_errors["invalid_format_flag"] += 1
        if rec.get("ready") is not True or rec.get("ready_reasons"):
            integrity_errors["not_ready_flag"] += 1
        if rec.get("audio_retained") is not True:
            integrity_errors["audio_not_retained"] += 1

        messages = rec.get("complete_content") or []
        chunks = rec.get("chunkwised_content") or []
        chunk_counts.append(float(len(chunks)))

        # Verify 100% speaker text round-trip integrity!
        for spk in (0, 1):
            expected_txt = "".join(str(m["text"]) for m in messages if m.get("people_id") == spk)
            projected_txt = "".join(str(c["content"][f"person_{spk}"]) for c in chunks)
            if projected_txt != expected_txt:
                integrity_errors["text_roundtrip_mismatch"] += 1
                break

        # Chunk speech/silence/speaker-turn metrics
        non_empty = 0
        overlap = 0
        turns = 0
        prev_spk: int | None = None
        last_speech_end = 0.0
        prev_cid = -1
        for c in chunks:
            cid = int(c.get("chunk_id", -1))
            if cid != prev_cid + 1:
                integrity_errors["non_monotonic_chunks"] += 1
            prev_cid = cid
            content = c.get("content") or {}
            p0 = bool(content.get("person_0"))
            p1 = bool(content.get("person_1"))
            if p0 or p1:
                non_empty += 1
                last_speech_end = float((c.get("time") or {}).get("time_end", 0.0))
            if p0 and p1:
                overlap += 1
            if p0 and not p1:
                if prev_spk is not None and prev_spk != 0:
                    turns += 1
                prev_spk = 0
            elif p1 and not p0:
                if prev_spk is not None and prev_spk != 1:
                    turns += 1
                prev_spk = 1

        if chunks:
            non_empty_chunk_ratios.append(non_empty / len(chunks))
            overlap_chunk_ratios.append(overlap / len(chunks))
        speaker_turn_counts.append(float(turns))
        if dur > 0:
            speech_span_ratios.append(min(1.0, last_speech_end / dur))
            units = _count_text_units(messages, lang)
            pacing_by_lang[lang].append(units / dur)

        # Alignment repairs
        repairs = rec.get("alignment_repairs") or []
        repair_counts.append(float(len(repairs)))
        max_rec_repair_ms = 0.0
        if repairs:
            records_with_repairs += 1
            for rep in repairs:
                orig = rep.get("original") or {}
                corr = rep.get("corrected") or {}
                delta_ms = max(
                    abs(float(corr.get("start_time", 0.0)) - float(orig.get("start_time", 0.0))),
                    abs(float(corr.get("end_time", 0.0)) - float(orig.get("end_time", 0.0))),
                ) * 1000.0
                repair_deltas_ms.append(delta_ms)
                max_rec_repair_ms = max(max_rec_repair_ms, delta_ms)

        audio_paths = rec.get("audio_path") or []
        if audio_paths:
            wav_path = _resolve_audio_path(cw_root, str(audio_paths[0]))
            wav_tasks.append((key, wav_path, dur))
        else:
            wav_tasks.append((key, Path("__MISSING__"), dur))

        per_record_summary[f"{dataset}/{rec_id}"] = {
            "language": lang,
            "duration": round(dur, 3),
            "chunks": len(chunks),
            "repairs": len(repairs),
            "max_repair_ms": round(max_rec_repair_ms, 2),
            "pacing": round(_count_text_units(messages, lang) / dur, 3) if dur > 0 else None,
            "speech_span_ratio": round(min(1.0, last_speech_end / dur), 4) if dur > 0 else None,
            "retries": len(retry_errors_by_key.get(key, [])),
        }

    # Acoustic sanity on WAVs
    if max_wavs is not None and len(wav_tasks) > max_wavs:
        step = max(1, len(wav_tasks) // max_wavs)
        wav_tasks_run = wav_tasks[::step][:max_wavs]
    else:
        wav_tasks_run = wav_tasks

    wav_results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=wav_workers) as pool:
        wav_results = list(pool.map(_analyze_wav, wav_tasks_run))

    wav_missing = 0
    wav_read_errors = 0
    bad_sr = 0
    bad_channels = 0
    nan_inf_files = 0
    dur_mismatch_files = 0
    clipped_files_gt_0_1pct = 0
    high_silence_files_gt_50pct = 0
    rms_list: list[float] = []
    peak_list: list[float] = []
    clip_list: list[float] = []
    silence_list: list[float] = []
    dc_list: list[float] = []

    for wr in wav_results:
        kstr = f"{wr['key'][0]}/{wr['key'][1]}"
        if not wr.get("exists"):
            wav_missing += 1
            continue
        if wr.get("read_error"):
            wav_read_errors += 1
            continue
        if wr.get("sample_rate") != 24000:
            bad_sr += 1
        if wr.get("channels") != 1:
            bad_channels += 1
        if wr.get("nonfinite_samples", 0) > 0:
            nan_inf_files += 1
            continue
        if wr.get("dur_diff", 0.0) > 1e-2:
            dur_mismatch_files += 1
        rms_list.append(float(wr["rms_dbfs"]))
        peak_list.append(float(wr["peak"]))
        clip_list.append(float(wr["clip_ratio"]))
        silence_list.append(float(wr["silence_ratio"]))
        dc_list.append(float(wr["dc_offset"]))
        if wr["clip_ratio"] > 0.001:
            clipped_files_gt_0_1pct += 1
        if wr["silence_ratio"] > 0.50:
            high_silence_files_gt_50pct += 1
        if kstr in per_record_summary:
            per_record_summary[kstr]["rms_dbfs"] = round(float(wr["rms_dbfs"]), 2)
            per_record_summary[kstr]["silence_ratio"] = round(float(wr["silence_ratio"]), 3)
            per_record_summary[kstr]["clip_ratio"] = round(float(wr["clip_ratio"]), 5)

    n_pub = len(published)
    return {
        "run_dir": str(run_dir),
        "reliability": {
            "expected_records": total_expected,
            "published_records": n_pub,
            "duplicate_ids": len(duplicate_ids),
            "missing_records": len(missing_keys),
            "extra_records": len(extra_keys),
            "final_success_rate": round(n_pub / total_expected, 4) if total_expected else None,
            "first_attempt_pass_rate": round(first_pass_count / total_expected, 4)
            if (total_expected and (retry_errors_by_key or success_metrics_by_key))
            else None,
            "retried_records": retried_records,
            "retry_rate": round(retried_records / total_expected, 4)
            if (total_expected and (retry_errors_by_key or success_metrics_by_key))
            else None,
            "failure_reasons": dict(failure_reasons),
            "retry_reasons": dict(retry_reasons),
            "wall_seconds": round(float(report["seconds"]), 2) if (report and "seconds" in report) else None,
        },
        "duration": {
            "all": _pcts(durations_all),
            "CN": _pcts(durations_by_lang.get("CN", [])),
            "EN": _pcts(durations_by_lang.get("EN", [])),
        },
        "pacing": {
            "CN_chars_per_sec": _pcts(pacing_by_lang.get("CN", [])),
            "EN_words_per_sec": _pcts(pacing_by_lang.get("EN", [])),
            "speech_span_ratio": _pcts(speech_span_ratios),
        },
        "alignment": {
            "records_with_repairs": records_with_repairs,
            "repair_record_rate": round(records_with_repairs / n_pub, 4) if n_pub else None,
            "repairs_per_record": _pcts(repair_counts),
            "repair_shift_ms": _pcts(repair_deltas_ms),
            "chunk_count": _pcts(chunk_counts),
            "non_empty_chunk_ratio": _pcts(non_empty_chunk_ratios),
            "overlap_chunk_ratio": _pcts(overlap_chunk_ratios),
            "speaker_turns": _pcts(speaker_turn_counts),
            "integrity_errors": integrity_errors,
        },
        "acoustics": {
            "wavs_checked": len(wav_results),
            "wav_missing": wav_missing,
            "wav_read_errors": wav_read_errors,
            "bad_sample_rate_not_24khz": bad_sr,
            "bad_channels_not_mono": bad_channels,
            "nan_inf_files": nan_inf_files,
            "wav_vs_json_dur_mismatch_gt_10ms": dur_mismatch_files,
            "clipped_files_gt_0_1pct": clipped_files_gt_0_1pct,
            "high_silence_files_gt_50pct": high_silence_files_gt_50pct,
            "rms_dbfs": _pcts(rms_list),
            "peak_amp": _pcts(peak_list),
            "clip_ratio": _pcts(clip_list),
            "silence_ratio": _pcts(silence_list),
            "dc_offset": _pcts(dc_list),
        },
        "per_record": per_record_summary,
    }


def compare_runs(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    hard_fails: list[str] = []
    warnings: list[str] = []

    # 1. Hard integrity gates on candidate
    ac = cand["acoustics"]
    ie = cand["alignment"]["integrity_errors"]
    if ac["nan_inf_files"] > 0:
        hard_fails.append(f"Candidate has {ac['nan_inf_files']} NaN/Inf WAV files")
    if ac["bad_sample_rate_not_24khz"] > 0:
        hard_fails.append(f"Candidate has {ac['bad_sample_rate_not_24khz']} non-24kHz WAVs")
    if ac["wav_missing"] > 0 or ac["wav_read_errors"] > 0:
        hard_fails.append(f"Candidate missing/unreadable WAVs: missing={ac['wav_missing']}, err={ac['wav_read_errors']}")
    if ie["text_roundtrip_mismatch"] > 0:
        hard_fails.append(f"Candidate has {ie['text_roundtrip_mismatch']} text round-trip mismatches")
    if ie["audio_not_retained"] > 0:
        hard_fails.append(f"Candidate has {ie['audio_not_retained']} records with audio_retained != True")
    if ie["invalid_format_flag"] > 0 or ie["not_ready_flag"] > 0:
        hard_fails.append(f"Candidate has invalid_format={ie['invalid_format_flag']} / not_ready={ie['not_ready_flag']}")
    if cand["reliability"]["duplicate_ids"] > 0:
        hard_fails.append(f"Candidate has {cand['reliability']['duplicate_ids']} duplicate IDs")

    # 2. Success rate comparison
    b_sr = base["reliability"]["final_success_rate"]
    c_sr = cand["reliability"]["final_success_rate"]
    if b_sr is not None and c_sr is not None and (b_sr - c_sr) > 0.02:
        hard_fails.append(f"Final success rate dropped: baseline={b_sr:.4f} -> candidate={c_sr:.4f}")

    # 3. Matched paired duration & KS comparison (CN and EN separately)
    matched_keys = sorted(set(base["per_record"].keys()) & set(cand["per_record"].keys()))
    paired_stats: dict[str, Any] = {"matched_count": len(matched_keys)}
    for lang in ("all", "CN", "EN"):
        b_durs = [
            base["per_record"][k]["duration"]
            for k in matched_keys
            if lang == "all" or base["per_record"][k]["language"] == lang
        ]
        c_durs = [
            cand["per_record"][k]["duration"]
            for k in matched_keys
            if lang == "all" or cand["per_record"][k]["language"] == lang
        ]
        if b_durs and c_durs:
            b_mean = float(np.mean(b_durs))
            c_mean = float(np.mean(c_durs))
            rel_shift = (c_mean - b_mean) / b_mean if b_mean > 0 else 0.0
            ks = _ks_2samp_stat(b_durs, c_durs)
            ratios = [c / b for b, c in zip(b_durs, c_durs) if b > 0]
            severe_short = sum(1 for r in ratios if r < 0.30)
            severe_long = sum(1 for r in ratios if r > 2.00)
            paired_stats[lang] = {
                "count": len(b_durs),
                "base_mean_s": round(b_mean, 3),
                "cand_mean_s": round(c_mean, 3),
                "rel_mean_shift_pct": round(rel_shift * 100.0, 2),
                "ks": ks,
                "severe_short_lt_0_3x": severe_short,
                "severe_long_gt_2_0x": severe_long,
            }
            # Tolerance scales gently for small N (e.g. dev_32 vs prod_512)
            fail_thresh = 0.08 if len(b_durs) >= 100 else 0.15
            warn_thresh = 0.04 if len(b_durs) >= 100 else 0.08
            if abs(rel_shift) > fail_thresh:
                hard_fails.append(
                    f"Duration mean drift ({lang}, n={len(b_durs)}): {rel_shift*100:+.2f}% (base={b_mean:.2f}s vs cand={c_mean:.2f}s)"
                )
            elif abs(rel_shift) > warn_thresh:
                warnings.append(
                    f"Duration mean shift ({lang}, n={len(b_durs)}): {rel_shift*100:+.2f}% (base={b_mean:.2f}s vs cand={c_mean:.2f}s)"
                )

    # 4. Pacing shift check (CN chars/s, EN words/s)
    for metric_key in ("CN_chars_per_sec", "EN_words_per_sec"):
        bm = base["pacing"][metric_key]["mean"]
        cm = cand["pacing"][metric_key]["mean"]
        n = cand["pacing"][metric_key]["count"]
        if bm and cm and bm > 0:
            shift = (cm - bm) / bm
            fail_thresh = 0.08 if n >= 100 else 0.15
            if abs(shift) > fail_thresh:
                hard_fails.append(f"Pacing drift {metric_key}: {shift*100:+.2f}% (base={bm:.3f} vs cand={cm:.3f})")

    # 5. Acoustic RMS / silence / clipping drift checks
    b_rms = base["acoustics"]["rms_dbfs"]["mean"]
    c_rms = cand["acoustics"]["rms_dbfs"]["mean"]
    if b_rms is not None and c_rms is not None and abs(c_rms - b_rms) > 2.5:
        hard_fails.append(f"RMS dBFS drift > 2.5 dB: base={b_rms:.2f} vs cand={c_rms:.2f}")
    elif b_rms is not None and c_rms is not None and abs(c_rms - b_rms) > 1.0:
        warnings.append(f"RMS dBFS shift > 1.0 dB: base={b_rms:.2f} vs cand={c_rms:.2f}")

    b_sil = base["acoustics"]["silence_ratio"]["mean"]
    c_sil = cand["acoustics"]["silence_ratio"]["mean"]
    if b_sil is not None and c_sil is not None and abs(c_sil - b_sil) > 0.08:
        hard_fails.append(f"Silence ratio drift > 8pp: base={b_sil:.3f} vs cand={c_sil:.3f}")

    # 6. Alignment repair rate check
    b_rep = base["alignment"]["repair_record_rate"]
    c_rep = cand["alignment"]["repair_record_rate"]
    if b_rep is not None and c_rep is not None and (c_rep - b_rep) > 0.08:
        warnings.append(f"Alignment repair record rate increased: base={b_rep:.3f} -> cand={c_rep:.3f}")

    verdict = "FAIL" if hard_fails else ("WARN" if warnings else "PASS")
    return {
        "verdict": verdict,
        "hard_fails": hard_fails,
        "warnings": warnings,
        "paired_duration": paired_stats,
    }


def _fmt(v: Any, suffix: str = "") -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.3f}{suffix}"
    return f"{v}{suffix}"


def _print_report(base: dict[str, Any] | None, cand: dict[str, Any], comp: dict[str, Any] | None, show_pairs: bool) -> None:
    print("=" * 88)
    if comp is not None:
        print(f"GATE 2 QUALITY A/B AUDIT VERDICT: {comp['verdict']}")
    else:
        print("GATE 2 STANDALONE QUALITY AUDIT")
    print("=" * 88)

    def row(label: str, bval: Any, cval: Any) -> None:
        if base is not None:
            print(f"{label:38s} | {str(bval):20s} | {str(cval):20s}")
        else:
            print(f"{label:38s} | {str(cval):20s}")

    if base is not None:
        print(f"{'Metric':38s} | {'Baseline':20s} | {'Candidate':20s}")
        print("-" * 88)
    else:
        print(f"{'Metric':38s} | {'Candidate':20s}")
        print("-" * 64)

    def g(d: dict[str, Any] | None, *keys: str) -> Any:
        if d is None:
            return None
        cur: Any = d
        for k in keys:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(k)
        return cur

    row("Published / Expected", f"{g(base,'reliability','published_records')}/{g(base,'reliability','expected_records')}", f"{g(cand,'reliability','published_records')}/{g(cand,'reliability','expected_records')}")
    row("Final success rate", _fmt(g(base, "reliability", "final_success_rate")), _fmt(g(cand, "reliability", "final_success_rate")))
    row("First-attempt pass rate", _fmt(g(base, "reliability", "first_attempt_pass_rate")), _fmt(g(cand, "reliability", "first_attempt_pass_rate")))
    row("Retry rate", _fmt(g(base, "reliability", "retry_rate")), _fmt(g(cand, "reliability", "retry_rate")))
    row("Duration ALL mean / p50 (s)", f"{_fmt(g(base,'duration','all','mean'))} / {_fmt(g(base,'duration','all','p50'))}", f"{_fmt(g(cand,'duration','all','mean'))} / {_fmt(g(cand,'duration','all','p50'))}")
    row("Duration ALL p10 / p90 / p99 (s)", f"{_fmt(g(base,'duration','all','p10'))}/{_fmt(g(base,'duration','all','p90'))}/{_fmt(g(base,'duration','all','p99'))}", f"{_fmt(g(cand,'duration','all','p10'))}/{_fmt(g(cand,'duration','all','p90'))}/{_fmt(g(cand,'duration','all','p99'))}")
    row("Duration CN mean / p50 (s)", f"{_fmt(g(base,'duration','CN','mean'))} / {_fmt(g(base,'duration','CN','p50'))}", f"{_fmt(g(cand,'duration','CN','mean'))} / {_fmt(g(cand,'duration','CN','p50'))}")
    row("Duration EN mean / p50 (s)", f"{_fmt(g(base,'duration','EN','mean'))} / {_fmt(g(base,'duration','EN','p50'))}", f"{_fmt(g(cand,'duration','EN','mean'))} / {_fmt(g(cand,'duration','EN','p50'))}")
    row("Pacing CN (chars/s mean)", _fmt(g(base, "pacing", "CN_chars_per_sec", "mean")), _fmt(g(cand, "pacing", "CN_chars_per_sec", "mean")))
    row("Pacing EN (words/s mean)", _fmt(g(base, "pacing", "EN_words_per_sec", "mean")), _fmt(g(cand, "pacing", "EN_words_per_sec", "mean")))
    row("Speech span ratio (mean)", _fmt(g(base, "pacing", "speech_span_ratio", "mean")), _fmt(g(cand, "pacing", "speech_span_ratio", "mean")))
    row("Align repair record rate", _fmt(g(base, "alignment", "repair_record_rate")), _fmt(g(cand, "alignment", "repair_record_rate")))
    row("Align repair p95 / max (ms)", f"{_fmt(g(base,'alignment','repair_shift_ms','p95'))} / {_fmt(g(base,'alignment','repair_shift_ms','max'))}", f"{_fmt(g(cand,'alignment','repair_shift_ms','p95'))} / {_fmt(g(cand,'alignment','repair_shift_ms','max'))}")
    row("Non-empty chunk ratio (mean)", _fmt(g(base, "alignment", "non_empty_chunk_ratio", "mean")), _fmt(g(cand, "alignment", "non_empty_chunk_ratio", "mean")))
    row("Speaker turns (mean)", _fmt(g(base, "alignment", "speaker_turns", "mean")), _fmt(g(cand, "alignment", "speaker_turns", "mean")))
    row("Text round-trip errors", g(base, "alignment", "integrity_errors", "text_roundtrip_mismatch"), g(cand, "alignment", "integrity_errors", "text_roundtrip_mismatch"))
    row("WAVs checked / missing / bad-SR", f"{g(base,'acoustics','wavs_checked')}/{g(base,'acoustics','wav_missing')}/{g(base,'acoustics','bad_sample_rate_not_24khz')}", f"{g(cand,'acoustics','wavs_checked')}/{g(cand,'acoustics','wav_missing')}/{g(cand,'acoustics','bad_sample_rate_not_24khz')}")
    row("NaN/Inf WAV files", g(base, "acoustics", "nan_inf_files"), g(cand, "acoustics", "nan_inf_files"))
    row("RMS dBFS mean / p10 / p90", f"{_fmt(g(base,'acoustics','rms_dbfs','mean'))}/{_fmt(g(base,'acoustics','rms_dbfs','p10'))}/{_fmt(g(base,'acoustics','rms_dbfs','p90'))}", f"{_fmt(g(cand,'acoustics','rms_dbfs','mean'))}/{_fmt(g(cand,'acoustics','rms_dbfs','p10'))}/{_fmt(g(cand,'acoustics','rms_dbfs','p90'))}")
    row("Silence ratio mean / p90", f"{_fmt(g(base,'acoustics','silence_ratio','mean'))} / {_fmt(g(base,'acoustics','silence_ratio','p90'))}", f"{_fmt(g(cand,'acoustics','silence_ratio','mean'))} / {_fmt(g(cand,'acoustics','silence_ratio','p90'))}")
    row("Clipped files (>0.1% samples)", g(base, "acoustics", "clipped_files_gt_0_1pct"), g(cand, "acoustics", "clipped_files_gt_0_1pct"))

    if comp is not None:
        print("-" * 88)
        for lang in ("all", "CN", "EN"):
            pd = comp["paired_duration"].get(lang)
            if pd:
                print(
                    f"Paired {lang:3s} (n={pd['count']:3d}): base={pd['base_mean_s']:.2f}s vs cand={pd['cand_mean_s']:.2f}s "
                    f"({pd['rel_mean_shift_pct']:+.2f}%), KS D={pd['ks']['D']} (p={pd['ks']['p_approx']}), "
                    f"short<0.3x={pd['severe_short_lt_0_3x']}, long>2.0x={pd['severe_long_gt_2_0x']}"
                )
        if comp["hard_fails"]:
            print("HARD FAILS:")
            for fmsg in comp["hard_fails"]:
                print(f"  [FAIL] {fmsg}")
        if comp["warnings"]:
            print("WARNINGS:")
            for wmsg in comp["warnings"]:
                print(f"  [WARN] {wmsg}")

    if show_pairs and base is not None:
        print("-" * 88)
        print("Per-Record Side-by-Side (Golden / Small Set):")
        for k in sorted(set(base["per_record"]) | set(cand["per_record"])):
            br = base["per_record"].get(k, {})
            cr = cand["per_record"].get(k, {})
            print(
                f"  {k:40s} [{br.get('language', cr.get('language'))}] "
                f"dur: {br.get('duration')}s -> {cr.get('duration')}s | "
                f"rms: {br.get('rms_dbfs')} -> {cr.get('rms_dbfs')} dBFS | "
                f"pace: {br.get('pacing')} -> {cr.get('pacing')} | "
                f"rep: {br.get('repairs')} -> {cr.get('repairs')}"
            )
    print("=" * 88)


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 2 Quality & Distributional Audit for MOSS-TTSD")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Frozen input dataset directory")
    parser.add_argument("--baseline-dir", type=Path, default=None, help="Baseline output directory (optional)")
    parser.add_argument("--candidate-dir", type=Path, required=True, help="Candidate/optimized output directory")
    parser.add_argument("--max-wavs", type=int, default=None, help="Optional cap on WAVs checked (default: ALL)")
    parser.add_argument("--wav-workers", type=int, default=16)
    parser.add_argument("--show-pairs", action="store_true", help="Print per-record side-by-side table (for golden_8)")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    source_records = _load_frozen_dataset(args.dataset_dir)
    cand_audit = audit_single_run(args.candidate_dir, source_records, args.max_wavs, args.wav_workers)
    base_audit = (
        audit_single_run(args.baseline_dir, source_records, args.max_wavs, args.wav_workers)
        if args.baseline_dir is not None
        else None
    )
    comp = compare_runs(base_audit, cand_audit) if base_audit is not None else None

    _print_report(base_audit, cand_audit, comp, show_pairs=args.show_pairs)

    out_payload = {
        "dataset_dir": str(args.dataset_dir) if args.dataset_dir else None,
        "baseline": {k: v for k, v in base_audit.items() if k != "per_record"} if base_audit else None,
        "candidate": {k: v for k, v in cand_audit.items() if k != "per_record"},
        "comparison": comp,
    }
    if args.show_pairs:
        out_payload["baseline_per_record"] = base_audit["per_record"] if base_audit else None
        out_payload["candidate_per_record"] = cand_audit["per_record"]

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False))
        print(f"Saved JSON audit report to {args.json_out}")

    if comp is not None:
        return 0 if comp["verdict"] != "FAIL" else 1
    # Standalone fail check
    ac = cand_audit["acoustics"]
    ie = cand_audit["alignment"]["integrity_errors"]
    bad = (
        ac["nan_inf_files"] > 0
        or ac["bad_sample_rate_not_24khz"] > 0
        or ac["wav_missing"] > 0
        or ie["text_roundtrip_mismatch"] > 0
        or ie["audio_not_retained"] > 0
    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
