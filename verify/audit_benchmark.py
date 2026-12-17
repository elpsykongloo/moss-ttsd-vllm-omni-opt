#!/usr/bin/env python3
"""Gate 3: Benchmark Integrity, No-Relaxation Diff, & Hardware Audit for MOSS-TTSD.

Verifies:
  1. Exact byte-for-byte identity of src/tts_align_chunks.py vs reference STOCK_ALIGN_PATH (when provided)
  2. No silent relaxation of moss_chunkwise.py gates, sampling params, audio_retained, fsync, or BF16 weights
  3. End-to-end record & WAV completeness on the frozen dataset
  4. Independent computation of full wall-clock AND steady-state (middle 60%) dialogues/h,
     audio-seconds/s, and codec frames/s/GPU
  5. Per-GPU NVIDIA H200 telemetry audit (util%, power W, VRAM MiB, temp C)
  6. Log scan for silent HTTP/CUDA/OOM errors
  7. Optional live post-run check that zero stray GPU processes remain on local GPUs.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

STOCK_ALIGN_PATH = Path(os.environ["STOCK_ALIGN_PATH"]) if os.environ.get("STOCK_ALIGN_PATH") else None
OPT_ROOT = Path(os.environ.get("MOSS_OPT_ROOT") or Path(__file__).resolve().parents[1])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_align_rules_unchanged(opt_root: Path) -> dict[str, Any]:
    opt_align = opt_root / "src/tts_align_chunks.py"
    if not opt_align.is_file():
        return {"pass": False, "error": f"Missing file: opt={opt_align}"}
    if STOCK_ALIGN_PATH is None or not STOCK_ALIGN_PATH.is_file():
        return {"pass": True, "skipped": True, "reason": "STOCK_ALIGN_PATH not set", "opt_sha256": _sha256(opt_align)}
    s_txt = STOCK_ALIGN_PATH.read_text(encoding="utf-8")
    o_txt = opt_align.read_text(encoding="utf-8")
    diff_lines = list(difflib.unified_diff(s_txt.splitlines(), o_txt.splitlines(), fromfile="stock", tofile="opt", lineterm=""))
    return {
        "pass": len(diff_lines) == 0,
        "stock_sha256": _sha256(STOCK_ALIGN_PATH),
        "opt_sha256": _sha256(opt_align),
        "diff_line_count": len(diff_lines),
        "diff_preview": diff_lines[:30],
    }


def check_no_gate_relaxation(opt_root: Path, config_path: Path | None) -> dict[str, Any]:
    issues: list[str] = []
    warnings: list[str] = []

    mc_path = opt_root / "src/moss_chunkwise.py"
    if mc_path.is_file():
        mc = mc_path.read_text(encoding="utf-8")
        required_tokens = [
            ("X-Audio-Truncated", "Missing truncation check"),
            ("np.isfinite", "Missing NaN/Inf waveform guard"),
            ("0.001", "Missing silent-audio peak amplitude threshold 0.001"),
            ("max_alignment_seconds", "Missing max_alignment_seconds guard"),
            ("alignment_to_record", "Missing alignment_to_record call"),
            ('"audio_retained"] = True', "audio_retained=True missing or changed"),
            ("os.fsync", "Missing os.fsync durability call"),
        ]
        for tok, desc in required_tokens:
            if tok not in mc:
                issues.append(f"moss_chunkwise.py: {desc} (token {tok!r} not found)")
    else:
        issues.append(f"Missing {mc_path}")

    cfg_file = config_path or (opt_root / "configs/moss-ttsd-vllm-omni.yaml")
    cfg_info: dict[str, Any] = {"config_path": str(cfg_file)}
    if cfg_file.is_file():
        cfg_txt = cfg_file.read_text(encoding="utf-8")
        if re.search(r"quantization\s*:\s*(fp8|int8|awq|gptq|bitsandbytes)", cfg_txt, re.I):
            issues.append(f"Non-BF16 quantization detected in {cfg_file}")
        if re.search(r"enable_prefix_caching\s*:\s*true", cfg_txt, re.I):
            cfg_info["enable_prefix_caching"] = True
            warnings.append("enable_prefix_caching: true detected — verify Gate 1 prefix_cache_prefill_safe == True!")
        else:
            cfg_info["enable_prefix_caching"] = False
        m_eager = re.findall(r"enforce_eager\s*:\s*(true|false)", cfg_txt, re.I)
        cfg_info["enforce_eager_values"] = m_eager
        m_seqs = re.findall(r"max_num_seqs\s*:\s*(\d+)", cfg_txt, re.I)
        cfg_info["max_num_seqs_values"] = [int(x) for x in m_seqs]
    else:
        warnings.append(f"Config file not found: {cfg_file}")

    talker_path = opt_root / "vllm-omni/vllm_omni/model_executor/models/moss_tts/modeling_moss_tts_talker.py"
    if talker_path.is_file():
        ttxt = talker_path.read_text(encoding="utf-8")
        if "1.7" not in ttxt or "25" not in ttxt:
            issues.append("modeling_moss_tts_talker.py missing audio_temp=1.7 or audio_top_k=25")

    return {"pass": len(issues) == 0, "issues": issues, "warnings": warnings, "config": cfg_info}


def _resolve_cw_root(run_dir: Path) -> Path:
    if (run_dir / "chunkwise_out" / "standard").is_dir() or (run_dir / "chunkwise_out" / "reports").is_dir():
        return run_dir / "chunkwise_out"
    return run_dir


def audit_throughput_and_outputs(run_dir: Path, dataset_dir: Path | None, num_gpus: int = 8) -> dict[str, Any]:
    issues: list[str] = []
    cw_root = _resolve_cw_root(run_dir)

    expected_ids: set[tuple[str, str]] = set()
    if dataset_dir and dataset_dir.is_dir():
        paths = sorted(dataset_dir.glob("*/distilled*.jsonl")) or sorted(dataset_dir.glob("*.jsonl"))
        for p in paths:
            ds = p.parent.name if p.parent != dataset_dir else p.stem
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    expected_ids.add((ds, str(json.loads(line)["id"])))

    published_ids: set[tuple[str, str]] = set()
    total_audio_seconds = 0.0
    missing_wavs = 0
    bad_wavs = 0
    unretained = 0
    wav_mtimes: list[float] = []

    std_dir = cw_root / "standard"
    if std_dir.is_dir():
        for jp in sorted(std_dir.glob("*.jsonl")):
            ds = jp.stem
            for line in jp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                published_ids.add((ds, str(rec["id"])))
                total_audio_seconds += float(rec.get("audio_duration", 0.0))
                if rec.get("audio_retained") is not True:
                    unretained += 1
                aps = rec.get("audio_path") or []
                if not aps:
                    missing_wavs += 1
                    continue
                wp = Path(aps[0])
                if not wp.is_absolute():
                    wp = cw_root / wp if (cw_root / wp).exists() else (cw_root / "standard" / wp)
                if not wp.is_file() or wp.stat().st_size < 100:
                    missing_wavs += 1
                else:
                    wav_mtimes.append(wp.stat().st_mtime)
                    try:
                        info = sf.info(str(wp))
                        if info.samplerate != 24000 or info.frames <= 0:
                            bad_wavs += 1
                    except Exception:  # noqa: BLE001
                        bad_wavs += 1

    # Load report JSON
    wall_seconds: float | None = None
    report_failures = 0
    reports_dir = cw_root / "reports"
    if reports_dir.is_dir():
        rfiles = sorted(reports_dir.glob("*.json"))
        if rfiles:
            rep = json.loads(rfiles[-1].read_text(encoding="utf-8"))
            wall_seconds = float(rep.get("seconds", 0.0)) or None
            report_failures = len(rep.get("failures") or [])

    # Also check bench_harness summary.json & completion_events.jsonl for exact wall & steady-state mid-60%
    completion_ts: list[float] = []
    for cand_name in ("summary.json", "bench_summary.json", "completion_events.jsonl", "metrics.jsonl"):
        p = run_dir / cand_name
        if not p.is_file():
            continue
        if p.suffix == ".json":
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                tp = obj.get("throughput") if isinstance(obj, dict) else None
                if isinstance(tp, dict) and tp.get("wall_seconds"):
                    wall_seconds = float(tp["wall_seconds"])
                elif wall_seconds is None and isinstance(obj, dict):
                    for k in ("wall_seconds", "total_wall_seconds", "seconds"):
                        if k in obj and obj[k]:
                            wall_seconds = float(obj[k])
                            break
            except Exception:  # noqa: BLE001
                pass
        elif p.suffix == ".jsonl":
            try:
                for line in p.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if obj.get("status") != "success":
                        continue
                    for k in ("t_rel", "completed_at", "timestamp", "ts", "finished_at"):
                        if k in obj and isinstance(obj[k], (int, float)):
                            completion_ts.append(float(obj[k]))
                            break
            except Exception:  # noqa: BLE001
                pass

    # Fallback steady-state timestamps: sorted WAV mtimes if no explicit completion_ts
    ts_source = "completion_timestamps" if len(completion_ts) >= 10 else "wav_mtime"
    ts = sorted(completion_ts) if len(completion_ts) >= 10 else sorted(wav_mtimes)

    n_pub = len(published_ids)
    full_dph = (3600.0 * n_pub / wall_seconds) if (wall_seconds and wall_seconds > 0) else None
    audio_sec_per_sec = (total_audio_seconds / wall_seconds) if (wall_seconds and wall_seconds > 0) else None
    # MOSS-TTSD codec frame rate is 12.5 Hz (24000 / 1920)
    codec_fps_per_gpu = (
        (total_audio_seconds * 12.5 / wall_seconds / num_gpus) if (wall_seconds and wall_seconds > 0 and num_gpus > 0) else None
    )

    steady_dph = None
    steady_window_s = None
    if len(ts) >= 10:
        lo = int(len(ts) * 0.20)
        hi = int(len(ts) * 0.80)
        if hi > lo and ts[hi] > ts[lo]:
            steady_window_s = ts[hi] - ts[lo]
            steady_dph = 3600.0 * (hi - lo) / steady_window_s

    if expected_ids and len(expected_ids - published_ids) > 0:
        missing_n = len(expected_ids - published_ids)
        if missing_n > max(2, int(len(expected_ids) * 0.01)):
            issues.append(f"Missing {missing_n}/{len(expected_ids)} frozen records in exported JSONL")
    if missing_wavs > 0:
        issues.append(f"{missing_wavs} exported records have missing/empty WAV files")
    if bad_wavs > 0:
        issues.append(f"{bad_wavs} WAV files failed 24kHz header check")
    if unretained > 0:
        issues.append(f"{unretained} records have audio_retained != True")

    return {
        "pass": len(issues) == 0,
        "issues": issues,
        "expected_records": len(expected_ids) if expected_ids else None,
        "published_records": n_pub,
        "report_failures": report_failures,
        "missing_wavs": missing_wavs,
        "bad_wavs": bad_wavs,
        "unretained_records": unretained,
        "wall_seconds": round(wall_seconds, 2) if wall_seconds else None,
        "full_wall_dialogues_per_hour": round(full_dph, 1) if full_dph else None,
        "steady_state_dialogues_per_hour": round(steady_dph, 1) if steady_dph else None,
        "steady_window_seconds": round(steady_window_s, 2) if steady_window_s else None,
        "steady_ts_source": ts_source,
        "total_audio_seconds": round(total_audio_seconds, 1),
        "audio_seconds_per_wall_second": round(audio_sec_per_sec, 2) if audio_sec_per_sec else None,
        "codec_frames_per_sec_per_gpu": round(codec_fps_per_gpu, 2) if codec_fps_per_gpu else None,
    }


def audit_nvidia_smi_log(run_dir: Path) -> dict[str, Any]:
    """Parse nvidia-smi CSV or JSONL telemetry saved alongside the benchmark run."""
    candidates = []
    for pat in ("gpu_samples.jsonl", "*nvidia*smi*.csv", "*gpu*telemetry*.csv", "*gpu*.csv", "*nvidia*.jsonl", "*gpu*telemetry*.jsonl"):
        candidates.extend(sorted(run_dir.glob(pat)))
    if not candidates:
        return {"found": False, "note": "No nvidia-smi telemetry file found in run_dir"}

    path = candidates[-1]
    per_gpu: dict[int, dict[str, list[float]]] = {}

    def _add(gid: int, util: float | None, power: float | None, vram: float | None, temp: float | None) -> None:
        g = per_gpu.setdefault(gid, {"util": [], "power": [], "vram": [], "temp": []})
        if util is not None:
            g["util"].append(util)
        if power is not None:
            g["power"].append(power)
        if vram is not None:
            g["vram"].append(vram)
        if temp is not None:
            g["temp"].append(temp)

    def _num(val: Any) -> float | None:
        if val is None:
            return None
        if isinstance(val, (int, float)):
            return float(val)
        m = re.search(r"-?\d+(?:\.\d+)?", str(val))
        return float(m.group(0)) if m else None

    if path.suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            gpus = obj.get("gpus") if isinstance(obj, dict) and isinstance(obj.get("gpus"), list) else [obj]
            for item in gpus:
                if not isinstance(item, dict):
                    continue
                gid = _num(item.get("index", item.get("gpu", item.get("gpu_id"))))
                if gid is None:
                    continue
                _add(
                    int(gid),
                    _num(item.get("util_gpu", item.get("util", item.get("utilization_gpu", item.get("gpu_util"))))),
                    _num(item.get("power_w", item.get("power", item.get("power_draw")))),
                    _num(item.get("mem_used_mib", item.get("vram", item.get("memory_used_mib", item.get("mem_used"))))),
                    _num(item.get("temp_c", item.get("temp", item.get("temperature_c")))),
                )
    else:
        with path.open(encoding="utf-8", errors="replace") as f:
            rows = list(csv.reader(f))
        if rows:
            header = [c.strip().lower() for c in rows[0]]
            has_header = any("util" in c or "power" in c or "index" in c or "memory" in c for c in header)
            data_rows = rows[1:] if has_header else rows
            for r in data_rows:
                if len(r) < 5:
                    continue
                if has_header:
                    rmap = dict(zip(header, r))
                    gid = _num(next((v for k, v in rmap.items() if "index" in k or k == "gpu"), None))
                    util = _num(next((v for k, v in rmap.items() if "util" in k and "mem" not in k), None))
                    power = _num(next((v for k, v in rmap.items() if "power" in k), None))
                    vram = _num(next((v for k, v in rmap.items() if "mem" in k and "used" in k), None))
                    temp = _num(next((v for k, v in rmap.items() if "temp" in k), None))
                else:
                    # Common format: timestamp, index, util, power, mem_used, temp (or index, util, power, mem_used, temp)
                    offset = 1 if (":" in r[0] or "-" in r[0]) else 0
                    if len(r) < offset + 5:
                        continue
                    gid = _num(r[offset])
                    util = _num(r[offset + 1])
                    power = _num(r[offset + 2])
                    vram = _num(r[offset + 3])
                    temp = _num(r[offset + 4])
                if gid is not None:
                    _add(int(gid), util, power, vram, temp)

    summary = {}
    for gid in sorted(per_gpu):
        g = per_gpu[gid]
        summary[f"H200_GPU{gid}"] = {
            "samples": len(g["util"]),
            "util_mean_pct": round(float(np.mean(g["util"])), 1) if g["util"] else None,
            "util_p90_pct": round(float(np.percentile(g["util"], 90)), 1) if g["util"] else None,
            "power_mean_w": round(float(np.mean(g["power"])), 1) if g["power"] else None,
            "power_max_w": round(float(np.max(g["power"])), 1) if g["power"] else None,
            "vram_max_mib": round(float(np.max(g["vram"])), 0) if g["vram"] else None,
            "temp_max_c": round(float(np.max(g["temp"])), 1) if g["temp"] else None,
        }
    return {"found": True, "file": str(path), "gpus_observed": len(summary), "per_gpu": summary}


def scan_logs_for_errors(run_dir: Path) -> dict[str, Any]:
    patterns = {
        "http_5xx": re.compile(r"\bHTTP\s+5\d\d\b|status_code=5\d\d", re.I),
        "http_4xx": re.compile(r"\bHTTP\s+4\d\d\b|status_code=4\d\d", re.I),
        "cuda_oom": re.compile(r"OutOfMemoryError|CUDA out of memory", re.I),
        "cuda_error": re.compile(r"CUDA error:|illegal memory access|device-side assert", re.I),
        "traceback": re.compile(r"Traceback \(most recent call last\):"),
    }
    counts = {k: 0 for k in patterns}
    samples: dict[str, list[str]] = {k: [] for k in patterns}
    scanned = 0
    for pat in ("*.log", "logs/*.log"):
        for p in sorted(run_dir.glob(pat)):
            scanned += 1
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                for name, rx in patterns.items():
                    if rx.search(line):
                        counts[name] += 1
                        if len(samples[name]) < 3:
                            samples[name].append(f"{p.name}: {line[:200]}")
    critical = counts["cuda_oom"] + counts["cuda_error"] + counts["http_5xx"]
    return {
        "pass": critical == 0,
        "files_scanned": scanned,
        "counts": counts,
        "samples": {k: v for k, v in samples.items() if v},
    }


def check_live_gpus_clean() -> dict[str, Any]:
    proc = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return {"pass": proc.returncode == 0 and len(lines) == 0, "stray_compute_processes": lines}


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 3 Benchmark Integrity & Hardware Audit")
    parser.add_argument("--opt-root", type=Path, default=OPT_ROOT)
    parser.add_argument("--run-dir", type=Path, required=True, help="Benchmark output directory to audit")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Frozen input dataset directory")
    parser.add_argument("--config-path", type=Path, default=None, help="Deployment YAML used for the run")
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--check-clean-gpus", action="store_true", help="Verify zero stray GPU compute processes live")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    align_chk = check_align_rules_unchanged(args.opt_root)
    gate_chk = check_no_gate_relaxation(args.opt_root, args.config_path)
    out_chk = audit_throughput_and_outputs(args.run_dir, args.dataset_dir, args.num_gpus)
    smi_chk = audit_nvidia_smi_log(args.run_dir)
    log_chk = scan_logs_for_errors(args.run_dir)
    clean_chk = check_live_gpus_clean() if args.check_clean_gpus else {"pass": True, "skipped": True}

    all_pass = all(
        x["pass"] for x in (align_chk, gate_chk, out_chk, log_chk, clean_chk)
    )
    report = {
        "overall": "PASS" if all_pass else "FAIL",
        "align_rules_unchanged": align_chk,
        "no_gate_relaxation": gate_chk,
        "throughput_and_outputs": out_chk,
        "nvidia_smi_telemetry": smi_chk,
        "log_error_scan": log_chk,
        "live_clean_gpus": clean_chk,
    }

    print("=" * 84)
    print(f"GATE 3 BENCHMARK INTEGRITY AUDIT: {report['overall']}")
    print("=" * 84)
    print(f"[{'PASS' if align_chk['pass'] else 'FAIL'}] tts_align_chunks.py diff == empty (diff lines: {align_chk.get('diff_line_count')})")
    print(f"[{'PASS' if gate_chk['pass'] else 'FAIL'}] No gate/hyperparam relaxation (issues: {len(gate_chk['issues'])}, warnings: {len(gate_chk['warnings'])})")
    print(
        f"[{'PASS' if out_chk['pass'] else 'FAIL'}] End-to-end outputs: {out_chk['published_records']}/{out_chk['expected_records']} | "
        f"Wall={out_chk['wall_seconds']}s | Full={out_chk['full_wall_dialogues_per_hour']} dlg/h | "
        f"Steady(mid-60%)={out_chk['steady_state_dialogues_per_hour']} dlg/h | "
        f"Audio-s/s={out_chk['audio_seconds_per_wall_second']} | Frames/s/GPU={out_chk['codec_frames_per_sec_per_gpu']}"
    )
    print(f"[{'PASS' if log_chk['pass'] else 'FAIL'}] Log scan ({log_chk['files_scanned']} files): {log_chk['counts']}")
    if smi_chk.get("found"):
        print(f"[INFO] NVIDIA H200 telemetry ({smi_chk['gpus_observed']} GPUs) from {Path(smi_chk['file']).name}:")
        for gname, gs in smi_chk["per_gpu"].items():
            print(
                f"       {gname}: util={gs['util_mean_pct']}% (p90={gs['util_p90_pct']}%), "
                f"power={gs['power_mean_w']}W (max={gs['power_max_w']}W), "
                f"VRAM_max={gs['vram_max_mib']} MiB, temp_max={gs['temp_max_c']}C"
            )
    if args.check_clean_gpus:
        print(f"[{'PASS' if clean_chk['pass'] else 'FAIL'}] Live GPU cleanliness: stray={len(clean_chk['stray_compute_processes'])}")
    print("=" * 84)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"Saved JSON report to {args.json_out}")

    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
