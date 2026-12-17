#!/usr/bin/env python3
"""Reusable end-to-end MOSS-TTSD + ForcedAlign chunkwise benchmark harness."""

import argparse
import collections
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("MOSS_OPT_ROOT") or Path(__file__).resolve().parent)
CODEC_HZ = 12.5  # MOSS-Audio-Tokenizer: 24000 Hz / 1920 downsample = 12.5 frames/s
SPEAKER_TWO_CN_REF = os.environ.get("SPEAKER_TWO_CN_REFERENCE_ID", "speaker-two-cn")
SPEAKER_TWO_EN_REF = os.environ.get("SPEAKER_TWO_EN_REFERENCE_ID", "speaker-two-en")


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (s[c] - s[f]) * (k - f)


def summarize_dist(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "p10": None, "p50": None, "p90": None, "p95": None, "p99": None, "min": None, "max": None}
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 4),
        "p10": round(percentile(values, 10.0), 4),
        "p50": round(percentile(values, 50.0), 4),
        "p90": round(percentile(values, 90.0), 4),
        "p95": round(percentile(values, 95.0), 4),
        "p99": round(percentile(values, 99.0), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def check_health(urls: list[str], timeout: float = 10.0) -> None:
    for url in urls:
        health_url = url.rstrip("/") + "/health"
        try:
            with urllib.request.urlopen(health_url, timeout=timeout) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Health check failed for {health_url}: HTTP {resp.status}")
        except Exception as exc:
            raise RuntimeError(f"Health check failed for {health_url}: {exc}") from exc


class GpuSampler:
    def __init__(self, gpu_indices: list[int], interval: float, out_path: Path, t0: float):
        self.gpu_indices = set(gpu_indices)
        self.interval = interval
        self.out_path = out_path
        self.t0 = t0
        self.stop_event = threading.Event()
        self.samples: list[dict] = []
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self._thread.join(timeout=10.0)

    def _query_once(self) -> dict | None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,utilization.memory,power.draw,memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0, check=True)
        except Exception:
            return None
        ts_rel = time.perf_counter() - self.t0
        gpus = []
        for line in proc.stdout.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 7:
                continue
            try:
                idx = int(parts[0])
                if idx not in self.gpu_indices:
                    continue
                gpus.append(
                    {
                        "index": idx,
                        "util_gpu": float(parts[1]),
                        "util_mem": float(parts[2]),
                        "power_w": float(parts[3]),
                        "mem_used_mib": float(parts[4]),
                        "mem_total_mib": float(parts[5]),
                        "temp_c": float(parts[6]),
                    }
                )
            except ValueError:
                continue
        return {"t_rel": round(ts_rel, 3), "epoch": round(time.time(), 3), "gpus": gpus}

    def _run(self) -> None:
        with self.out_path.open("w", encoding="utf-8") as f:
            while not self.stop_event.is_set():
                sample = self._query_once()
                if sample is not None:
                    self.samples.append(sample)
                    f.write(json.dumps(sample) + "\n")
                    f.flush()
                self.stop_event.wait(self.interval)


def summarize_gpu_samples(samples: list[dict], t_start: float | None = None, t_end: float | None = None) -> dict:
    filtered = [
        s
        for s in samples
        if (t_start is None or s["t_rel"] >= t_start) and (t_end is None or s["t_rel"] <= t_end)
    ]
    if not filtered:
        return {"sample_count": 0, "aggregate": {}, "per_gpu": {}}

    by_gpu: dict[int, dict[str, list[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    all_fields: dict[str, list[float]] = collections.defaultdict(list)
    total_power_series: list[float] = []

    for s in filtered:
        p_sum = 0.0
        for g in s["gpus"]:
            idx = g["index"]
            for key in ("util_gpu", "util_mem", "power_w", "mem_used_mib", "temp_c"):
                by_gpu[idx][key].append(g[key])
                all_fields[key].append(g[key])
            p_sum += g["power_w"]
        if s["gpus"]:
            total_power_series.append(p_sum)

    per_gpu = {}
    for idx in sorted(by_gpu):
        per_gpu[str(idx)] = {
            "util_gpu_mean": round(statistics.mean(by_gpu[idx]["util_gpu"]), 1),
            "util_gpu_p90": round(percentile(by_gpu[idx]["util_gpu"], 90.0), 1),
            "power_w_mean": round(statistics.mean(by_gpu[idx]["power_w"]), 1),
            "power_w_max": round(max(by_gpu[idx]["power_w"]), 1),
            "mem_used_mib_mean": round(statistics.mean(by_gpu[idx]["mem_used_mib"]), 0),
            "mem_used_mib_max": round(max(by_gpu[idx]["mem_used_mib"]), 0),
            "temp_c_mean": round(statistics.mean(by_gpu[idx]["temp_c"]), 1),
            "temp_c_max": round(max(by_gpu[idx]["temp_c"]), 1),
        }

    aggregate = {
        "util_gpu_mean": round(statistics.mean(all_fields["util_gpu"]), 1),
        "util_gpu_p50": round(percentile(all_fields["util_gpu"], 50.0), 1),
        "util_gpu_p90": round(percentile(all_fields["util_gpu"], 90.0), 1),
        "power_w_per_gpu_mean": round(statistics.mean(all_fields["power_w"]), 1),
        "power_w_per_gpu_max": round(max(all_fields["power_w"]), 1),
        "power_w_total_mean": round(statistics.mean(total_power_series), 1) if total_power_series else None,
        "mem_used_mib_mean": round(statistics.mean(all_fields["mem_used_mib"]), 0),
        "mem_used_mib_max": round(max(all_fields["mem_used_mib"]), 0),
        "temp_c_mean": round(statistics.mean(all_fields["temp_c"]), 1),
        "temp_c_max": round(max(all_fields["temp_c"]), 1),
    }
    return {"sample_count": len(filtered), "aggregate": aggregate, "per_gpu": per_gpu}


def parse_exported_records(output_dir: Path) -> dict:
    std_dir = output_dir / "standard"
    exported = 0
    records_with_repairs = 0
    total_repairs = 0
    repair_deltas_ms: list[float] = []
    chunk_counts: list[float] = []
    durations_all: list[float] = []
    durations_cn: list[float] = []
    durations_en: list[float] = []
    audio_retained_true = 0
    audio_retained_false = 0
    audio_files_verified = 0
    audio_files_missing = 0
    audio_total_bytes = 0
    flac_verified = 0
    wav_verified = 0

    for jsonl_path in sorted(std_dir.glob("*.jsonl")):
        with jsonl_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                exported += 1
                dur = float(rec.get("audio_duration", 0.0))
                durations_all.append(dur)
                if rec.get("language") == "CN":
                    durations_cn.append(dur)
                elif rec.get("language") == "EN":
                    durations_en.append(dur)
                chunks = rec.get("chunkwised_content", [])
                chunk_counts.append(len(chunks))
                repairs = rec.get("alignment_repairs", [])
                if repairs:
                    records_with_repairs += 1
                    total_repairs += len(repairs)
                    for r in repairs:
                        orig = r.get("original", {})
                        corr = r.get("corrected", {})
                        diff_ms = (
                            max(
                                abs(float(corr.get("start_time", 0.0)) - float(orig.get("start_time", 0.0))),
                                abs(float(corr.get("end_time", 0.0)) - float(orig.get("end_time", 0.0))),
                            )
                            * 1000.0
                        )
                        repair_deltas_ms.append(diff_ms)
                retained = rec.get("audio_retained")
                if retained is True:
                    audio_retained_true += 1
                    audio_paths = rec.get("audio_path", [])
                    if isinstance(audio_paths, list) and audio_paths:
                        audio_p = output_dir / audio_paths[0]
                        if audio_p.is_file() and audio_p.stat().st_size > 44:
                            audio_files_verified += 1
                            audio_total_bytes += audio_p.stat().st_size
                            suf = audio_p.suffix.lower()
                            if suf == ".flac":
                                flac_verified += 1
                            elif suf == ".wav":
                                wav_verified += 1
                        else:
                            audio_files_missing += 1
                    else:
                        audio_files_missing += 1
                elif retained is False:
                    audio_retained_false += 1

    disk_flac = 0
    disk_wav = 0
    disk_other = 0
    disk_bytes = 0
    audio_root = std_dir / "audio"
    if audio_root.is_dir():
        for p in audio_root.rglob("*"):
            if not p.is_file():
                continue
            disk_bytes += p.stat().st_size
            suf = p.suffix.lower()
            if suf == ".flac":
                disk_flac += 1
            elif suf == ".wav":
                disk_wav += 1
            else:
                disk_other += 1

    return {
        "exported_records": exported,
        "audio_retained_true": audio_retained_true,
        "audio_retained_false": audio_retained_false,
        "audio_files_verified": audio_files_verified,
        "audio_files_missing": audio_files_missing,
        "audio_total_mb": round(audio_total_bytes / (1024 * 1024), 2),
        "flac_verified": flac_verified,
        "wav_verified": wav_verified,
        "wav_missing": audio_files_missing,
        "wav_total_mb": round(audio_total_bytes / (1024 * 1024), 2),
        "disk_audio_files": {
            "flac": disk_flac,
            "wav": disk_wav,
            "other": disk_other,
            "total": disk_flac + disk_wav + disk_other,
            "total_mb": round(disk_bytes / (1024 * 1024), 2),
        },
        "records_with_repairs": records_with_repairs,
        "repair_record_rate": round(records_with_repairs / exported, 4) if exported else None,
        "total_repairs": total_repairs,
        "repairs_per_record": round(total_repairs / exported, 4) if exported else None,
        "repair_delta_ms": summarize_dist(repair_deltas_ms),
        "chunks_per_record": summarize_dist(chunk_counts),
        "duration_all_s": summarize_dist(durations_all),
        "duration_cn_s": summarize_dist(durations_cn),
        "duration_en_s": summarize_dist(durations_en),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MOSS-TTSD chunkwise end-to-end benchmark harness")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--split", choices=["golden_8", "dev_32", "prod_512", "prod_2048", "ab_sampling_128"], default="prod_512")
    parser.add_argument("--input-root", type=Path, default=None)
    parser.add_argument("--tts-url", default="http://127.0.0.1:8091")
    parser.add_argument("--align-url", default="http://127.0.0.1:8092")
    parser.add_argument("--ref-audio-mode", choices=["base64", "file"], default=None)
    parser.add_argument(
        "--retain-audio",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Retain lossless 24 kHz PCM_16 FLAC audio under standard/audio/ (default: False).",
    )
    parser.add_argument("--model-name", default="moss-ttsd")
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--flush-every", type=int, default=10)
    parser.add_argument("--deployment-config", type=Path, default=ROOT / "configs/moss-ttsd-vllm-omni.yaml")
    parser.add_argument("--temporary-root", type=Path, default=ROOT / ".cache/tmp/moss-chunkwise-bench")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--tts-temperature", type=float, default=1.1)
    parser.add_argument("--tts-top-p", type=float, default=0.9)
    parser.add_argument("--tts-top-k", type=int, default=50)
    parser.add_argument("--audio-temperature", type=float, default=None)
    parser.add_argument("--audio-top-p", type=float, default=None)
    parser.add_argument("--audio-top-k", type=int, default=None)
    parser.add_argument("--audio-repetition-penalty", type=float, default=None)
    parser.add_argument("--max-alignment-seconds", type=float, default=300)
    parser.add_argument("--request-timeout-seconds", type=float, default=1800)
    parser.add_argument("--retry-attempts", type=int, default=3)
    parser.add_argument("--retry-delay-seconds", type=float, default=1)
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--gpu-indices", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--sample-interval", type=float, default=2.0)
    parser.add_argument("--stock-vllm-omni", action="store_true")
    parser.add_argument("--label", default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--extra-chunkwise-args", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()

    input_root = args.input_root.resolve() if args.input_root else (ROOT / "bench_data" / args.split).resolve()
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input root not found: {input_root}")

    run_dir = ROOT / "bench_results" / args.run_name
    if run_dir.exists():
        if args.overwrite:
            shutil.rmtree(run_dir)
        else:
            raise FileExistsError(f"Run directory already exists: {run_dir} (pass --overwrite to replace)")
    run_dir.mkdir(parents=True, exist_ok=True)
    chunkwise_out = run_dir / "chunkwise_out"
    chunkwise_out.mkdir(parents=True, exist_ok=True)
    args.temporary_root.mkdir(parents=True, exist_ok=True)

    # Pre-flight health checks (supports comma-separated TTS URLs for future multi-instance serving)
    tts_urls = [u.strip() for u in args.tts_url.split(",") if u.strip()]
    align_urls = [u.strip() for u in args.align_url.split(",") if u.strip()]
    check_health(tts_urls + align_urls)

    gpu_indices = [int(x.strip()) for x in args.gpu_indices.split(",") if x.strip()]
    python_bin = str(ROOT / ".venv-moss/bin/python")
    cmd = [
        python_bin,
        "-u",
        "-m",
        "src.moss_chunkwise",
        "--input-root",
        str(input_root),
        "--datasets",
        "--output-path",
        str(chunkwise_out),
        "--reference-root",
        str(ROOT / "data/tts-references"),
        "--speaker-two-cn-reference-id",
        SPEAKER_TWO_CN_REF,
        "--speaker-two-en-reference-id",
        SPEAKER_TWO_EN_REF,
        "--temporary-root",
        str(args.temporary_root),
        "--deployment-config",
        str(args.deployment_config),
        "--concurrency",
        str(args.concurrency),
        "--tts-url",
        args.tts_url,
        "--align-url",
        args.align_url,
        "--model-name",
        args.model_name,
        "--flush-every",
        str(args.flush_every),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--tts-temperature",
        str(args.tts_temperature),
        "--tts-top-p",
        str(args.tts_top_p),
        "--tts-top-k",
        str(args.tts_top_k),
        "--max-alignment-seconds",
        str(args.max_alignment_seconds),
        "--request-timeout-seconds",
        str(args.request_timeout_seconds),
        "--retry-attempts",
        str(args.retry_attempts),
        "--retry-delay-seconds",
        str(args.retry_delay_seconds),
        "--stale-run-age-seconds",
        "600",
        "--cleanup-interval-seconds",
        "600",
    ]
    if args.ref_audio_mode:
        cmd.extend(["--ref-audio-mode", args.ref_audio_mode])
    if args.audio_temperature is not None:
        cmd.extend(["--audio-temperature", str(args.audio_temperature)])
    if args.audio_top_p is not None:
        cmd.extend(["--audio-top-p", str(args.audio_top_p)])
    if args.audio_top_k is not None:
        cmd.extend(["--audio-top-k", str(args.audio_top_k)])
    if args.audio_repetition_penalty is not None:
        cmd.extend(["--audio-repetition-penalty", str(args.audio_repetition_penalty)])
    cmd.append("--retain-audio" if args.retain_audio else "--no-retain-audio")
    if args.extra_chunkwise_args:
        cmd.extend(args.extra_chunkwise_args)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["XDG_CACHE_HOME"] = str(ROOT / ".cache")
    env["PYTHONPYCACHEPREFIX"] = str(ROOT / ".cache/python")
    if args.stock_vllm_omni:
        env["MOSS_OPT_USE_STOCK_VLLM_OMNI"] = "1"

    t0 = time.perf_counter()
    started_epoch = time.time()
    sampler = GpuSampler(gpu_indices, args.sample_interval, run_dir / "gpu_samples.jsonl", t0)
    sampler.start()

    success_events: list[dict] = []
    error_events: list[dict] = []
    error_counts_by_key: dict[tuple[str, str], int] = collections.Counter()
    error_reasons: dict[str, int] = collections.Counter()
    report_meta: dict | None = None

    stdout_log = (run_dir / "chunkwise_stdout.log").open("w", encoding="utf-8")
    stderr_log = (run_dir / "chunkwise_stderr.log").open("w", encoding="utf-8")
    events_log = (run_dir / "completion_events.jsonl").open("w", encoding="utf-8")

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=stderr_log,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            t_rel = time.perf_counter() - t0
            stdout_log.write(raw_line)
            stdout_log.flush()
            line = raw_line.strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("status") == "success":
                obj["t_rel"] = round(t_rel, 4)
                key = (str(obj.get("dataset", "")), str(obj.get("id", "")))
                obj["attempts"] = 1 + error_counts_by_key.get(key, 0)
                success_events.append(obj)
                events_log.write(json.dumps(obj, ensure_ascii=False) + "\n")
                events_log.flush()
            elif "error" in obj and "attempt" in obj:
                obj["t_rel"] = round(t_rel, 4)
                key = (str(obj.get("dataset", "")), str(obj.get("id", "")))
                error_counts_by_key[key] += 1
                reason = str(obj["error"]).split(";")[0][:120]
                error_reasons[reason] += 1
                error_events.append(obj)
                events_log.write(json.dumps(obj, ensure_ascii=False) + "\n")
                events_log.flush()
            elif "report" in obj and "export" in obj:
                report_meta = obj
        exit_code = proc.wait()
    finally:
        wall_seconds = time.perf_counter() - t0
        sampler.stop()
        stdout_log.close()
        stderr_log.close()
        events_log.close()

    # Load moss_chunkwise native report
    native_report = None
    if report_meta and Path(report_meta["report"]).is_file():
        native_report = json.loads(Path(report_meta["report"]).read_text(encoding="utf-8"))
    else:
        rep_files = sorted((chunkwise_out / "reports").glob("*.json"))
        if rep_files:
            native_report = json.loads(rep_files[-1].read_text(encoding="utf-8"))

    native_seconds = float(native_report["seconds"]) if native_report else wall_seconds
    failures = native_report.get("failures", []) if native_report else []
    total_queued = (
        sum(int(v.get("queued", 0)) for v in native_report.get("counts", {}).values())
        if native_report
        else len(success_events) + len(failures)
    )

    n_succ = len(success_events)
    n_fail = len(failures)
    first_pass = sum(1 for e in success_events if e["attempts"] == 1)
    retried_succ = sum(1 for e in success_events if e["attempts"] > 1)

    total_audio_s = sum(float(e["duration"]) for e in success_events)
    wall_dph = (n_succ / wall_seconds * 3600.0) if wall_seconds > 0 else 0.0
    native_dph = (n_succ / native_seconds * 3600.0) if native_seconds > 0 else 0.0
    overall_audio_sps = (total_audio_s / wall_seconds) if wall_seconds > 0 else 0.0
    overall_frames_s_total = overall_audio_sps * CODEC_HZ
    overall_frames_s_per_gpu = overall_frames_s_total / args.num_gpus

    # Steady-state window: middle 60% completions (index 20% to 80%)
    steady = {
        "window_start_s": None,
        "window_end_s": None,
        "window_seconds": None,
        "records_in_window": 0,
        "dialogues_per_hour": None,
        "audio_seconds_per_s": None,
        "codec_frames_per_s_total": None,
        "codec_frames_per_s_per_gpu": None,
    }
    if n_succ >= 5:
        ordered = sorted(success_events, key=lambda e: e["t_rel"])
        i0 = int(0.20 * n_succ)
        i1 = max(i0 + 1, int(0.80 * n_succ) - 1)
        t_s = ordered[i0]["t_rel"]
        t_e = ordered[i1]["t_rel"]
        dt = t_e - t_s
        n_mid = i1 - i0
        mid_audio = sum(float(e["duration"]) for e in ordered[i0 + 1 : i1 + 1])
        if dt > 0:
            ss_dph = n_mid / dt * 3600.0
            ss_audio_sps = mid_audio / dt
            ss_frames_total = ss_audio_sps * CODEC_HZ
            steady = {
                "window_start_s": round(t_s, 3),
                "window_end_s": round(t_e, 3),
                "window_seconds": round(dt, 3),
                "records_in_window": n_mid,
                "dialogues_per_hour": round(ss_dph, 1),
                "audio_seconds_per_s": round(ss_audio_sps, 2),
                "codec_frames_per_s_total": round(ss_frames_total, 2),
                "codec_frames_per_s_per_gpu": round(ss_frames_total / args.num_gpus, 2),
            }

    gpu_overall = summarize_gpu_samples(sampler.samples)
    gpu_steady = summarize_gpu_samples(
        sampler.samples, steady["window_start_s"], steady["window_end_s"]
    )
    exported_stats = parse_exported_records(chunkwise_out)

    summary = {
        "run_name": args.run_name,
        "label": args.label,
        "split": args.split,
        "input_root": str(input_root),
        "started_epoch": started_epoch,
        "exit_code": exit_code,
        "config": {
            "tts_url": args.tts_url,
            "align_url": args.align_url,
            "ref_audio_mode": args.ref_audio_mode,
            "retain_audio": args.retain_audio,
            "concurrency": args.concurrency,
            "flush_every": args.flush_every,
            "deployment_config": str(args.deployment_config),
            "num_gpus": args.num_gpus,
            "gpu_indices": gpu_indices,
            "stock_vllm_omni": args.stock_vllm_omni,
            "max_new_tokens": args.max_new_tokens,
            "tts_temperature": args.tts_temperature,
            "tts_top_p": args.tts_top_p,
            "tts_top_k": args.tts_top_k,
            "audio_temperature": args.audio_temperature,
            "audio_top_p": args.audio_top_p,
            "audio_top_k": args.audio_top_k,
            "audio_repetition_penalty": args.audio_repetition_penalty,
        },
        "throughput": {
            "wall_seconds": round(wall_seconds, 3),
            "native_chunkwise_seconds": round(native_seconds, 3),
            "total_queued": total_queued,
            "succeeded": n_succ,
            "failed": n_fail,
            "wall_dialogues_per_hour": round(wall_dph, 1),
            "native_dialogues_per_hour": round(native_dph, 1),
            "total_audio_seconds": round(total_audio_s, 2),
            "overall_audio_seconds_per_s": round(overall_audio_sps, 2),
            "overall_codec_frames_per_s_total": round(overall_frames_s_total, 2),
            "overall_codec_frames_per_s_per_gpu": round(overall_frames_s_per_gpu, 2),
            "steady_state_mid60": steady,
        },
        "reliability": {
            "first_pass_succeeded": first_pass,
            "first_pass_rate": round(first_pass / total_queued, 4) if total_queued else None,
            "retried_succeeded": retried_succ,
            "retry_succeeded_rate": round(retried_succ / total_queued, 4) if total_queued else None,
            "failed": n_fail,
            "final_success_rate": round(n_succ / total_queued, 4) if total_queued else None,
            "total_error_events": len(error_events),
            "error_reasons": dict(error_reasons.most_common(20)),
            "failures": failures,
        },
        "latency_s": {
            "tts_seconds": summarize_dist([float(e["tts_seconds"]) for e in success_events]),
            "align_seconds": summarize_dist([float(e["align_seconds"]) for e in success_events]),
            "export_seconds": summarize_dist([float(e["export_seconds"]) for e in success_events]),
            "record_seconds": summarize_dist([float(e["seconds"]) for e in success_events]),
            "rtf": summarize_dist([float(e["rtf"]) for e in success_events]),
        },
        "exported_quality": exported_stats,
        "gpu_overall": gpu_overall,
        "gpu_steady_state": gpu_steady,
    }

    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Crisp human-readable report
    g_agg = gpu_steady["aggregate"] or gpu_overall["aggregate"]
    print(f"\n=== BENCHMARK SUMMARY: {args.run_name} ({args.split}) ===")
    print(f"Records: {n_succ}/{total_queued} succeeded ({summary['reliability']['final_success_rate']*100 if summary['reliability']['final_success_rate'] is not None else 0:.2f}%), "
          f"first-pass={first_pass} ({summary['reliability']['first_pass_rate']*100 if summary['reliability']['first_pass_rate'] is not None else 0:.2f}%), "
          f"retried={retried_succ}, failed={n_fail}, error_events={len(error_events)}")
    print(f"Wall-clock:   {wall_seconds:.2f}s -> {wall_dph:.1f} dialogues/h | {overall_audio_sps:.2f} audio-s/s | {overall_frames_s_per_gpu:.2f} frames/s/GPU")
    if steady["dialogues_per_hour"] is not None:
        print(f"Steady (60%): {steady['window_seconds']:.2f}s ({steady['records_in_window']} recs, t={steady['window_start_s']:.1f}..{steady['window_end_s']:.1f}s) "
              f"-> {steady['dialogues_per_hour']:.1f} dialogues/h | {steady['audio_seconds_per_s']:.2f} audio-s/s | {steady['codec_frames_per_s_per_gpu']:.2f} frames/s/GPU")
    print(f"Duration (s): all mean={exported_stats['duration_all_s']['mean']} p50={exported_stats['duration_all_s']['p50']} "
          f"p90={exported_stats['duration_all_s']['p90']} | CN mean={exported_stats['duration_cn_s']['mean']} | EN mean={exported_stats['duration_en_s']['mean']}")
    print(f"Latency (s):  tts mean={summary['latency_s']['tts_seconds']['mean']} p90={summary['latency_s']['tts_seconds']['p90']} | "
          f"align mean={summary['latency_s']['align_seconds']['mean']} p90={summary['latency_s']['align_seconds']['p90']} | "
          f"export mean={summary['latency_s']['export_seconds']['mean']}")
    disk_aud = exported_stats["disk_audio_files"]
    print(f"Repairs:      {exported_stats['records_with_repairs']}/{exported_stats['exported_records']} recs "
          f"({(exported_stats['repair_record_rate'] or 0)*100:.2f}%), total={exported_stats['total_repairs']}, "
          f"p95={exported_stats['repair_delta_ms']['p95']}ms, max={exported_stats['repair_delta_ms']['max']}ms | "
          f"Audio: retained={exported_stats['audio_retained_true']}/{exported_stats['exported_records']} "
          f"(flac={exported_stats['flac_verified']}, wav={exported_stats['wav_verified']}, "
          f"disk={disk_aud['total']} [{disk_aud['flac']} flac, {disk_aud['wav']} wav] / {disk_aud['total_mb']} MB)")
    if g_agg:
        print(f"GPUs ({args.num_gpus}x H200 steady): util={g_agg['util_gpu_mean']}% (p90 {g_agg['util_gpu_p90']}%), "
              f"power={g_agg['power_w_per_gpu_mean']}W/GPU (max {g_agg['power_w_per_gpu_max']}W), "
              f"VRAM mean={g_agg['mem_used_mib_mean']:.0f} MiB (max {g_agg['mem_used_mib_max']:.0f} MiB), "
              f"temp={g_agg['temp_c_mean']}C (max {g_agg['temp_c_max']}C)")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
