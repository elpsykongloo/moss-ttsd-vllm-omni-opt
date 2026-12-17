#!/usr/bin/env python3
"""Independent verification suite for opt-in lossless 24 kHz PCM_16 FLAC retention.

Verifies all 4 requirements from swarm board #39:
  (a) Default RETAIN_AUDIO=false / no --retain-audio:
      - 0 files created under standard/audio/
      - 0 leftover temp WAV/FLAC/tmp files (on success AND failure/retry)
      - JSONL records have audio_retained=False, audio_path=[]
  (b) Opt-in RETAIN_AUDIO=true / --retain-audio:
      - Valid 24 kHz mono PCM_16 .flac files at standard/audio/<dataset>/<id>.flac
      - 0 .wav/.tmp leftovers under standard/audio/ and temp dir
      - JSONL records have audio_retained=True, audio_path=["standard/audio/<dataset>/<id>.flac"]
      - Bit-exact PCM_16 round-trip (np.array_equal == True, 0 sample diffs)
      - scripts/chunkwise fail-fast on invalid RETAIN_AUDIO value
      - bench_harness.py CLI flag alignment & *.flac + *.wav counting
  (c) Real prod_512 WAV->FLAC round-trip benchmark (64 real WAVs: 32 CN + 32 EN):
      - Bit-exact PCM_16 verification (0 sample diffs across all frames)
      - Exact compression ratio (ALL / CN / EN) & 324k-dialogue CPFS projection
      - Single-file & 16-worker parallel FLAC encode latency vs 57.7k dlg/h target
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import io
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf

BASE = Path(os.environ.get("MOSS_OPT_ROOT") or Path(__file__).resolve().parents[1])
PROD512_OUT = BASE / "bench_results/peak_8gpu_m5pdl_prod512/chunkwise_out"
PROJECTED_DIALOGUES = 324_000


def _load_real_prod512_wavs(n_per_lang: int = 32) -> list[dict[str, Any]]:
    """Select balanced CN/EN real WAVs from peak_8gpu_m5pdl_prod512."""
    by_lang: dict[str, list[dict[str, Any]]] = {"CN": [], "EN": []}
    for jf in sorted((PROD512_OUT / "standard").glob("*.jsonl")):
        with jf.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                lang = rec.get("language")
                if lang not in by_lang:
                    continue
                ap = rec.get("audio_path") or []
                if not ap:
                    continue
                wav_path = PROD512_OUT / ap[0]
                if wav_path.exists():
                    by_lang[lang].append(
                        {
                            "id": rec.get("id"),
                            "dataset": rec.get("dataset"),
                            "language": lang,
                            "wav_path": wav_path,
                            "duration": float(rec.get("duration") or 0.0),
                        }
                    )
    selected: list[dict[str, Any]] = []
    for lang in ("CN", "EN"):
        items = sorted(by_lang[lang], key=lambda x: x["duration"])
        if len(items) <= n_per_lang:
            selected.extend(items)
        else:
            # Uniformly stratified across duration quantiles (short -> medium -> long)
            idxs = [int(round(i * (len(items) - 1) / (n_per_lang - 1))) for i in range(n_per_lang)]
            selected.extend(items[i] for i in idxs)
    return selected


def run_real_flac_benchmark(n_per_lang: int = 32, parallel_workers: int = 16) -> dict[str, Any]:
    items = _load_real_prod512_wavs(n_per_lang=n_per_lang)
    assert len(items) >= 16, f"Expected >=16 real WAVs, got {len(items)}"

    total_samples = 0
    total_sample_diffs = 0
    bad_meta = 0
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="verify_flac_bench_", dir="/tmp") as tmpdir:
        tmp_root = Path(tmpdir)
        # 1. Single-threaded exact round-trip + per-file encode latency
        for idx, item in enumerate(items):
            wp: Path = item["wav_path"]
            wav_bytes = wp.stat().st_size
            in_info = sf.info(str(wp))
            if (in_info.format, in_info.subtype, in_info.samplerate, in_info.channels) != (
                "WAV",
                "PCM_16",
                24000,
                1,
            ):
                bad_meta += 1
            pcm_orig, sr = sf.read(str(wp), dtype="int16")

            flac_path = tmp_root / f"rt_{idx:03d}.flac"
            t0 = time.perf_counter()
            sf.write(str(flac_path), pcm_orig, sr, format="FLAC", subtype="PCM_16")
            enc_s = time.perf_counter() - t0

            out_info = sf.info(str(flac_path))
            if (out_info.format, out_info.subtype, out_info.samplerate, out_info.channels) != (
                "FLAC",
                "PCM_16",
                24000,
                1,
            ):
                bad_meta += 1
            pcm_dec, sr_dec = sf.read(str(flac_path), dtype="int16")
            diffs = int(np.count_nonzero(pcm_orig != pcm_dec)) if pcm_orig.shape == pcm_dec.shape else int(pcm_orig.size)
            if sr_dec != sr:
                bad_meta += 1
            total_samples += int(pcm_orig.size)
            total_sample_diffs += diffs
            flac_bytes = flac_path.stat().st_size
            flac_path.unlink()

            rows.append(
                {
                    "language": item["language"],
                    "duration_s": float(in_info.duration),
                    "wav_bytes": wav_bytes,
                    "flac_bytes": flac_bytes,
                    "ratio_flac_over_wav": flac_bytes / wav_bytes,
                    "enc_ms": enc_s * 1000.0,
                    "diffs": diffs,
                }
            )

        # 2. Parallel ThreadPoolExecutor encode benchmark (preload int16 to isolate CPU FLAC encode)
        preloaded = [(sf.read(str(item["wav_path"]), dtype="int16")[0], 24000) for item in items]

        def _encode_one(args: tuple[int, np.ndarray, int]) -> float:
            i, pcm, sr = args
            out_p = tmp_root / f"par_{i:03d}.flac"
            t_s = time.perf_counter()
            sf.write(str(out_p), pcm, sr, format="FLAC", subtype="PCM_16")
            dt = time.perf_counter() - t_s
            out_p.unlink()
            return dt

        t_par0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_workers) as pool:
            par_dts = list(pool.map(_encode_one, [(i, p, s) for i, (p, s) in enumerate(preloaded)]))
        par_wall_s = time.perf_counter() - t_par0
        par_dlg_per_s = len(items) / par_wall_s
        par_dlg_per_h = par_dlg_per_s * 3600.0

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        wav_tot = sum(r["wav_bytes"] for r in sub)
        flac_tot = sum(r["flac_bytes"] for r in sub)
        dur_tot = sum(r["duration_s"] for r in sub)
        encs = sorted(r["enc_ms"] for r in sub)
        n = len(sub)
        return {
            "count": n,
            "mean_duration_s": round(dur_tot / n, 2),
            "mean_wav_mib": round((wav_tot / n) / (1024**2), 3),
            "mean_flac_mib": round((flac_tot / n) / (1024**2), 3),
            "flac_over_wav_ratio": round(flac_tot / wav_tot, 4),
            "compression_factor": round(wav_tot / flac_tot, 3),
            "space_saved_pct": round((1.0 - flac_tot / wav_tot) * 100.0, 2),
            "flac_kbps": round((flac_tot * 8.0) / dur_tot / 1000.0, 1),
            "enc_ms_mean": round(statistics.mean(encs), 2),
            "enc_ms_p50": round(statistics.median(encs), 2),
            "enc_ms_p90": round(encs[int(0.9 * (n - 1))], 2),
            "enc_ms_max": round(encs[-1], 2),
        }

    all_agg = _agg(rows)
    cn_agg = _agg([r for r in rows if r["language"] == "CN"])
    en_agg = _agg([r for r in rows if r["language"] == "EN"])

    # Also compute full prod_512 actual mean WAV size for ultra-accurate 324k projection
    all_prod512_wavs = list(PROD512_OUT.rglob("*.wav"))
    prod512_mean_wav_bytes = sum(w.stat().st_size for w in all_prod512_wavs) / len(all_prod512_wavs)
    proj_wav_tib = (prod512_mean_wav_bytes * PROJECTED_DIALOGUES) / (1024**4)
    proj_flac_tib = (prod512_mean_wav_bytes * all_agg["flac_over_wav_ratio"] * PROJECTED_DIALOGUES) / (1024**4)
    proj_wav_gib = proj_wav_tib * 1024.0
    proj_flac_gib = proj_flac_tib * 1024.0

    # Peak throughput is 57,748 dlg/h = 16.04 dlg/s; 16 workers should comfortably exceed that
    ok = total_sample_diffs == 0 and bad_meta == 0 and par_dlg_per_h >= 60_000.0
    return {
        "name": "real_prod512_wav_to_flac_roundtrip",
        "status": "PASS" if ok else "FAIL",
        "samples_checked": total_samples,
        "sample_diffs": total_sample_diffs,
        "bad_metadata_count": bad_meta,
        "all": all_agg,
        "cn": cn_agg,
        "en": en_agg,
        "parallel_encode": {
            "workers": parallel_workers,
            "files": len(items),
            "wall_s": round(par_wall_s, 3),
            "throughput_dlg_per_s": round(par_dlg_per_s, 2),
            "throughput_dlg_per_h": round(par_dlg_per_h, 1),
            "per_file_ms_mean": round(statistics.mean(par_dts) * 1000.0, 2),
        },
        "projection_324k_dialogues": {
            "prod512_wav_count_basis": len(all_prod512_wavs),
            "prod512_mean_wav_mib": round(prod512_mean_wav_bytes / (1024**2), 3),
            "wav_total_gib": round(proj_wav_gib, 1),
            "wav_total_tib": round(proj_wav_tib, 3),
            "flac_total_gib": round(proj_flac_gib, 1),
            "flac_total_tib": round(proj_flac_tib, 3),
            "retain_off_audio_gib": 0.0,
        },
    }


def _capture_chunkwise_launch(extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [
            "bash",
            "-c",
            'exec() { printf "%s\\0" "$@"; }; entrypoint=$1; shift; source "$entrypoint"',
            "capture-launch",
            str(BASE / "scripts/chunkwise"),
        ],
        cwd=str(BASE),
        env=env,
        capture_output=True,
        text=True,
    )


def run_end_to_end_flag_checks() -> dict[str, Any]:
    if str(BASE) not in sys.path:
        sys.path.insert(0, str(BASE))

    import httpx
    from src.moss_chunkwise import main as chunkwise_main
    from src.moss_chunkwise import parse_settings

    # 1. scripts/chunkwise launch capture: default (OFF), RETAIN_AUDIO=true, invalid RETAIN_AUDIO
    res_default = _capture_chunkwise_launch()
    assert res_default.returncode == 0, f"default scripts/chunkwise failed: {res_default.stderr}"
    argv_default = res_default.stdout.split("\0")[:-1]
    settings_default = parse_settings(argv_default[3:])

    res_true = _capture_chunkwise_launch({"RETAIN_AUDIO": "true"})
    assert res_true.returncode == 0, f"RETAIN_AUDIO=true scripts/chunkwise failed: {res_true.stderr}"
    argv_true = res_true.stdout.split("\0")[:-1]
    settings_true = parse_settings(argv_true[3:])

    res_false = _capture_chunkwise_launch({"RETAIN_AUDIO": "false"})
    assert res_false.returncode == 0, f"RETAIN_AUDIO=false scripts/chunkwise failed: {res_false.stderr}"
    argv_false = res_false.stdout.split("\0")[:-1]
    settings_false = parse_settings(argv_false[3:])

    res_invalid = _capture_chunkwise_launch({"RETAIN_AUDIO": "yes"})
    invalid_rejected = res_invalid.returncode != 0

    # Also test parse_settings directly without flags, with --no-retain-audio, and with --retain-audio
    stripped_args = [a for a in argv_default[3:] if a not in ("--retain-audio", "--no-retain-audio")]
    s_implicit = parse_settings(stripped_args)
    s_explicit_no = parse_settings(stripped_args + ["--no-retain-audio"])
    s_explicit_yes = parse_settings(stripped_args + ["--retain-audio"])

    script_checks = {
        "script_default_retain_audio": getattr(settings_default, "retain_audio", "MISSING"),
        "script_env_false_retain_audio": getattr(settings_false, "retain_audio", "MISSING"),
        "script_env_true_retain_audio": getattr(settings_true, "retain_audio", "MISSING"),
        "script_invalid_rejected": invalid_rejected,
        "cli_implicit_default": getattr(s_implicit, "retain_audio", "MISSING"),
        "cli_no_retain_audio": getattr(s_explicit_no, "retain_audio", "MISSING"),
        "cli_retain_audio": getattr(s_explicit_yes, "retain_audio", "MISSING"),
    }

    # 2. End-to-end execution of src.moss_chunkwise.main() with REAL 24 kHz PCM_16 WAV bytes!
    real_items = _load_real_prod512_wavs(n_per_lang=2)  # 2 CN + 2 EN real WAVs
    real_wav_map: dict[str, tuple[bytes, np.ndarray]] = {}
    for idx, it in enumerate(real_items[:2]):
        raw_bytes = it["wav_path"].read_bytes()
        pcm_orig, sr_orig = sf.read(io.BytesIO(raw_bytes), dtype="int16")
        assert sr_orig == 24000
        real_wav_map[f"ds-{idx}"] = (raw_bytes, pcm_orig)

    def _run_pipeline(retain_audio: bool) -> dict[str, Any]:
        align_calls = {"fail_once": 0}
        temp_wav_seen_during_align = 0

        def respond(request: httpx.Request) -> httpx.Response:
            nonlocal temp_wav_seen_during_align
            if request.method == "GET":
                return httpx.Response(200, json={"status": "healthy"})
            if request.url.path == "/v1/audio/speech":
                body = json.loads(request.content)
                text_str = json.dumps(body)
                key = "ds-1" if "beta" in text_str else "ds-0"
                return httpx.Response(200, content=real_wav_map[key][0])
            # ForcedAlign endpoint: verify temp WAV exists at align time, fail 1st call of beta to test failure cleanup!
            payload = json.loads(request.content)
            ap = payload.get("audio")
            if ap and Path(ap).exists():
                temp_wav_seen_during_align += 1
            text = payload["text"]
            if "beta" in text and align_calls["fail_once"] == 0:
                align_calls["fail_once"] += 1
                return httpx.Response(500, json={"detail": "simulated_transient_align_error"})
            tokens = text.split()
            return httpx.Response(
                200,
                json={
                    "timestamps": [
                        {
                            "text": tok,
                            "start_time": i * 0.5,
                            "end_time": i * 0.5 + 0.25,
                        }
                        for i, tok in enumerate(tokens)
                    ]
                },
            )

        verify_tmp_parent = BASE / "verify"
        with (
            tempfile.TemporaryDirectory(prefix=f"_tmp_e2e_ret{int(retain_audio)}_", dir=str(verify_tmp_parent)) as tmp_root_s,
            tempfile.TemporaryDirectory(prefix=f"verify_stage_ret{int(retain_audio)}_", dir="/tmp") as stage_tmp_s,
        ):
            tmp_root = Path(tmp_root_s)
            in_root = tmp_root / "in"
            out_root = tmp_root / "out"
            stage_tmp = Path(stage_tmp_s)

            for ds_name, key in (("alpha", "ds-0"), ("beta", "ds-1")):
                d = in_root / ds_name
                d.mkdir(parents=True)
                rec = {
                    "id": f"{ds_name}-001",
                    "language": "EN",
                    "people": [{"people_id": 0}, {"people_id": 1}],
                    "complete_content": [
                        {"people_id": 0, "text": f"{ds_name} hello"},
                        {"people_id": 1, "text": "world reply"},
                    ],
                }
                (d / "distilled.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")

            base_s = settings_true if retain_audio else settings_default
            run_s = replace(
                base_s,
                input_root=in_root,
                output_path=out_root,
                reference_root=(BASE / base_s.reference_root).resolve() if not base_s.reference_root.is_absolute() else base_s.reference_root,
                deployment_config=(BASE / base_s.deployment_config).resolve() if not base_s.deployment_config.is_absolute() else base_s.deployment_config,
                temporary_root=stage_tmp,
                concurrency=2,
                flush_every=1,
                retry_delay_seconds=0.0,
                retain_audio=retain_audio,
            )

            orig_async_client = httpx.AsyncClient
            transport = httpx.MockTransport(respond)

            def _mock_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
                kwargs["transport"] = transport
                return orig_async_client(*args, **kwargs)

            with patch("src.moss_chunkwise.httpx.AsyncClient", side_effect=_mock_client):
                asyncio.run(chunkwise_main(run_s))

            # Inspect output JSONLs, standard/audio/, and staging_tmp!
            std_dir = out_root / "standard"
            audio_dir = std_dir / "audio"
            audio_files = sorted(audio_dir.rglob("*")) if audio_dir.exists() else []
            audio_files = [p for p in audio_files if p.is_file()]
            temp_leftovers = [p for p in stage_tmp.rglob("*") if p.is_file() and p.suffix in (".wav", ".flac", ".tmp")]
            # Also check out_root for any .tmp or .wav files
            tmp_in_out = [p for p in out_root.rglob("*.tmp") if p.is_file()]
            wav_in_out = [p for p in out_root.rglob("*.wav") if p.is_file()]

            records: list[tuple[str, dict[str, Any]]] = []
            for jf in sorted(std_dir.glob("*.jsonl")):
                for line in jf.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        records.append((jf.stem, json.loads(line)))

            flac_checks = []
            bit_exact_diffs = 0
            for ds, r in records:
                rid = r.get("id")
                if retain_audio:
                    expected_rel = f"standard/audio/{ds}/{rid}.flac"
                    ap = r.get("audio_path")
                    assert r.get("audio_retained") is True, f"Expected audio_retained=True, got {r.get('audio_retained')}"
                    assert ap == [expected_rel], f"Expected audio_path={[expected_rel]}, got {ap}"
                    fp = out_root / expected_rel
                    assert fp.exists(), f"Missing FLAC file {fp}"
                    info = sf.info(str(fp))
                    pcm_dec, sr_dec = sf.read(str(fp), dtype="int16")
                    key = "ds-1" if ds == "beta" else "ds-0"
                    pcm_orig = real_wav_map[key][1]
                    diffs = int(np.count_nonzero(pcm_orig != pcm_dec)) if pcm_orig.shape == pcm_dec.shape else int(pcm_orig.size)
                    bit_exact_diffs += diffs
                    flac_checks.append(
                        {
                            "rel_path": expected_rel,
                            "format": info.format,
                            "subtype": info.subtype,
                            "sr": info.samplerate,
                            "channels": info.channels,
                            "frames": info.frames,
                            "pcm16_diffs": diffs,
                        }
                    )
                else:
                    assert r.get("audio_retained") is False, f"Expected audio_retained=False, got {r.get('audio_retained')}"
                    assert r.get("audio_path") == [], f"Expected audio_path=[], got {r.get('audio_path')}"

            return {
                "records_published": len(records),
                "retry_triggered": align_calls["fail_once"],
                "temp_wav_seen_at_align": temp_wav_seen_during_align,
                "audio_dir_file_count": len(audio_files),
                "wav_files_in_out": len(wav_in_out),
                "tmp_files_in_out": len(tmp_in_out),
                "staging_tmp_leftovers": [str(p) for p in temp_leftovers],
                "flac_bit_exact_diffs": bit_exact_diffs,
                "flac_checks": flac_checks,
            }

    e2e_off = _run_pipeline(retain_audio=False)
    e2e_on = _run_pipeline(retain_audio=True)

    # 2b. Verify non-PCM_16 WAV is rejected cleanly without leaving .flac.tmp behind
    from src.moss_chunkwise import _encode_and_stage_flac

    non_pcm16_rejected = False
    non_pcm16_tmp_clean = False
    with tempfile.TemporaryDirectory(prefix="verify_non_pcm16_", dir="/tmp") as tmp_np:
        p_in = Path(tmp_np) / "float32.wav"
        p_out = Path(tmp_np) / "out.flac"
        sf.write(str(p_in), np.full(24000, 0.1, dtype=np.float32), 24000, format="WAV", subtype="FLOAT")
        try:
            _encode_and_stage_flac(p_in, p_out)
        except ValueError:
            non_pcm16_rejected = True
        non_pcm16_tmp_clean = (not p_out.exists()) and (not p_out.with_suffix(".flac.tmp").exists())

    # 3. Functional check of bench_harness.py CLI flag alignment & *.flac + *.wav counting
    bh_path = BASE / "bench_harness.py"
    bh_help = subprocess.run(
        [sys.executable, str(bh_path), "--help"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    bh_has_flag = "--retain-audio" in bh_help and "--no-retain-audio" in bh_help

    import bench_harness as bh

    # Real WAV case (peak_8gpu_m5pdl_golden8)
    g8_res = bh.parse_exported_records(BASE / "bench_results/peak_8gpu_m5pdl_golden8/chunkwise_out")
    bh_wav_ok = (
        g8_res.get("wav_verified") == 8
        and g8_res.get("flac_verified") == 0
        and g8_res.get("audio_files_missing") == 0
        and g8_res.get("disk_audio_files", {}).get("wav") == 8
    )
    # Synthetic FLAC retain=True & retain=False cases
    with tempfile.TemporaryDirectory(prefix="verify_bh_flac_", dir="/tmp") as td:
        root = Path(td)
        (root / "standard/audio/ds1").mkdir(parents=True)
        fp = root / "standard/audio/ds1/item1.flac"
        sf.write(str(fp), np.zeros(24000, dtype=np.int16), 24000, format="FLAC", subtype="PCM_16")
        rec_f = {"id": "item1", "dataset": "ds1", "language": "EN", "duration": 1.0, "audio_retained": True, "audio_path": ["standard/audio/ds1/item1.flac"], "messages": [], "chunks": []}
        (root / "standard/ds1.jsonl").write_text(json.dumps(rec_f) + "\n", encoding="utf-8")
        r_f = bh.parse_exported_records(root)
        bh_flac_ok = (
            r_f.get("flac_verified") == 1
            and r_f.get("wav_verified") == 0
            and r_f.get("audio_retained_true") == 1
            and r_f.get("audio_files_missing") == 0
            and r_f.get("disk_audio_files", {}).get("flac") == 1
        )
    with tempfile.TemporaryDirectory(prefix="verify_bh_off_", dir="/tmp") as td:
        root = Path(td)
        (root / "standard").mkdir(parents=True)
        rec_o = {"id": "item2", "dataset": "ds1", "language": "CN", "duration": 1.0, "audio_retained": False, "audio_path": [], "messages": [], "chunks": []}
        (root / "standard/ds1.jsonl").write_text(json.dumps(rec_o) + "\n", encoding="utf-8")
        r_o = bh.parse_exported_records(root)
        bh_off_ok = (
            r_o.get("audio_retained_false") == 1
            and r_o.get("audio_files_verified") == 0
            and r_o.get("audio_files_missing") == 0
            and r_o.get("disk_audio_files", {}).get("total") == 0
        )
    bh_counts_both = bh_wav_ok and bh_flac_ok and bh_off_ok

    ok = (
        script_checks["script_default_retain_audio"] is False
        and script_checks["script_env_false_retain_audio"] is False
        and script_checks["script_env_true_retain_audio"] is True
        and script_checks["script_invalid_rejected"] is True
        and script_checks["cli_implicit_default"] is False
        and script_checks["cli_no_retain_audio"] is False
        and script_checks["cli_retain_audio"] is True
        and e2e_off["records_published"] == 2
        and e2e_off["retry_triggered"] == 1
        and e2e_off["temp_wav_seen_at_align"] == 3
        and e2e_off["audio_dir_file_count"] == 0
        and e2e_off["wav_files_in_out"] == 0
        and e2e_off["tmp_files_in_out"] == 0
        and len(e2e_off["staging_tmp_leftovers"]) == 0
        and e2e_on["records_published"] == 2
        and e2e_on["retry_triggered"] == 1
        and e2e_on["temp_wav_seen_at_align"] == 3
        and e2e_on["audio_dir_file_count"] == 2
        and e2e_on["wav_files_in_out"] == 0
        and e2e_on["tmp_files_in_out"] == 0
        and len(e2e_on["staging_tmp_leftovers"]) == 0
        and e2e_on["flac_bit_exact_diffs"] == 0
        and all(
            (c["format"], c["subtype"], c["sr"], c["channels"], c["pcm16_diffs"]) == ("FLAC", "PCM_16", 24000, 1, 0)
            for c in e2e_on["flac_checks"]
        )
        and non_pcm16_rejected
        and non_pcm16_tmp_clean
        and bh_has_flag
        and bh_counts_both
    )
    return {
        "name": "end_to_end_retain_audio_flac_contract",
        "status": "PASS" if ok else "FAIL",
        "script_and_cli_checks": script_checks,
        "e2e_retain_false": e2e_off,
        "e2e_retain_true": e2e_on,
        "non_pcm16_guard": {
            "rejected": non_pcm16_rejected,
            "tmp_clean": non_pcm16_tmp_clean,
        },
        "bench_harness_checks": {
            "cli_has_retain_and_no_retain_audio": bh_has_flag,
            "counts_both_flac_and_wav": bh_counts_both,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify opt-in lossless PCM_16 FLAC audio retention")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--n-per-lang", type=int, default=32)
    parser.add_argument("--parallel-workers", type=int, default=16)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    results = [run_real_flac_benchmark(n_per_lang=args.n_per_lang, parallel_workers=args.parallel_workers)]
    if not args.benchmark_only:
        results.append(run_end_to_end_flag_checks())

    overall = "PASS" if all(r["status"] == "PASS" for r in results) else "FAIL"
    summary = {"overall": overall, "tests": results}

    print("=" * 80)
    print(f"FLAC RETENTION VERIFICATION: {overall}")
    print("=" * 80)
    for r in results:
        print(f"[{r['status']:4s}] {r['name']}")
        print(json.dumps({k: v for k, v in r.items() if k not in ("name", "status")}, indent=2))
    print("=" * 80)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
