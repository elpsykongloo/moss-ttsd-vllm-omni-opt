import argparse
import asyncio
import base64
import fcntl
import hashlib
import io
import json
import os
import random
import re
import shutil
import tempfile
import time
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import httpx
import numpy as np
import soundfile as sf
from tqdm import tqdm

from src.chunkwise_format import DialogueRecord
from src.tts_align_chunks import alignment_to_record


@dataclass(frozen=True)
class MossChunkwiseSettings:
    """Runtime settings supplied by the Shell entry point."""

    input_root: Path
    datasets: tuple[str, ...]
    output_path: Path
    reference_root: Path
    speaker_two_cn_reference_id: str
    speaker_two_en_reference_id: str
    temporary_root: Path
    deployment_config: Path
    concurrency: int
    tts_url: str
    align_url: str
    flush_every: int
    model_name: str
    max_new_tokens: int
    max_alignment_seconds: float
    request_timeout_seconds: float
    retry_attempts: int
    retry_delay_seconds: float
    stale_run_age_seconds: float
    cleanup_interval_seconds: float
    tts_temperature: float
    tts_top_p: float
    tts_top_k: int
    audio_temperature: float | None
    audio_top_p: float | None
    audio_top_k: int | None
    audio_repetition_penalty: float | None
    ref_audio_mode: str
    retain_audio: bool
    continuation: bool
    audio_temperature_cn: float | None
    audio_temperature_en: float | None
    audio_repetition_penalty_window: int | None
    ref_silence_ms: float
    tts_normalize_text: bool
    continuation_cn: bool | None
    continuation_en: bool | None


def parse_settings(argv: Sequence[str] | None = None) -> MossChunkwiseSettings:
    parser = argparse.ArgumentParser(
        description="Internal MOSS runner. Configure and run scripts/chunkwise."
    )
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="*", required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--speaker-two-cn-reference-id", required=True)
    parser.add_argument("--speaker-two-en-reference-id", required=True)
    parser.add_argument("--temporary-root", type=Path, required=True)
    parser.add_argument("--deployment-config", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--tts-url", required=True)
    parser.add_argument("--align-url", required=True)
    parser.add_argument("--flush-every", type=int, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--max-alignment-seconds", type=float, required=True)
    parser.add_argument("--request-timeout-seconds", type=float, required=True)
    parser.add_argument("--retry-attempts", type=int, required=True)
    parser.add_argument("--retry-delay-seconds", type=float, required=True)
    parser.add_argument("--stale-run-age-seconds", type=float, required=True)
    parser.add_argument("--cleanup-interval-seconds", type=float, required=True)
    parser.add_argument("--tts-temperature", type=float, required=True)
    parser.add_argument("--tts-top-p", type=float, required=True)
    parser.add_argument("--tts-top-k", type=int, required=True)
    parser.add_argument("--audio-temperature", type=float, default=None)
    parser.add_argument("--audio-temperature-cn", type=float, default=None)
    parser.add_argument("--audio-temperature-en", type=float, default=None)
    parser.add_argument("--audio-top-p", type=float, default=None)
    parser.add_argument("--audio-top-k", type=int, default=None)
    parser.add_argument("--audio-repetition-penalty", type=float, default=None)
    parser.add_argument("--audio-repetition-penalty-window", type=int, default=None)
    parser.add_argument("--ref-silence-ms", type=float, default=0.0)
    parser.add_argument(
        "--tts-normalize-text",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--ref-audio-mode",
        choices=("base64", "file"),
        default=os.environ.get("MOSS_REF_AUDIO_MODE", "base64"),
    )
    parser.add_argument(
        "--retain-audio",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--continuation",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--continuation-cn",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--continuation-en",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    arguments = vars(parser.parse_args(argv))
    arguments["datasets"] = tuple(arguments["datasets"])
    return MossChunkwiseSettings(**arguments)


_MOSS_TTS_STRIP_CHARS = "【】《》（）『』「」\"“”～~"
_MOSS_TTS_WS_RE = re.compile(r"\s+")


def normalize_tts_text(text: str, language: str = "CN") -> str:
    """Official MOSS-TTSD lightweight TTS-only cleanup (preserves alignment text unchanged)."""
    out = text.replace("\n", " ")
    for ch in _MOSS_TTS_STRIP_CHARS:
        out = out.replace(ch, "")
    if language == "CN":
        out = out.replace("；", "，").replace(";", "，")
        out = out.replace("——", "，").replace("……", "，").replace("...", "，")
    out = _MOSS_TTS_WS_RE.sub(" ", out).strip()
    return out


def format_tts_input_text(
    messages: Sequence[dict[str, object]],
    language: str,
    *,
    normalize: bool = True,
) -> str:
    """Format multi-turn [S1]/[S2] script without space-shredding CJK BPE tokens.

    In Qwen3 byte-level BPE (used by MOSS-TTSD-v1.0), '[S1] 午休' merges the
    ASCII space with the leading UTF-8 byte of '午', corrupting turn-initial
    Chinese characters. Using '[S1]午休[S2]喜剧' preserves exact intact tokens
    for CN while keeping standard space-delimited formatting for EN.
    """
    parts: list[str] = []
    for message in messages:
        raw_text = str(message["text"])
        clean_text = normalize_tts_text(raw_text, language) if normalize else raw_text
        tag = f"[S{int(message['people_id']) + 1}]"
        if language == "CN":
            parts.append(f"{tag}{clean_text}")
        else:
            parts.append(f"{tag} {clean_text}")
    return ("" if language == "CN" else " ").join(parts)


def select_reference_pair(
    pool: Sequence[dict[str, object]],
    seed: str,
    speaker_two_reference_id: str | None = None,
    pairs: Sequence[tuple[dict[str, object], dict[str, object]]] | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    if not pool:
        raise ValueError("At least one reference audio is required")
    if speaker_two_reference_id == "paired":
        if not pairs:
            raise ValueError("Paired reference mode requested but no pairs configured")
        return random.Random(seed).choice(list(pairs))
    if speaker_two_reference_id is not None:
        speaker_two = next(
            (item for item in pool if item["id"] == speaker_two_reference_id), None
        )
        if speaker_two is None:
            raise ValueError(
                f"Speaker 2 reference {speaker_two_reference_id!r} is not in the language pool"
            )
        speaker_one_pool = [
            item for item in pool if item["id"] != speaker_two_reference_id
        ]
        if not speaker_one_pool:
            return speaker_two, speaker_two
        return random.Random(seed).choice(speaker_one_pool), speaker_two
    if len(pool) == 1:
        return pool[0], pool[0]
    first, second = random.Random(seed).sample(list(pool), 2)
    return first, second


class _EndpointPool:
    """Least-in-flight endpoint selector with round-robin tie breaking."""

    def __init__(self, raw_urls: str) -> None:
        urls = [u.strip().rstrip("/") for u in raw_urls.split(",") if u.strip()]
        if not urls:
            raise ValueError("At least one service URL is required")
        self.urls: list[str] = urls
        self._in_flight: list[int] = [0] * len(urls)
        self._rr: int = 0

    def acquire(self) -> tuple[int, str]:
        n = len(self.urls)
        if n == 1:
            self._in_flight[0] += 1
            return 0, self.urls[0]
        start = self._rr
        best_idx = start
        best_load = self._in_flight[start]
        for offset in range(1, n):
            idx = (start + offset) % n
            load = self._in_flight[idx]
            if load < best_load:
                best_load = load
                best_idx = idx
        self._rr = (best_idx + 1) % n
        self._in_flight[best_idx] += 1
        return best_idx, self.urls[best_idx]

    def release(self, idx: int) -> None:
        self._in_flight[idx] -= 1


def _decode_validate_and_write_temp(content: bytes, audio_path: Path) -> float:
    waveform, sample_rate = sf.read(io.BytesIO(content), dtype="float32")
    if (
        not waveform.size
        or not np.isfinite(waveform).all()
        or float(np.max(np.abs(waveform))) < 0.001
    ):
        raise ValueError("Invalid or silent audio")
    duration = len(waveform) / sample_rate
    audio_path.write_bytes(content)
    return duration


def _encode_and_stage_flac(
    temporary_audio_path: Path, permanent_audio_path: Path
) -> None:
    info = sf.info(str(temporary_audio_path))
    if info.subtype != "PCM_16":
        raise ValueError(
            f"Expected PCM_16 WAV for lossless FLAC encoding, got {info.subtype!r}"
        )
    pcm16, sample_rate = sf.read(str(temporary_audio_path), dtype="int16")
    permanent_audio_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path = permanent_audio_path.with_suffix(".flac.tmp")
    try:
        sf.write(
            str(staging_path),
            pcm16,
            sample_rate,
            format="FLAC",
            subtype="PCM_16",
        )
        os.replace(staging_path, permanent_audio_path)
    except Exception:
        staging_path.unlink(missing_ok=True)
        raise
    temporary_audio_path.unlink(missing_ok=True)


def _discard_temp_audio(temporary_audio_path: Path) -> None:
    temporary_audio_path.unlink(missing_ok=True)


def _write_jsonl_batches(
    destinations: dict[str, Path], batches: dict[str, list[dict[str, object]]]
) -> None:
    for dataset, rows in batches.items():
        if not rows:
            continue
        lines = "".join(
            json.dumps(record, ensure_ascii=False) + "\n" for record in rows
        )
        with destinations[dataset].open("a", encoding="utf-8") as stream:
            stream.write(lines)
            stream.flush()
            os.fsync(stream.fileno())


def _is_allowed_temp_root(temp_root: Path, project_root: Path) -> bool:
    if temp_root.is_relative_to(project_root):
        return True
    for base in (Path("/tmp").resolve(), Path(tempfile.gettempdir()).resolve()):
        if temp_root.is_relative_to(base):
            return True
    return False


async def main(settings: MossChunkwiseSettings) -> None:
    if (
        not 1 <= settings.concurrency <= 4096
        or settings.flush_every < 1
        or settings.max_new_tokens < 1
        or settings.max_alignment_seconds <= 0
        or settings.request_timeout_seconds <= 0
        or settings.retry_attempts < 1
        or settings.retry_delay_seconds < 0
        or settings.stale_run_age_seconds <= 0
        or settings.cleanup_interval_seconds <= 0
        or settings.tts_temperature <= 0
        or not 0 < settings.tts_top_p <= 1
        or settings.tts_top_k < 1
        or (settings.audio_temperature is not None and settings.audio_temperature <= 0)
        or (settings.audio_top_p is not None and not 0 < settings.audio_top_p <= 1)
        or (settings.audio_top_k is not None and settings.audio_top_k < 1)
        or (
            settings.audio_repetition_penalty is not None
            and settings.audio_repetition_penalty <= 0
        )
        or settings.ref_audio_mode not in ("base64", "file")
        or not isinstance(settings.retain_audio, bool)
    ):
        raise ValueError("Invalid MOSS chunkwise settings")
    root = Path(__file__).resolve().parents[1]
    input_root = settings.input_root.resolve()
    output = settings.output_path.resolve()
    resolved_temp_root = settings.temporary_root.resolve()
    if not input_root.is_relative_to(root):
        raise ValueError("Input must be inside the project")
    if not output.is_relative_to(root):
        raise ValueError("Output must be inside the project")
    if not _is_allowed_temp_root(resolved_temp_root, root):
        raise ValueError("Temporary audio must stay inside the project or /tmp")
    if not input_root.is_dir():
        raise FileNotFoundError(input_root)
    source_paths = sorted(input_root.glob("*/distilled*.jsonl"))
    sources_by_dataset: dict[str, list[Path]] = {}
    for source_path in source_paths:
        sources_by_dataset.setdefault(source_path.parent.name, []).append(source_path)
    if settings.datasets:
        missing_datasets = set(settings.datasets) - sources_by_dataset.keys()
        if missing_datasets:
            raise ValueError(f"No distilled JSONL found for {sorted(missing_datasets)}")
        sources_by_dataset = {
            name: sources_by_dataset[name] for name in settings.datasets
        }
    if not sources_by_dataset:
        raise FileNotFoundError(
            f"No data/<dataset>/distilled*.jsonl under {input_root}"
        )
    output.mkdir(parents=True, exist_ok=True)
    run_lock = (output / ".run.lock").open("a")
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    registry_root = settings.reference_root.resolve()
    registry = json.loads((registry_root / "references.json").read_text())
    references = {}
    speaker_two_ids = {
        "CN": settings.speaker_two_cn_reference_id,
        "EN": settings.speaker_two_en_reference_id,
    }
    for language in ("CN", "EN"):
        selected = [
            reference
            for reference in registry["references"]
            if reference["language"] == language
        ]
        if not selected:
            raise ValueError(f"No reference audio registered for {language}")
        by_id = {item["id"]: item for item in selected}
        lang_pairs: list[tuple[dict[str, object], dict[str, object]]] = []
        for pair in registry.get("pairs", []):
            if pair.get("language") == language and pair.get("s1") in by_id and pair.get("s2") in by_id:
                lang_pairs.append((by_id[pair["s1"]], by_id[pair["s2"]]))
        if speaker_two_ids[language] == "paired":
            if not lang_pairs:
                raise ValueError(f"Paired mode requested for {language} but no valid pairs in registry")
        elif speaker_two_ids[language] not in by_id:
            raise ValueError(
                f"Configured speaker 2 reference {speaker_two_ids[language]!r} "
                f"is not registered for {language}"
            )
        encoded = []
        for reference in selected:
            ref_file = (registry_root / reference["path"]).resolve()
            audio = ref_file.read_bytes()
            if hashlib.sha256(audio).hexdigest() != reference["sha256"]:
                raise ValueError("Reference audio hash mismatch")
            if settings.ref_audio_mode == "file":
                encoded.append(ref_file.as_uri())
            else:
                encoded.append(
                    "data:audio/wav;base64," + base64.b64encode(audio).decode("ascii")
                )
        references[language] = (selected, encoded, lang_pairs)
    destinations = {
        dataset: output / "standard" / f"{dataset}.jsonl"
        for dataset in sources_by_dataset
    }
    (output / "standard").mkdir(exist_ok=True)
    published_ids: dict[str, set[str]] = {}
    counts = {
        dataset: {
            "source_rows": 0,
            "queued": 0,
            "already_published": 0,
            "duplicate_source_ids": 0,
            "unsupported_language": 0,
            "succeeded": 0,
            "failed": 0,
        }
        for dataset in sources_by_dataset
    }
    for dataset, destination in destinations.items():
        dataset_published_ids: set[str] = set()
        if destination.exists():
            with destination.open("r+b") as stream:
                last_valid_offset = 0
                last_valid_line = b""
                while line := stream.readline():
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        if stream.read(1):
                            raise ValueError(
                                f"Published JSONL has corruption before its final row: {destination}"
                            )
                        stream.truncate(last_valid_offset)
                        stream.flush()
                        os.fsync(stream.fileno())
                        break
                    dataset_published_ids.add(record["id"])
                    last_valid_offset = stream.tell()
                    last_valid_line = line
                if last_valid_offset and not last_valid_line.endswith(b"\n"):
                    stream.seek(last_valid_offset)
                    stream.write(b"\n")
                    stream.flush()
                    os.fsync(stream.fileno())
        published_ids[dataset] = dataset_published_ids
    tts_pool = _EndpointPool(settings.tts_url)
    align_pool = _EndpointPool(settings.align_url)
    print(
        json.dumps(
            {
                "datasets": list(sources_by_dataset),
                "concurrency": settings.concurrency,
                "output": str(output),
                "tts_endpoints": len(tts_pool.urls),
                "align_endpoints": len(align_pool.urls),
                "ref_audio_mode": settings.ref_audio_mode,
                "retain_audio": settings.retain_audio,
                "continuation": settings.continuation,
            }
        ),
        flush=True,
    )
    temporary_root = (
        resolved_temp_root
        / hashlib.sha256(str(output).encode()).hexdigest()[:16]
    )
    temporary_root.mkdir(parents=True, exist_ok=True)
    now = time.time()
    for old_run in temporary_root.iterdir():
        if now - old_run.stat().st_mtime > settings.stale_run_age_seconds:
            shutil.rmtree(old_run) if old_run.is_dir() else old_run.unlink()
    run_directory = Path(
        tempfile.mkdtemp(prefix=f"{time.time_ns()}-", dir=temporary_root)
    )

    async def clean_stale_runs() -> None:
        while True:
            await asyncio.sleep(settings.cleanup_interval_seconds)
            current_time = time.time()
            for old_run in temporary_root.iterdir():
                if old_run == run_directory:
                    continue
                if (
                    current_time - old_run.stat().st_mtime
                    > settings.stale_run_age_seconds
                ):
                    shutil.rmtree(old_run) if old_run.is_dir() else old_run.unlink()

    io_workers = min(32, max(8, os.cpu_count() or 8))
    loop = asyncio.get_running_loop()
    with run_lock, ThreadPoolExecutor(max_workers=io_workers) as io_executor:
        cleanup_task = asyncio.create_task(clean_stale_runs())
        tts_capacity = asyncio.Semaphore(settings.concurrency)
        align_capacity = asyncio.Semaphore(settings.concurrency)
        max_conns = max(2 * settings.concurrency + 16, 64)
        limits = httpx.Limits(
            max_connections=max_conns,
            max_keepalive_connections=max_conns,
        )
        async with httpx.AsyncClient(
            timeout=settings.request_timeout_seconds, limits=limits, trust_env=False
        ) as client:
            for service in (*tts_pool.urls, *align_pool.urls):
                response = await client.get(f"{service}/health")
                response.raise_for_status()

            publish_lock = asyncio.Lock()
            flush_lock = asyncio.Lock()
            pending_exports: dict[str, list[dict[str, object]]] = {
                dataset: [] for dataset in sources_by_dataset
            }
            pipeline_sources = {
                "config": settings.deployment_config.read_text(),
                "projection": (root / "src/tts_align_chunks.py").read_text(),
                "pipeline": Path(__file__).read_text(),
            }

            async def flush_pending_exports(*, force: bool = False) -> None:
                async with publish_lock:
                    pending_count = sum(len(rows) for rows in pending_exports.values())
                    if not pending_count or (
                        not force and pending_count < settings.flush_every
                    ):
                        return
                    snapshot = {
                        ds: list(rows) for ds, rows in pending_exports.items() if rows
                    }
                    for ds in snapshot:
                        pending_exports[ds].clear()
                async with flush_lock:
                    await loop.run_in_executor(
                        io_executor, _write_jsonl_batches, destinations, snapshot
                    )

            async def process(
                dataset: str, record: DialogueRecord
            ) -> dict[str, object]:
                pool, encoded_pool, lang_pairs = references[record["language"]]
                first_reference, second_reference = select_reference_pair(
                    pool, record["id"], speaker_two_ids[record["language"]], pairs=lang_pairs
                )
                selected = [first_reference, second_reference]
                encoded = [
                    encoded_pool[pool.index(first_reference)],
                    encoded_pool[pool.index(second_reference)],
                ]
                extra_params: dict[str, float | int] = {
                    "temperature": settings.tts_temperature,
                    "top_p": settings.tts_top_p,
                    "top_k": settings.tts_top_k,
                }
                eff_audio_temp = settings.audio_temperature
                if record["language"] == "CN" and settings.audio_temperature_cn is not None:
                    eff_audio_temp = settings.audio_temperature_cn
                elif record["language"] == "EN" and settings.audio_temperature_en is not None:
                    eff_audio_temp = settings.audio_temperature_en
                if eff_audio_temp is not None:
                    extra_params["audio_temperature"] = eff_audio_temp
                if settings.audio_top_p is not None:
                    extra_params["audio_top_p"] = settings.audio_top_p
                if settings.audio_top_k is not None:
                    extra_params["audio_top_k"] = settings.audio_top_k
                if settings.audio_repetition_penalty is not None:
                    extra_params["audio_repetition_penalty"] = (
                        settings.audio_repetition_penalty
                    )
                if settings.audio_repetition_penalty_window is not None:
                    extra_params["audio_repetition_penalty_window"] = (
                        settings.audio_repetition_penalty_window
                    )
                lang = record["language"]
                if lang == "CN" and settings.continuation_cn is not None:
                    use_continuation = settings.continuation_cn
                elif lang == "EN" and settings.continuation_en is not None:
                    use_continuation = settings.continuation_en
                else:
                    use_continuation = settings.continuation
                identity = {
                    "dataset": dataset,
                    "record": record,
                    "references": [reference["sha256"] for reference in selected],
                    "version": "moss-ttsd-qwen-align-v1",
                    "max_new_tokens": settings.max_new_tokens,
                    "tts_url": settings.tts_url,
                    "align_url": settings.align_url,
                    "sampling": [
                        settings.tts_temperature,
                        settings.tts_top_p,
                        settings.tts_top_k,
                    ],
                    "audio_sampling": [
                        eff_audio_temp,
                        settings.audio_top_p,
                        settings.audio_top_k,
                        settings.audio_repetition_penalty,
                        settings.audio_repetition_penalty_window,
                    ],
                    "retain_audio": settings.retain_audio,
                    "continuation": use_continuation,
                    "ref_silence_ms": settings.ref_silence_ms,
                    "tts_normalize_text": settings.tts_normalize_text,
                    "ref_texts": [str(reference.get("text", "")) for reference in selected] if use_continuation else [],
                    **pipeline_sources,
                }
                fingerprint = hashlib.sha256(
                    json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()
                ).hexdigest()
                started = time.perf_counter()
                messages = record["complete_content"]
                tts_input_text = format_tts_input_text(
                    messages, lang, normalize=settings.tts_normalize_text
                )
                async with tts_capacity:
                    tts_idx, tts_base = tts_pool.acquire()
                    try:
                        speech_payload: dict[str, object] = {
                            "model": settings.model_name,
                            "voice": "default",
                            "input": tts_input_text,
                            "ref_audio": encoded[0],
                            "ref_audio_2": encoded[1],
                            "response_format": "wav",
                            "max_new_tokens": settings.max_new_tokens,
                            "extra_params": extra_params,
                        }
                        if settings.ref_silence_ms > 0.0:
                            speech_payload["ref_silence_ms"] = settings.ref_silence_ms
                        if use_continuation:
                            t1 = str(selected[0].get("text", "")).strip()
                            t2 = str(selected[1].get("text", "")).strip()
                            if t1 and t2:
                                if lang == "CN":
                                    if not t1.startswith("[S1]"):
                                        t1 = f"[S1]{t1}"
                                    if not t2.startswith("[S2]"):
                                        t2 = f"[S2]{t2}"
                                speech_payload["ref_text"] = t1
                                speech_payload["ref_text_2"] = t2
                        response = await client.post(
                            f"{tts_base}/v1/audio/speech",
                            json=speech_payload,
                        )
                    finally:
                        tts_pool.release(tts_idx)
                if response.is_error:
                    raise ValueError(
                        f"TTS HTTP {response.status_code}: {response.text[:2000]}"
                    )
                if response.headers.get("X-Audio-Truncated", "").lower() == "true":
                    raise ValueError("TTS generation reached token limit")
                audio_path = run_directory / f"{fingerprint}.wav"
                duration = await loop.run_in_executor(
                    io_executor,
                    _decode_validate_and_write_temp,
                    response.content,
                    audio_path,
                )
                tts_seconds = time.perf_counter() - started
                try:
                    if duration > settings.max_alignment_seconds:
                        raise ValueError(
                            "Audio exceeds the tested 300-second aligner limit"
                        )
                    async with align_capacity:
                        align_idx, align_base = align_pool.acquire()
                        try:
                            aligned = await client.post(
                                f"{align_base}/align",
                                json={
                                    "audio": str(audio_path),
                                    "text": " ".join(
                                        message["text"] for message in messages
                                    ),
                                    "language": (
                                        "Chinese"
                                        if record["language"] == "CN"
                                        else "English"
                                    ),
                                },
                            )
                        finally:
                            align_pool.release(align_idx)
                    if aligned.is_error:
                        raise ValueError(
                            f"ForcedAlign HTTP {aligned.status_code}: {aligned.text[:2000]}"
                        )
                    payload = aligned.json()
                    if not isinstance(payload, dict) or "timestamps" not in payload:
                        raise ValueError("ForcedAlign returned no timestamp list")
                    timestamps = payload["timestamps"]
                    if not isinstance(timestamps, list) or any(
                        not isinstance(token, dict)
                        or not isinstance(token.get("text"), str)
                        or isinstance(token.get("start_time"), bool)
                        or isinstance(token.get("end_time"), bool)
                        or not isinstance(token.get("start_time"), (float, int))
                        or not isinstance(token.get("end_time"), (float, int))
                        for token in timestamps
                    ):
                        raise ValueError("ForcedAlign returned malformed timestamp units")
                    align_seconds = time.perf_counter() - started - tts_seconds
                    try:
                        converted = await loop.run_in_executor(
                            io_executor,
                            alignment_to_record,
                            record,
                            timestamps,
                            duration,
                            audio_path,
                        )
                    except ValueError as error:
                        raise ValueError(
                            f"TTS/audio alignment mismatch: {error}; audio={duration:.2f}s, "
                            f"messages={len(messages)}, units={len(timestamps)}, "
                            f"last_end={timestamps[-1]['end_time'] if timestamps else None}. "
                            "Regenerating audio without changing source text or relaxing alignment checks."
                        ) from error
                    if settings.retain_audio:
                        relative_audio_path = (
                            Path("audio") / dataset / f"{record['id']}.flac"
                        )
                        permanent_audio_path = output / "standard" / relative_audio_path
                        await loop.run_in_executor(
                            io_executor,
                            _encode_and_stage_flac,
                            audio_path,
                            permanent_audio_path,
                        )
                        exported_audio_paths = [
                            str(Path("standard") / relative_audio_path)
                        ]
                    else:
                        await loop.run_in_executor(
                            io_executor,
                            _discard_temp_audio,
                            audio_path,
                        )
                        exported_audio_paths = []
                except Exception:
                    audio_path.unlink(missing_ok=True)
                    raise
                converted["tts_alignment"] = {
                    "fingerprint": fingerprint,
                    "references": [reference["id"] for reference in selected],
                }
                converted["audio_path"] = exported_audio_paths
                converted["audio_retained"] = settings.retain_audio
                metrics = {
                    "dataset": dataset,
                    "id": record["id"],
                    "language": record["language"],
                    "status": "success",
                    "tts_seconds": tts_seconds,
                    "align_seconds": align_seconds,
                    "duration": duration,
                    "messages": len(messages),
                }
                metrics["seconds"] = time.perf_counter() - started
                metrics["rtf"] = metrics["seconds"] / duration
                metrics["export_seconds"] = (
                    metrics["seconds"] - tts_seconds - align_seconds
                )
                should_flush = False
                async with publish_lock:
                    pending_exports[dataset].append(converted)
                    pending_count = sum(len(rows) for rows in pending_exports.values())
                    if pending_count >= settings.flush_every:
                        should_flush = True
                if should_flush:
                    await flush_pending_exports(force=False)
                tqdm.write(json.dumps(metrics))
                return metrics

            async def process_with_retries(
                dataset: str, record: DialogueRecord
            ) -> dict[str, object]:
                first_started = time.perf_counter()
                for attempt in range(1, settings.retry_attempts + 1):
                    try:
                        metrics = await process(dataset, record)
                    except (httpx.HTTPError, ValueError, sf.LibsndfileError) as error:
                        tqdm.write(
                            json.dumps(
                                {
                                    "dataset": dataset,
                                    "id": record["id"],
                                    "attempt": attempt,
                                    "error": str(error),
                                }
                            ),
                        )
                        if attempt == settings.retry_attempts:
                            raise
                        await asyncio.sleep(attempt * settings.retry_delay_seconds)
                    else:
                        metrics["attempts"] = attempt
                        metrics["total_seconds"] = time.perf_counter() - first_started
                        return metrics
                raise RuntimeError("Retry budget exhausted")

            started = time.perf_counter()
            work_queue: asyncio.Queue[tuple[str, DialogueRecord] | None] = (
                asyncio.Queue(maxsize=settings.concurrency * 2)
            )
            failures: list[dict[str, object]] = []
            seen_ids = {dataset: set() for dataset in sources_by_dataset}
            progress = tqdm(
                total=0, desc="Chunkwise", unit="dialogue", dynamic_ncols=True
            )

            def dataset_work(dataset: str) -> Iterator[tuple[str, DialogueRecord]]:
                source_paths_for_dataset = sources_by_dataset[dataset]
                for source_path in source_paths_for_dataset:
                    with source_path.open(encoding="utf-8") as stream:
                        for line in stream:
                            try:
                                source_record = json.loads(line)
                            except json.JSONDecodeError:
                                if line.endswith("\n"):
                                    raise
                                tqdm.write(
                                    json.dumps(
                                        {"deferred_incomplete_row": str(source_path)}
                                    ),
                                )
                                break
                            counts[dataset]["source_rows"] += 1
                            record_id = source_record["id"]
                            if record_id in published_ids[dataset]:
                                counts[dataset]["already_published"] += 1
                                continue
                            if record_id in seen_ids[dataset]:
                                counts[dataset]["duplicate_source_ids"] += 1
                                continue
                            seen_ids[dataset].add(record_id)
                            if source_record["language"] not in ("CN", "EN"):
                                counts[dataset]["unsupported_language"] += 1
                                continue
                            counts[dataset]["queued"] += 1
                            progress.total += 1
                            yield dataset, cast(DialogueRecord, source_record)

            async def produce_work() -> None:
                active_datasets = deque(
                    (dataset, iter(dataset_work(dataset)))
                    for dataset in sources_by_dataset
                )
                while active_datasets:
                    dataset, work_iterator = active_datasets.popleft()
                    work_item = next(work_iterator, None)
                    if work_item is None:
                        continue
                    await work_queue.put(work_item)
                    active_datasets.append((dataset, work_iterator))
                for _ in range(settings.concurrency):
                    await work_queue.put(None)

            async def process_work() -> None:
                while True:
                    work_item = await work_queue.get()
                    if work_item is None:
                        work_queue.task_done()
                        break
                    dataset, record = work_item
                    try:
                        await process_with_retries(dataset, record)
                    except (httpx.HTTPError, ValueError, sf.LibsndfileError) as error:
                        counts[dataset]["failed"] += 1
                        failures.append(
                            {
                                "dataset": dataset,
                                "id": record["id"],
                                "language": record["language"],
                                "status": "failed",
                                "error": str(error),
                            }
                        )
                    else:
                        counts[dataset]["succeeded"] += 1
                    finally:
                        progress.update(1)
                        succeeded = sum(item["succeeded"] for item in counts.values())
                        failed = sum(item["failed"] for item in counts.values())
                        progress.set_postfix(
                            success=succeeded,
                            failed=failed,
                            pending=progress.total - progress.n,
                            refresh=False,
                        )
                        work_queue.task_done()

            try:
                async with asyncio.TaskGroup() as task_group:
                    for _ in range(settings.concurrency):
                        task_group.create_task(process_work())
                    task_group.create_task(produce_work())
            finally:
                progress.close()
                await flush_pending_exports(force=True)
                cleanup_task.cancel()
                await asyncio.gather(cleanup_task, return_exceptions=True)
                shutil.rmtree(run_directory, ignore_errors=True)
        report = {
            "seconds": time.perf_counter() - started,
            "concurrency": settings.concurrency,
            "counts": counts,
            "failures": failures,
        }
        reports = output / "reports"
        reports.mkdir(exist_ok=True)
        report_path = reports / f"{time.time_ns()}.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(
            json.dumps({"report": str(report_path), "export": str(output / "standard")})
        )
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main(parse_settings()))
