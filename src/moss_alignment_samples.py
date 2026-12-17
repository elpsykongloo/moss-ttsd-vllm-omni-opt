"""Retain real bilingual dialogue audio and alignment diagnostics for inspection."""

import argparse
import asyncio
import base64
import hashlib
import json
import time
from pathlib import Path
from typing import cast

import httpx
import soundfile as sf

from src.tts_align_chunks import alignment_to_record
from src.chunkwise_format import DialogueRecord
from src.moss_chunkwise import select_reference_pair


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--speaker-two-cn-reference-id", required=True)
    parser.add_argument("--speaker-two-en-reference-id", required=True)
    parser.add_argument("--languages", nargs="+", choices=("CN", "EN"), required=True)
    parser.add_argument("--per-language", type=int, required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--tts-url", required=True)
    parser.add_argument("--align-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--top-p", type=float, required=True)
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--attempts", type=int, required=True)
    args = parser.parse_args()
    if args.per_language < 1 or not 1 <= args.concurrency <= 256 or args.attempts < 1:
        parser.error("Sample count must be positive and concurrency must be 1..256")
    if len(set(args.languages)) != len(args.languages):
        parser.error("Languages must be unique")
    output = args.output.resolve()
    if not output.is_relative_to(Path.cwd()):
        parser.error("Sample output must stay inside the project")
    output.mkdir(parents=True, exist_ok=True)
    registry = json.loads((args.reference_root / "references.json").read_text())
    pools = {
        language: [r for r in registry["references"] if r["language"] == language]
        for language in args.languages
    }
    selected = []
    counts = {language: 0 for language in args.languages}
    with args.input.open() as stream:
        for line in stream:
            record = json.loads(line)
            language = record["language"]
            if language in counts and counts[language] < args.per_language:
                selected.append(record)
                counts[language] += 1
            if all(count == args.per_language for count in counts.values()):
                break
    if any(count != args.per_language for count in counts.values()):
        raise ValueError(f"Not enough bilingual source records: {counts}")
    capacity = asyncio.Semaphore(args.concurrency)
    started = time.monotonic()
    async with httpx.AsyncClient(timeout=args.timeout, trust_env=False) as client:

        async def process(record: DialogueRecord) -> dict[str, object]:
            async with capacity:
                sample_started = time.monotonic()
                directory = output / record["language"] / record["id"]
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "source.json").write_text(
                    json.dumps(record, ensure_ascii=False, indent=2)
                )
                audio_path = directory / "audio.wav"
                outcome = {"id": record["id"], "language": record["language"]}
                try:
                    if not audio_path.exists():
                        speaker_two_id = (
                            args.speaker_two_cn_reference_id
                            if record["language"] == "CN"
                            else args.speaker_two_en_reference_id
                        )
                        voices = select_reference_pair(
                            pools[record["language"]], record["id"], speaker_two_id
                        )
                        encoded = []
                        for voice in voices:
                            audio = (args.reference_root / voice["path"]).read_bytes()
                            if hashlib.sha256(audio).hexdigest() != voice["sha256"]:
                                raise ValueError("Reference audio hash mismatch")
                            encoded.append(
                                "data:audio/wav;base64,"
                                + base64.b64encode(audio).decode("ascii")
                            )
                        response = await client.post(
                            f"{args.tts_url}/v1/audio/speech",
                            json={
                                "model": args.model,
                                "voice": "default",
                                "input": " ".join(
                                    f"[S{m['people_id'] + 1}] {m['text']}"
                                    for m in record["complete_content"]
                                ),
                                "ref_audio": encoded[0],
                                "ref_audio_2": encoded[1],
                                "response_format": "wav",
                                "max_new_tokens": args.max_new_tokens,
                                "extra_params": {
                                    "temperature": args.temperature,
                                    "top_p": args.top_p,
                                    "top_k": args.top_k,
                                },
                            },
                        )
                        if response.is_error:
                            raise ValueError(
                                f"TTS {response.status_code}: {response.text}"
                            )
                        audio_path.write_bytes(response.content)
                        (directory / "tts.json").write_text(
                            json.dumps(
                                {
                                    "references": voices,
                                    "headers": dict(response.headers),
                                },
                                ensure_ascii=False,
                                indent=2,
                            )
                        )
                    waveform, sample_rate = sf.read(audio_path)
                    duration = len(waveform) / sample_rate
                    outcome["audio_seconds"] = duration
                    aligned = await client.post(
                        f"{args.align_url}/align",
                        json={
                            "audio": str(audio_path),
                            "text": " ".join(
                                m["text"] for m in record["complete_content"]
                            ),
                            "language": (
                                "Chinese" if record["language"] == "CN" else "English"
                            ),
                        },
                    )
                    if aligned.is_error:
                        raise ValueError(f"Align {aligned.status_code}: {aligned.text}")
                    payload = aligned.json()
                    (directory / "alignment.json").write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2)
                    )
                    converted = alignment_to_record(
                        record, payload["timestamps"], duration, audio_path
                    )
                    converted["audio_retained"] = True
                    (directory / "chunkwise.json").write_text(
                        json.dumps(converted, ensure_ascii=False, indent=2)
                    )
                except (ValueError, httpx.HTTPError, sf.LibsndfileError) as error:
                    outcome.update(success=False, error=str(error))
                else:
                    outcome["success"] = True
                outcome["seconds"] = time.monotonic() - sample_started
                (directory / "result.json").write_text(json.dumps(outcome, indent=2))
                print(json.dumps(outcome), flush=True)
                return outcome

        async def retry(record: DialogueRecord) -> dict[str, object]:
            for attempt in range(1, args.attempts + 1):
                outcome = await process(record)
                outcome["attempt"] = attempt
                if outcome["success"]:
                    return outcome
                directory = output / record["language"] / record["id"]
                archive = directory / f"failed-{time.time_ns()}"
                archive.mkdir()
                for name in ("audio.wav", "alignment.json", "tts.json", "result.json"):
                    path = directory / name
                    if path.exists():
                        path.rename(archive / name)
            return outcome

        outcomes = await asyncio.gather(
            *(retry(cast(DialogueRecord, record)) for record in selected)
        )
    report = {"seconds": time.monotonic() - started, "outcomes": outcomes}
    (output / "report.json").write_text(json.dumps(report, indent=2))
    for language in args.languages:
        with (output / f"{language}.jsonl").open("w") as stream:
            for outcome in outcomes:
                if outcome["language"] == language and outcome["success"]:
                    path = output / language / outcome["id"] / "chunkwise.json"
                    stream.write(
                        json.dumps(json.loads(path.read_text()), ensure_ascii=False)
                        + "\n"
                    )
    if not all(outcome["success"] for outcome in outcomes):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
