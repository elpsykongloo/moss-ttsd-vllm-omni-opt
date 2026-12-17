import argparse
import asyncio
import base64
import hashlib
import io
import json
import time
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

from src.tts_align_chunks import project_alignment


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test MOSS speech and alignment services."
    )
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--requests", type=int, required=True)
    parser.add_argument("--language", choices=("CN", "EN"), required=True)
    parser.add_argument(
        "--dialogue", action=argparse.BooleanOptionalAction, required=True
    )
    parser.add_argument("--align", action=argparse.BooleanOptionalAction, required=True)
    parser.add_argument("--input-jsonl", type=Path)
    parser.add_argument("--record-index", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--tts-url", required=True)
    parser.add_argument("--align-url", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--request-timeout-seconds", type=float, required=True)
    args = parser.parse_args()
    if not 1 <= args.concurrency <= 256 or args.requests < 1:
        parser.error(
            "Concurrency must be between 1 and 256 and requests must be positive."
        )
    if args.record_index < 0 or not 1 <= args.max_new_tokens <= 4096:
        parser.error(
            "Record index must be nonnegative and token limit must be 1..4096."
        )
    source_record = None
    if args.input_jsonl:
        with args.input_jsonl.open() as stream:
            for index, line in enumerate(stream):
                if index == args.record_index:
                    source_record = json.loads(line)
                    break
        if source_record is None:
            raise ValueError("Record index is outside the input file")
        if source_record["language"] not in ("CN", "EN"):
            raise ValueError("Source language must be CN or EN")
        args.language = source_record["language"]
    references_root = args.reference_root.resolve()
    registry = json.loads((references_root / "references.json").read_text())
    references = [
        reference
        for reference in registry["references"]
        if reference["language"] == args.language
    ][:2]
    if len(references) < 2:
        raise ValueError("Two language-matched reference voices are required")
    encoded_references = []
    for reference in references:
        audio = (references_root / reference["path"]).read_bytes()
        if hashlib.sha256(audio).hexdigest() != reference["sha256"]:
            raise ValueError("Reference audio SHA-256 mismatch")
        encoded_references.append(
            "data:audio/wav;base64," + base64.b64encode(audio).decode("ascii")
        )
    if args.language == "CN":
        utterances = [
            "今天事情有点多，我该怎么安排？",
            "嗯，先挑最重要的一件处理，再安排剩下的。",
        ]
        language = "Chinese"
    else:
        utterances = [
            "I have a busy day. Where should I start?",
            "Well, start with the most important task, then plan the rest.",
        ]
        language = "English"
    if source_record is not None:
        messages = source_record["complete_content"]
        if not messages:
            raise ValueError("Source conversation is empty")
        if any(message["people_id"] not in (0, 1) for message in messages):
            raise ValueError("Only two speakers are supported by this test")
        utterances = [message["text"] for message in messages]
        speech = " ".join(
            f"[S{message['people_id'] + 1}] {message['text']}" for message in messages
        )
        transcript = " ".join(utterances)
        args.dialogue = True
    elif args.dialogue:
        speech = " ".join(
            f"[S{index + 1}] {text}" for index, text in enumerate(utterances)
        )
        transcript = " ".join(utterances)
    else:
        speech = f"[S1] {utterances[0]}"
        transcript = utterances[0]
    payload = {
        "model": args.model_name,
        "input": speech,
        "voice": "default",
        "ref_audio": encoded_references[0],
        "response_format": "wav",
        "max_new_tokens": args.max_new_tokens,
    }
    if args.dialogue:
        payload["ref_audio_2"] = encoded_references[1]
    output = args.output_root.resolve() / str(time.time_ns())
    output.mkdir(parents=True)
    (output / "input.json").write_text(
        json.dumps(
            {
                "input": speech,
                "transcript": transcript,
                "reference_ids": [reference["id"] for reference in references],
                "source_id": source_record["id"] if source_record else None,
                "message_count": len(utterances) if args.dialogue else 1,
                "max_new_tokens": args.max_new_tokens,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    capacity = asyncio.Semaphore(args.concurrency)
    limits = httpx.Limits(
        max_connections=args.concurrency, max_keepalive_connections=args.concurrency
    )
    async with httpx.AsyncClient(
        timeout=args.request_timeout_seconds, limits=limits, trust_env=False
    ) as client:

        async def infer(index: int) -> dict[str, object]:
            async with capacity:
                started = time.monotonic()
                response = await client.post(
                    f"{args.tts_url}/v1/audio/speech", json=payload
                )
                if response.is_error:
                    raise ValueError(
                        f"TTS HTTP {response.status_code}: {response.text[:1000]}"
                    )
                waveform, sample_rate = sf.read(
                    io.BytesIO(response.content), dtype="float32"
                )
                if len(waveform) == 0 or not np.isfinite(waveform).all():
                    raise ValueError("Audio is empty or contains non-finite samples")
                peak = float(np.max(np.abs(waveform)))
                if peak < 0.001:
                    raise ValueError("Audio is near silent")
                if response.headers.get("X-Audio-Truncated", "").lower() == "true":
                    raise ValueError("Speech generation reached its token limit")
                audio_path = output / f"{index:04d}.wav"
                audio_path.write_bytes(response.content)
                duration = len(waveform) / sample_rate
                if args.align:
                    aligned = await client.post(
                        f"{args.align_url}/align",
                        json={
                            "audio": str(audio_path),
                            "text": transcript,
                            "language": language,
                        },
                    )
                    aligned.raise_for_status()
                    timestamps = aligned.json()["timestamps"]
                    chunks = project_alignment(transcript, timestamps, duration)
                    (output / f"{index:04d}.json").write_text(
                        json.dumps(
                            {
                                "text": transcript,
                                "timestamps": timestamps,
                                "chunks": chunks,
                            },
                            ensure_ascii=False,
                            indent=2,
                        )
                    )
                return {
                    "index": index,
                    "success": True,
                    "seconds": time.monotonic() - started,
                    "duration": duration,
                    "sample_rate": sample_rate,
                    "peak": peak,
                }

        started = time.monotonic()
        responses = await asyncio.gather(
            *(infer(index) for index in range(args.requests)), return_exceptions=True
        )
        outcomes = []
        for index, response in enumerate(responses):
            if isinstance(response, (httpx.HTTPError, ValueError, sf.LibsndfileError)):
                outcomes.append(
                    {"index": index, "success": False, "error": str(response)}
                )
            elif isinstance(response, BaseException):
                raise response
            else:
                outcomes.append(response)
    report = {
        "concurrency": args.concurrency,
        "seconds": time.monotonic() - started,
        "passed": sum(outcome["success"] is True for outcome in outcomes),
        "requests": args.requests,
        "align": args.align,
        "outcomes": outcomes,
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    print(
        json.dumps(
            {"report": str(output / "report.json"), **report}, ensure_ascii=False
        )
    )
    if report["passed"] != args.requests:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
