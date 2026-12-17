"""Project measured token onsets onto fixed 320 ms dialogue chunks."""

import math
import unicodedata
from copy import deepcopy
from pathlib import Path
from typing import TypedDict

from src.chunkwise_format import DialogueRecord


class AlignedToken(TypedDict):
    text: str
    start_time: float
    end_time: float


def repair_alignment(
    timestamps: list[AlignedToken], duration: float
) -> tuple[list[AlignedToken], list[dict[str, object]]]:
    if not math.isfinite(duration) or duration <= 0 or not timestamps:
        raise ValueError("Positive finite duration and alignment tokens are required")
    for token in timestamps:
        if not all(math.isfinite(token[key]) for key in ("start_time", "end_time")):
            raise ValueError("Alignment timestamps must be finite")
    coordinates = {}
    for key in ("start_time", "end_time"):
        # Note (Codex): Isotonic regression pools inverted neighbors without reordering text.
        blocks: list[tuple[float, int]] = []
        for token in timestamps:
            blocks.append((min(duration, max(0.0, token[key])), 1))
            while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
                right, right_count = blocks.pop()
                left, left_count = blocks.pop()
                count = left_count + right_count
                blocks.append(
                    ((left * left_count + right * right_count) / count, count)
                )
        coordinates[key] = [value for value, count in blocks for _ in range(count)]
    repaired = []
    changes = []
    for index, token in enumerate(timestamps):
        start = coordinates["start_time"][index]
        stop = max(start, coordinates["end_time"][index])
        difference = max(
            abs(start - token["start_time"]), abs(stop - token["end_time"])
        )
        if difference > 0.32 + 1e-9:
            raise ValueError(
                "Alignment repair exceeds one 320 ms chunk; realignment or regeneration required"
            )
        corrected: AlignedToken = {
            "text": token["text"],
            "start_time": start,
            "end_time": stop,
        }
        if difference > 1e-9:
            changes.append(
                {"index": index, "original": dict(token), "corrected": dict(corrected)}
            )
        repaired.append(corrected)
    if len(changes) > max(2, math.ceil(len(timestamps) * 0.05)):
        raise ValueError(
            "Alignment needs widespread timestamp repair; realignment or regeneration required"
        )
    same_onset_count = 1
    for previous, current in zip(repaired, repaired[1:]):
        if abs(current["start_time"] - previous["start_time"]) < 1e-9:
            same_onset_count += 1
        else:
            same_onset_count = 1
        if same_onset_count >= 8:
            raise ValueError(
                "Alignment collapses eight or more units onto one onset; realignment or regeneration required"
            )
    zero_duration_count = sum(
        token["end_time"] - token["start_time"] < 1e-9 for token in repaired
    )
    if len(repaired) >= 16 and zero_duration_count / len(repaired) > 0.3:
        raise ValueError(
            "Alignment has excessive zero-duration units; realignment or regeneration required"
        )
    return repaired, changes


def project_alignment(
    text: str, timestamps: list[AlignedToken], duration: float
) -> list[str]:
    timestamps, _ = repair_alignment(timestamps, duration)
    positions = [
        index
        for index, char in enumerate(text)
        if unicodedata.category(char)[0] in "LN" or char == "'"
    ]
    normalized = "".join(text[index] for index in positions).lower()
    aligned = "".join(token["text"] for token in timestamps).lower()
    if not timestamps or normalized != aligned:
        raise ValueError("Alignment text coverage does not match source text")
    chunks = [""] * max(1, math.ceil(duration / 0.32))
    cursor = 0
    previous_start = 0.0
    for index, token in enumerate(timestamps):
        start = token["start_time"]
        stop = token["end_time"]
        if not (previous_start <= start <= stop <= duration + 0.08):
            raise ValueError("Alignment timestamps are outside audio or non-monotonic")
        previous_start = start
        start_char = 0 if index == 0 else positions[cursor]
        cursor += len(token["text"])
        stop_char = len(text) if cursor == len(positions) else positions[cursor]
        chunk_index = math.floor((start + 0.08 + 1e-9) / 0.32)
        if chunk_index >= len(chunks):
            chunks.extend([""] * (chunk_index + 1 - len(chunks)))
        chunks[chunk_index] += text[start_char:stop_char]
    return chunks


def alignment_to_record(
    record: DialogueRecord,
    timestamps: list[AlignedToken],
    duration: float,
    audio_path: Path,
) -> dict[str, object]:
    messages = record["complete_content"]
    if not messages or len(record["people"]) != 2:
        raise ValueError("A nonempty two-speaker conversation is required")
    if any(message["people_id"] not in (0, 1) for message in messages):
        raise ValueError("Speaker IDs must be 0 or 1")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Audio duration must be finite and positive")
    timestamps, repairs = repair_alignment(timestamps, duration)
    projected = project_alignment(
        " ".join(message["text"] for message in messages), timestamps, duration
    )
    dense = [{"person_0": "", "person_1": ""} for _ in projected]
    token_index = 0
    for message in messages:
        remaining = sum(
            unicodedata.category(char)[0] in "LN" or char == "'"
            for char in message["text"]
        )
        start_index = token_index
        while remaining > 0:
            remaining -= len(timestamps[token_index]["text"])
            token_index += 1
        if remaining < 0:
            raise ValueError("An alignment unit crosses a source message boundary")
        message_chunks = project_alignment(
            message["text"], timestamps[start_index:token_index], duration
        )
        key = f"person_{message['people_id']}"
        for index, text in enumerate(message_chunks):
            dense[index][key] += text
    for speaker_id in range(2):
        expected = "".join(
            message["text"]
            for message in messages
            if message["people_id"] == speaker_id
        )
        if "".join(chunk[f"person_{speaker_id}"] for chunk in dense) != expected:
            raise ValueError("Projected text differs from source speaker text")
    chunks = [
        {
            "chunk_id": index,
            "time": {
                "time_begin": round(index * 0.32, 3),
                "time_end": round((index + 1) * 0.32, 3),
            },
            "content": content,
        }
        for index, content in enumerate(dense)
    ]
    blocks = [
        "".join(
            f"<S{speaker_id + 1}>{content[f'person_{speaker_id}']}"
            for speaker_id in range(2)
            if content[f"person_{speaker_id}"]
        )
        or "<silence>1"
        for content in dense
    ]
    output = deepcopy(record)
    output.pop("split", None)
    output.update(
        {
            "record_id": record["id"],
            "num_person": 2,
            "chunk_ms": 320,
            "time_len": round(len(dense) * 0.32, 3),
            "audio_duration": duration,
            "audio_path": [str(audio_path.resolve())],
            "chunkwised_content": chunks,
            "duplex_text": "<chunk>".join(blocks),
            "valid_format": True,
            "ready": True,
            "ready_reasons": [],
            "chunkwise_strategy": "tts_forced_align",
            "annotation_version": "moss-ttsd-qwen-align-v1",
            "alignment_repairs": repairs,
        }
    )
    return output
