import re
from pathlib import Path
from typing import TypedDict, cast


class Person(TypedDict, total=False):
    people_id: int
    prompt: str
    description: str
    words: int
    chunk_participation_pct: float


class Turn(TypedDict):
    people_id: int
    text: str


class DialogueRecord(TypedDict, total=False):
    id: str
    record_id: str
    dataset: str
    data_path: str
    class_name: str
    sub_class: str
    language: str
    time_len: float
    topic: str
    key_word: list[str]
    people: list[Person]
    complete_content: list[Turn]
    chunkwised_content: list[dict[str, object]]
    valid_format: bool
    duplex_text: str
    num_person: int


SPEAKER_PATTERN = re.compile(r"<S([1-5])>")
CONTROL_PATTERN = re.compile(r"<(?:S[0-9]+|chunk|silence)>")
SILENCE_PATTERN = re.compile(r"<silence>([1-9][0-9]*)")


def parse_chunks(text: str, speaker_count: int) -> list[dict[str, object]]:
    cleaned = text.strip()
    chunks: list[dict[str, object]] = []
    blocks = cleaned.split("<chunk>")
    for chunk_index, block in enumerate(blocks):
        if not block.strip() and chunk_index == len(blocks) - 1 and chunks:
            continue
        silence = SILENCE_PATTERN.fullmatch(block.strip())
        if silence:
            for _ in range(int(silence[1])):
                chunks.append({"speakers": []})
            continue
        turns = SPEAKER_PATTERN.split(block)
        speaker_numbers = turns[1::2]
        if turns[0].strip() or not speaker_numbers:
            raise ValueError(
                f"Invalid voiced chunk structure at chunk {chunk_index}: {block[:240]!r}. "
                "Voiced chunks require <S1> to <S5>; silence must be <silence> followed by a positive integer."
            )
        speaker_text: dict[int, str] = {}
        for speaker_number, content in zip(speaker_numbers, turns[2::2]):
            if (
                int(speaker_number) > speaker_count
                or not content.strip()
                or CONTROL_PATTERN.search(content)
            ):
                raise ValueError(
                    f"Invalid speaker or text in voiced chunk: {block[:160]!r}"
                )
            speaker_id = int(speaker_number) - 1
            speaker_text[speaker_id] = speaker_text.get(speaker_id, "") + content
        chunks.append(
            {
                "speakers": [
                    {"speaker_id": speaker_id, "text": content}
                    for speaker_id, content in speaker_text.items()
                ]
            }
        )
    if not chunks:
        raise ValueError("Generated output contains no chunks")
    return chunks


def chunks_to_record(
    record: DialogueRecord, generated_text: str, data_path: Path
) -> dict[str, object]:
    chunks = parse_chunks(generated_text, int(record["num_person"]))
    dense = []
    for chunk in chunks:
        content = {
            f"person_{person_id}": "" for person_id in range(int(record["num_person"]))
        }
        for speaker in cast(list[dict[str, object]], chunk["speakers"]):
            content[f"person_{speaker['speaker_id']}"] = str(speaker["text"])
        dense.append(content)
    chunkwise = []
    chunk_index = 0
    while chunk_index < len(dense):
        content = dense[chunk_index]
        if any(content.values()):
            chunkwise.append(
                {
                    "chunk_id": chunk_index,
                    "time": {
                        "time_begin": round(chunk_index * 0.32, 3),
                        "time_end": round((chunk_index + 1) * 0.32, 3),
                    },
                    "content": content,
                }
            )
            chunk_index += 1
        else:
            silence_stop = chunk_index + 1
            while silence_stop < len(dense) and not any(dense[silence_stop].values()):
                silence_stop += 1
            silence_count = silence_stop - chunk_index
            compressed_count = silence_count.bit_length()
            for interval in range(compressed_count):
                interval_start = (
                    chunk_index + silence_count * interval // compressed_count
                )
                interval_stop = (
                    chunk_index + silence_count * (interval + 1) // compressed_count
                )
                chunkwise.append(
                    {
                        "chunk_id": interval_start,
                        "time": {
                            "time_begin": round(interval_start * 0.32, 3),
                            "time_end": round(interval_stop * 0.32, 3),
                        },
                        "content": content,
                    }
                )
            chunk_index = silence_stop
    output = dict(record)
    output.update(
        {
            "record_id": record["id"],
            "dataset": record.get("dataset", "unknown"),
            "data_path": record.get("data_path", str(data_path.parent.resolve())),
            "num_person": int(record["num_person"]),
            "time_len": round(len(dense) * 0.32, 3),
            "chunk_ms": 320,
            "duplex_text": generated_text.strip(),
            "chunkwised_content": chunkwise,
            "valid_format": True,
        }
    )
    output.pop("class_name", None)
    output.setdefault("class", record.get("class_name", "chitchat"))
    return output
