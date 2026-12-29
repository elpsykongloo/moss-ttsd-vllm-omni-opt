#!/usr/bin/env python3
import hashlib
import io
import json
import os
import pathlib
import re
import shutil
from collections import Counter
import zstandard as zstd

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = pathlib.Path(os.environ.get("MOSS_CAMPAIGN_BASE", PROJECT_ROOT.parent))
EXISTING_INPUTS = [
    PROJECT_ROOT / "data/v14_35676_input",
    PROJECT_ROOT / "data/v14_new_121k_input",
]
ARCHIVE_FILES = [
    BASE / "v14_supplement_archive/local_v121_v13x.jsonl.zst",
    BASE / "v14_supplement_archive/remote_tmp_v134_v136_v145tail.jsonl.zst",
]
OUT_ROOT = PROJECT_ROOT / "data/v14_supplement_15k_input"
WS_RE = re.compile(r"\s+")


def content_hash(lang: str, turns: list[dict]) -> str:
    norm = [f"{t['people_id']}:{WS_RE.sub(' ', t['text'].strip())}" for t in turns]
    return hashlib.sha256((f"{lang}||" + "\n".join(norm)).encode("utf-8")).hexdigest()


def load_existing():
    hashes, ids = set(), set()
    n = 0
    for root in EXISTING_INPUTS:
        if not root.exists():
            continue
        for p in sorted(root.rglob("distilled*.jsonl")):
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    n += 1
                    ids.add(str(obj["id"]))
                    lang = str(obj.get("language") or "CN").upper()
                    hashes.add(content_hash(lang, obj.get("complete_content") or []))
    return n, hashes, ids


def normalize_messages(msgs: list[dict]) -> tuple[list[dict], int, Counter]:
    turns = []
    empty_dropped = 0
    roles_dropped = Counter()
    for m in msgs or []:
        role = str(m.get("role") or "").strip().lower()
        text = str(m.get("content") if "content" in m else m.get("text") or "").strip()
        if not text:
            empty_dropped += 1
            continue
        if role == "user":
            pid = 0
        elif role == "assistant":
            pid = 1
        else:
            roles_dropped[role or "unknown"] += 1
            continue
        if turns and turns[-1]["people_id"] == pid:
            sep = " " if text[0].isascii() else ""
            turns[-1]["text"] = turns[-1]["text"] + sep + text
        else:
            turns.append({"people_id": pid, "text": text})
    return turns, empty_dropped, roles_dropped


def infer_model(obj: dict) -> str:
    meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
    for src in (obj, meta):
        for k in ("assistant_model", "model", "generator_model"):
            if src.get(k):
                return str(src[k])
    fam = str(obj.get("assistant_family") or meta.get("assistant_family") or "").lower()
    if fam == "openai":
        return "gpt-6-luna"
    if fam == "gemini":
        return "gemini-3.8-flash"
    return fam or "unknown"


def main():
    old_n, seen_hashes, seen_ids = load_existing()
    existing_hashes_only = set(seen_hashes)
    print(f"Loaded existing inputs: {old_n:,d} records ({len(seen_hashes):,d} unique hashes)")

    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    by_batch_rows = {}
    batch_stats = {}
    totals = Counter()
    total_langs = Counter()
    total_models = Counter()

    for af in ARCHIVE_FILES:
        with open(af, "rb") as fh:
            with zstd.ZstdDecompressor().stream_reader(fh) as r:
                for line in io.TextIOWrapper(r, encoding="utf-8"):
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    bname = str(obj.get("_source_batch") or "supp_misc")
                    pgroup = str(obj.get("_pool_group") or bname)
                    strict_std = bool(obj.get("_strict_standard", False))

                    st = batch_stats.setdefault(bname, {
                        "pool_group": pgroup,
                        "strict_standard": strict_std,
                        "raw": 0, "kept": 0, "dup_old": 0, "dup_new": 0, "invalid": 0,
                        "langs": Counter(), "models": Counter(), "roles_dropped": Counter(),
                    })
                    st["raw"] += 1
                    totals["raw"] += 1

                    lang = str(obj.get("language") or "CN").strip().upper()
                    if lang.startswith("ZH"):
                        lang = "CN"
                    elif lang.startswith("EN"):
                        lang = "EN"
                    turns, _, rdrop = normalize_messages(obj.get("messages") or [])
                    st["roles_dropped"] += rdrop
                    if len(turns) < 2 or lang not in ("CN", "EN"):
                        st["invalid"] += 1
                        totals["invalid"] += 1
                        continue

                    chash = content_hash(lang, turns)
                    if chash in seen_hashes:
                        if chash in existing_hashes_only:
                            st["dup_old"] += 1
                            totals["dup_old"] += 1
                        else:
                            st["dup_new"] += 1
                            totals["dup_new"] += 1
                        continue
                    seen_hashes.add(chash)

                    orig_id = str(obj.get("dialogue_id") or obj.get("id") or f"{bname}_row{st['raw']}")
                    cand_id = f"{bname}__{orig_id}"
                    if cand_id in seen_ids:
                        k = 2
                        while f"{cand_id}__d{k}" in seen_ids:
                            k += 1
                        cand_id = f"{cand_id}__d{k}"
                    seen_ids.add(cand_id)

                    meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
                    model = infer_model(obj)
                    rec = {
                        "id": cand_id,
                        "original_dialogue_id": orig_id,
                        "source_batch": bname,
                        "pool_group": pgroup,
                        "strict_standard": strict_std,
                        "language": lang,
                        "category_id": str(obj.get("category_id") or ("002" if obj.get("setup") else "001")),
                        "assistant_model": model,
                        "seed_id": obj.get("seed_id"),
                        "family_id": obj.get("family_id") or meta.get("family_id"),
                        "people": [{"people_id": 0}, {"people_id": 1}],
                        "complete_content": turns,
                        "source_meta": {
                            "stratum": obj.get("stratum"),
                            "assistant_family": obj.get("assistant_family") or meta.get("assistant_family"),
                            "track": meta.get("track"),
                            "core_action": meta.get("core_action"),
                            "schema_version": obj.get("schema_version"),
                        },
                    }
                    by_batch_rows.setdefault(bname, []).append(rec)
                    st["kept"] += 1
                    st["langs"][lang] += 1
                    st["models"][model] += 1
                    totals["kept"] += 1
                    total_langs[lang] += 1
                    total_models[model] += 1

    # Write clean dataset folders (keep <= 10K per folder; v1_2_1_wave_10k is 9,798 <= 10K!)
    shards_manifest = {}
    for bname in sorted(by_batch_rows):
        rows = by_batch_rows[bname]
        sdir = OUT_ROOT / bname
        sdir.mkdir(parents=True, exist_ok=True)
        out_jsonl = sdir / f"distilled_{bname}.jsonl"
        with open(out_jsonl, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        shards_manifest[bname] = {"count": len(rows), "langs": dict(Counter(r["language"] for r in rows))}

    for bname, st in sorted(batch_stats.items()):
        st["langs"] = dict(st["langs"])
        st["models"] = dict(st["models"])
        st["roles_dropped"] = dict(st["roles_dropped"])
        print(f"  [{bname:20s}] raw={st['raw']:5,d} kept={st['kept']:5,d} dup_old={st['dup_old']:3d} dup_new={st['dup_new']:3d} inv={st['invalid']:2d} langs={st['langs']}")

    manifest = {
        "existing_pool_count": old_n,
        "totals": dict(totals),
        "total_langs": dict(total_langs),
        "total_models": dict(total_models),
        "batches": batch_stats,
        "shards": shards_manifest,
    }
    (OUT_ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE! Supplemental unique dialogues ready for TTS: {totals['kept']:,d} across {len(shards_manifest)} datasets | langs={dict(total_langs)}")


if __name__ == "__main__":
    main()
