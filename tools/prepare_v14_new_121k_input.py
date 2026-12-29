#!/usr/bin/env python3
import hashlib
import io
import json
import os
import pathlib
import re
from collections import Counter
import zstandard as zstd

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = pathlib.Path(os.environ.get("MOSS_CAMPAIGN_BASE", PROJECT_ROOT.parent))
OLD_INPUT = PROJECT_ROOT / "data/v14_35676_input"
OUT_ROOT = PROJECT_ROOT / "data/v14_new_121k_input"
SHARD_SIZE = 10000

SOURCES = [
    ("v143_prod", "company_100k_v143", True, BASE / "v14_3_campaigns/company_prod_100k_v143/releases"),
    ("v144_prod", "company_100k_v144", True, BASE / "v14_4_campaigns/company_prod_100k_v144/releases"),
    ("v145_mix", "company_100k_v145", True, BASE / "v14_5_campaigns/company_prod_100k_v145/releases"),
    ("v145_oai", "company_100k_v145_oai", True, BASE / "v14_5_campaigns/company_prod_oai_multi100k_v145/releases"),
]

WS_RE = re.compile(r"\s+")

def content_hash(lang: str, turns: list[dict]) -> str:
    norm = [f"{t['people_id']}:{WS_RE.sub(' ', t['text'].strip())}" for t in turns]
    raw = f"{lang}||" + "\n".join(norm)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

def load_existing_hashes_and_ids():
    hashes = set()
    ids = set()
    n = 0
    for p in sorted(OLD_INPUT.rglob("distilled*.jsonl")):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                n += 1
                ids.add(str(obj["id"]))
                lang = str(obj.get("language") or "CN").upper()
                turns = obj.get("complete_content") or []
                hashes.add(content_hash(lang, turns))
    return n, hashes, ids

def load_lineage_map(chunk_dir: pathlib.Path) -> dict:
    lin_path = chunk_dir / "lineage.jsonl.zst"
    if not lin_path.exists():
        return {}
    out = {}
    with open(lin_path, "rb") as fh:
        with zstd.ZstdDecompressor().stream_reader(fh) as r:
            for line in io.TextIOWrapper(r, encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                did = obj.get("dialogue_id")
                if did:
                    out[str(did)] = obj
    return out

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

def infer_model(obj: dict, lin: dict) -> str:
    meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
    for src in (obj, meta, lin):
        for k in ("assistant_model", "model", "generator_model"):
            v = src.get(k)
            if v:
                return str(v)
    fam = str(obj.get("assistant_family") or meta.get("assistant_family") or lin.get("assistant_family") or "").lower()
    if fam == "openai":
        return "gpt-6-luna"
    if fam == "gemini":
        return "gemini-3.8-flash"
    return fam or "unknown"

def main():
    old_n, seen_hashes, seen_ids = load_existing_hashes_and_ids()
    print(f"Loaded existing v14_35676_input: {old_n:,} records ({len(seen_hashes):,} unique hashes)")

    if OUT_ROOT.exists():
        import shutil
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    manifest = {
        "existing_v14_35676_count": old_n,
        "total_raw_scanned": 0,
        "total_kept_new": 0,
        "total_dup_vs_existing": 0,
        "total_dup_within_new": 0,
        "total_skipped_invalid": 0,
        "total_langs": Counter(),
        "total_models": Counter(),
        "batches": {},
        "shards": {},
    }

    existing_hashes_only = set(seen_hashes)

    for batch_name, pool_group, strict_std, rel_dir in SOURCES:
        chunks = sorted(rel_dir.glob("chunk_*/dialogues.jsonl.zst"))
        b_stats = {
            "chunks": len(chunks),
            "raw_count": 0,
            "kept_count": 0,
            "dup_vs_existing": 0,
            "dup_within_new": 0,
            "skipped_invalid": 0,
            "empty_turns_dropped": 0,
            "disambiguated_ids": 0,
            "langs": Counter(),
            "models": Counter(),
            "roles_dropped": Counter(),
        }
        kept_records = []
        for cf in chunks:
            lin_map = load_lineage_map(cf.parent)
            chunk_tag = cf.parent.name
            with open(cf, "rb") as fh:
                with zstd.ZstdDecompressor().stream_reader(fh) as r:
                    for line in io.TextIOWrapper(r, encoding="utf-8"):
                        line = line.strip()
                        if not line:
                            continue
                        b_stats["raw_count"] += 1
                        manifest["total_raw_scanned"] += 1
                        obj = json.loads(line)
                        lang = str(obj.get("language") or "CN").strip().upper()
                        if lang not in ("CN", "EN"):
                            lang = "CN" if lang.startswith("ZH") else ("EN" if lang.startswith("EN") else lang)
                        turns, emp, rdrop = normalize_messages(obj.get("messages") or [])
                        b_stats["empty_turns_dropped"] += emp
                        b_stats["roles_dropped"] += rdrop
                        if len(turns) < 2 or lang not in ("CN", "EN"):
                            b_stats["skipped_invalid"] += 1
                            manifest["total_skipped_invalid"] += 1
                            continue
                        chash = content_hash(lang, turns)
                        if chash in seen_hashes:
                            if chash in existing_hashes_only:
                                b_stats["dup_vs_existing"] += 1
                                manifest["total_dup_vs_existing"] += 1
                            else:
                                b_stats["dup_within_new"] += 1
                                manifest["total_dup_within_new"] += 1
                            continue
                        seen_hashes.add(chash)

                        orig_id = str(obj.get("dialogue_id") or obj.get("id") or f"{chunk_tag}_line{b_stats['raw_count']}")
                        lin = lin_map.get(orig_id, {})
                        cand_id = f"{batch_name}__{orig_id}"
                        if cand_id in seen_ids:
                            suffix = 2
                            while f"{cand_id}__d{suffix}" in seen_ids:
                                suffix += 1
                            cand_id = f"{cand_id}__d{suffix}"
                            b_stats["disambiguated_ids"] += 1
                        seen_ids.add(cand_id)

                        model = infer_model(obj, lin)
                        meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
                        rec = {
                            "id": cand_id,
                            "original_dialogue_id": orig_id,
                            "source_batch": batch_name,
                            "source_chunk": chunk_tag,
                            "pool_group": pool_group,
                            "strict_standard": strict_std,
                            "language": lang,
                            "category_id": str(obj.get("category_id") or "001"),
                            "assistant_model": model,
                            "seed_id": obj.get("seed_id"),
                            "family_id": obj.get("family_id") or meta.get("family_id"),
                            "people": [{"people_id": 0}, {"people_id": 1}],
                            "complete_content": turns,
                            "source_meta": {
                                "stratum": obj.get("stratum") or lin.get("stratum"),
                                "assistant_family": obj.get("assistant_family") or meta.get("assistant_family") or lin.get("assistant_family"),
                                "track": meta.get("track"),
                                "core_action": meta.get("core_action"),
                                "schema_version": obj.get("schema_version"),
                            },
                        }
                        kept_records.append(rec)
                        b_stats["kept_count"] += 1
                        b_stats["langs"][lang] += 1
                        b_stats["models"][model] += 1
                        manifest["total_kept_new"] += 1
                        manifest["total_langs"][lang] += 1
                        manifest["total_models"][model] += 1

        # Write in <= SHARD_SIZE dataset directories
        if len(kept_records) <= SHARD_SIZE:
            shard_groups = [(batch_name, kept_records)]
        else:
            shard_groups = []
            for idx, start in enumerate(range(0, len(kept_records), SHARD_SIZE), 1):
                shard_groups.append((f"{batch_name}_p{idx:02d}", kept_records[start:start + SHARD_SIZE]))

        for sname, srows in shard_groups:
            sdir = OUT_ROOT / sname
            sdir.mkdir(parents=True, exist_ok=True)
            out_jsonl = sdir / f"distilled_{sname}.jsonl"
            with open(out_jsonl, "w", encoding="utf-8") as out_f:
                for r in srows:
                    out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
            slangs = Counter(r["language"] for r in srows)
            manifest["shards"][sname] = {"count": len(srows), "langs": dict(slangs)}

        b_stats["langs"] = dict(b_stats["langs"])
        b_stats["models"] = dict(b_stats["models"])
        b_stats["roles_dropped"] = dict(b_stats["roles_dropped"])
        manifest["batches"][batch_name] = b_stats
        print(f"[{batch_name}] raw={b_stats['raw_count']:,} kept={b_stats['kept_count']:,} dup_old={b_stats['dup_vs_existing']:,} dup_new={b_stats['dup_within_new']:,} inv={b_stats['skipped_invalid']:,} langs={b_stats['langs']}")

    manifest["total_langs"] = dict(manifest["total_langs"])
    manifest["total_models"] = dict(manifest["total_models"])
    (OUT_ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE! Total new unique dialogues ready for TTS: {manifest['total_kept_new']:,} across {len(manifest['shards'])} shards | langs={manifest['total_langs']} | models={manifest['total_models']}")

if __name__ == "__main__":
    main()
