#!/usr/bin/env python3
import json
import os
import pathlib
import shutil
import time
from collections import Counter

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
ROOT = pathlib.Path(os.environ.get("MOSS_CHUNKWISE_ROOT", PROJECT_ROOT / "chunkwise_data"))
SRC_OLD = ROOT / "v14_35676_v3_1"
SRC_NEW = ROOT / "v14_new_121k_v3_1"
DST = ROOT / "v14_all_156899_v3_1"


def hardlink_or_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    t0 = time.time()
    if DST.exists():
        shutil.rmtree(DST)
    (DST / "standard" / "audio").mkdir(parents=True, exist_ok=True)
    (DST / "reports").mkdir(parents=True, exist_ok=True)

    seen_ids = set()
    dup_ids = 0
    total_records = 0
    total_flacs = 0
    total_bytes = 0
    total_audio_sec = 0.0
    missing_audio = 0
    unretained = 0

    by_lang = Counter()
    by_pool = Counter()
    by_model = Counter()
    by_strict = Counter()
    cn_refs = Counter()
    en_refs = Counter()
    per_dataset = {}

    sources = [("v14_35676_v3_1", SRC_OLD), ("v14_new_121k_v3_1", SRC_NEW)]
    for src_tag, src_root in sources:
        std_dir = src_root / "standard"
        for jp in sorted(std_dir.glob("*.jsonl")):
            ds = jp.stem
            dst_jp = DST / "standard" / jp.name
            hardlink_or_copy(jp, dst_jp)

            ds_audio_dst = DST / "standard" / "audio" / ds
            ds_audio_dst.mkdir(parents=True, exist_ok=True)

            ds_count = 0
            ds_langs = Counter()
            ds_sec = 0.0
            ds_bytes = 0

            with open(jp, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    rid = str(obj["id"])
                    if rid in seen_ids:
                        dup_ids += 1
                    else:
                        seen_ids.add(rid)

                    total_records += 1
                    ds_count += 1
                    lang = str(obj.get("language") or "?").upper()
                    by_lang[lang] += 1
                    ds_langs[lang] += 1
                    by_pool[str(obj.get("pool_group") or src_tag)] += 1
                    by_model[str(obj.get("assistant_model") or "unknown")] += 1
                    by_strict[bool(obj.get("strict_standard"))] += 1

                    dur = float(obj.get("audio_duration") or 0.0)
                    total_audio_sec += dur
                    ds_sec += dur

                    if not obj.get("audio_retained"):
                        unretained += 1

                    refs = (obj.get("tts_alignment") or {}).get("references") or []
                    if refs:
                        s1 = str(refs[0])
                        if lang == "CN":
                            cn_refs[s1] += 1
                        elif lang == "EN":
                            en_refs[s1] += 1

                    ap_list = obj.get("audio_path") or []
                    if isinstance(ap_list, str):
                        ap_list = [ap_list]
                    if not ap_list:
                        missing_audio += 1
                        continue
                    rel_ap = ap_list[0]
                    src_flac = src_root / rel_ap
                    dst_flac = DST / rel_ap
                    dst_flac.parent.mkdir(parents=True, exist_ok=True)
                    if not src_flac.exists() or src_flac.stat().st_size < 1000:
                        missing_audio += 1
                        continue
                    hardlink_or_copy(src_flac, dst_flac)
                    sz = dst_flac.stat().st_size
                    total_flacs += 1
                    total_bytes += sz
                    ds_bytes += sz

            per_dataset[ds] = {
                "origin": src_tag,
                "published": ds_count,
                "langs": dict(ds_langs),
                "audio_hours": round(ds_sec / 3600.0, 2),
                "flac_gib": round(ds_bytes / (1024**3), 2),
            }
            print(f"  Merged [{ds:22s}] ({src_tag}): {ds_count:6,d} recs | {ds_sec/3600:6.2f}h | {ds_bytes/(1024**3):5.2f} GiB")

    # Copy provenance reports
    for rpt in sorted((SRC_OLD / "reports").glob("*.json")):
        shutil.copy2(rpt, DST / "reports" / f"old_{rpt.name}")
    if (SRC_NEW / "reports").exists():
        for rpt in sorted((SRC_NEW / "reports").glob("*.json")):
            shutil.copy2(rpt, DST / "reports" / f"new_{rpt.name}")

    # Direct filesystem count verification of FLACs inside DST
    disk_flacs = sum(1 for _ in (DST / "standard" / "audio").rglob("*.flac"))

    elapsed = round(time.time() - t0, 1)
    summary = {
        "version": "v3.1_all_156899",
        "merged_at_unix": int(time.time()),
        "elapsed_merge_sec": elapsed,
        "total_input_raw": 156899,
        "total_published": total_records,
        "overall_pass_pct": round(100.0 * total_records / 156899.0, 2),
        "unique_ids": len(seen_ids),
        "duplicate_ids": dup_ids,
        "flacs_linked": total_flacs,
        "flacs_on_disk": disk_flacs,
        "exact_1to1": (total_records == total_flacs == disk_flacs == len(seen_ids) and missing_audio == 0 and unretained == 0),
        "missing_audio": missing_audio,
        "unretained": unretained,
        "total_audio_hours": round(total_audio_sec / 3600.0, 2),
        "total_flac_gib": round(total_bytes / (1024**3), 2),
        "by_language": dict(by_lang),
        "by_pool_group": dict(by_pool),
        "by_assistant_model": dict(by_model),
        "by_strict_standard": {str(k): v for k, v in by_strict.items()},
        "cn_s1_ref_distribution": dict(sorted(cn_refs.items())),
        "en_s1_ref_distribution": dict(sorted(en_refs.items())),
        "per_dataset": per_dataset,
    }
    out_sum = DST / "reports" / "v14_all_156899_v3_1_summary.json"
    out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n================ MERGE SUMMARY ================")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_dataset"}, ensure_ascii=False, indent=2))
    assert summary["exact_1to1"], f"INTEGRITY FAILED: {summary}"
    print("EXACT 1:1 VERIFIED OK!")


if __name__ == "__main__":
    main()
