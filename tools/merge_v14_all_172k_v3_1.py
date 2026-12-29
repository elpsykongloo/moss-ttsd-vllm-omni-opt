#!/usr/bin/env python3
import json
import os
import pathlib
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
ROOT = pathlib.Path(os.environ.get("MOSS_CHUNKWISE_ROOT", PROJECT_ROOT / "chunkwise_data"))
SRC_MAIN = ROOT / "v14_all_156899_v3_1"
SRC_SUPP = ROOT / "v14_supplement_15k_v3_1"
DST = ROOT / "v14_all_172k_v3_1"

TOTAL_INPUT_RAW = 172170  # 156,899 main + 15,271 supplemental


def walk_flacs(root_dir: pathlib.Path, base_root: pathlib.Path) -> dict[str, int]:
    """Recursively scan all *.flac under root_dir, returning {rel_posix_to_base_root: size_bytes}."""
    found: dict[str, int] = {}
    if not root_dir.exists():
        return found
    stack = [root_dir]
    while stack:
        cur = stack.pop()
        with os.scandir(cur) as it:
            for entry in it:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(pathlib.Path(entry.path))
                elif entry.name.endswith(".flac"):
                    p = pathlib.Path(entry.path)
                    rel = p.relative_to(base_root).as_posix()
                    found[rel] = entry.stat(follow_symlinks=False).st_size
    return found


def classify_macro_bucket(ds: str) -> str:
    if ds.startswith("v1_2_1"):
        return "A. v1.2.1_wave_10k"
    if ds.startswith("v1_3_") or ds.startswith("v13_3_"):
        return "B. v1.3.x_evolution_ladder"
    if ds.startswith("expiring_"):
        return "C. v1.4.0_expiring_quota"
    return "D. v1.4.0-v1.4.5_company_prod"


def scan_dataset(args: tuple[pathlib.Path, pathlib.Path, str]) -> dict:
    base_root, jp, origin = args
    ds = jp.stem
    audio_dir = base_root / "standard" / "audio" / ds
    disk_map = walk_flacs(audio_dir, base_root)

    ids = []
    langs = Counter()
    pools = Counter()
    models = Counter()
    stricts = Counter()
    cn_refs = Counter()
    en_refs = Counter()
    audio_sec = 0.0
    flac_bytes = 0
    missing_audio = 0
    unretained = 0
    matched_paths = set()
    first_flac_rel = None

    with open(jp, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rid = str(obj["id"])
            ids.append(rid)

            lang = str(obj.get("language") or "?").upper()
            langs[lang] += 1
            pools[str(obj.get("pool_group") or origin)] += 1
            models[str(obj.get("assistant_model") or "unknown")] += 1
            stricts[bool(obj.get("strict_standard"))] += 1

            dur = float(obj.get("audio_duration") or 0.0)
            audio_sec += dur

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
            rel_ap = ap_list[0].replace("\\", "/")
            sz = disk_map.get(rel_ap)
            if sz is None or sz < 1000:
                missing_audio += 1
                continue
            matched_paths.add(rel_ap)
            flac_bytes += sz
            if first_flac_rel is None:
                first_flac_rel = rel_ap

    orphan_flacs = len(disk_map) - len(matched_paths)
    return {
        "ds": ds,
        "origin": origin,
        "macro_bucket": classify_macro_bucket(ds),
        "ids": ids,
        "published": len(ids),
        "disk_flacs": len(disk_map),
        "matched_flacs": len(matched_paths),
        "orphan_flacs": orphan_flacs,
        "missing_audio": missing_audio,
        "unretained": unretained,
        "langs": langs,
        "pools": pools,
        "models": models,
        "stricts": stricts,
        "cn_refs": cn_refs,
        "en_refs": en_refs,
        "audio_sec": audio_sec,
        "flac_bytes": flac_bytes,
        "first_flac_rel": first_flac_rel,
    }


def main():
    t0 = time.time()
    print("=== PHASE 1: READ-ONLY PREFLIGHT ===")
    assert SRC_MAIN.exists(), f"Missing {SRC_MAIN}"
    assert SRC_SUPP.exists(), f"Missing {SRC_SUPP}"
    assert not DST.exists(), f"Destination already exists: {DST}"

    main_jsonls = sorted((SRC_MAIN / "standard").glob("*.jsonl"))
    supp_jsonls = sorted((SRC_SUPP / "standard").glob("*.jsonl"))
    main_stems = {p.stem for p in main_jsonls}
    supp_stems = {p.stem for p in supp_jsonls}
    overlap = main_stems & supp_stems
    assert not overlap, f"Dataset stem collision: {overlap}"
    print(f"Main shards: {len(main_jsonls)} | Supp shards: {len(supp_jsonls)} | Overlap: 0")

    # Inspect supplemental report failure breakdown
    supp_reports = sorted((SRC_SUPP / "reports").glob("*.json"))
    supp_fail_reasons = Counter()
    supp_report_meta = []
    for rpt in supp_reports:
        data = json.loads(rpt.read_text(encoding="utf-8"))
        supp_report_meta.append(
            {
                "file": rpt.name,
                "total": data.get("total"),
                "success": data.get("success"),
                "failed": data.get("failed"),
                "elapsed_seconds": data.get("elapsed_seconds"),
            }
        )
        for item in data.get("failures") or []:
            err = str(item.get("error") or "unknown")
            # normalize short bucket
            if "300-second aligner limit" in err:
                supp_fail_reasons["Audio > 300s aligner limit"] += 1
            elif "alignment" in err.lower() or "align" in err.lower():
                supp_fail_reasons[f"Alignment: {err[:80]}"] += 1
            else:
                supp_fail_reasons[err[:80]] += 1
    print("Supplemental report summary:", json.dumps(supp_report_meta, ensure_ascii=False))
    print("Supplemental failure breakdown:", json.dumps(dict(supp_fail_reasons.most_common(20)), ensure_ascii=False))

    # Preflight scan supplemental shards before mutating disk
    with ThreadPoolExecutor(max_workers=13) as ex:
        supp_pre = list(ex.map(scan_dataset, [(SRC_SUPP, p, "v14_supplement_15k_v3_1") for p in supp_jsonls]))

    supp_tot_pub = sum(r["published"] for r in supp_pre)
    supp_tot_disk = sum(r["disk_flacs"] for r in supp_pre)
    supp_tot_miss = sum(r["missing_audio"] for r in supp_pre)
    supp_tot_orph = sum(r["orphan_flacs"] for r in supp_pre)
    print(
        f"Supp preflight: published={supp_tot_pub:,} disk_flacs={supp_tot_disk:,} "
        f"missing={supp_tot_miss} orphan={supp_tot_orph}"
    )
    assert supp_tot_miss == 0, f"Supp missing audio: {supp_tot_miss}"
    assert supp_tot_orph == 0, f"Supp orphan flacs: {supp_tot_orph}"
    assert supp_tot_pub == supp_tot_disk, f"Supp mismatch: {supp_tot_pub} != {supp_tot_disk}"

    print("\n=== PHASE 2: ATOMIC CPFS MERGE (ZERO COPY) ===")
    os.rename(SRC_MAIN, DST)
    print(f"Renamed {SRC_MAIN.name} -> {DST.name}")

    for jp in supp_jsonls:
        ds = jp.stem
        dst_jp = DST / "standard" / jp.name
        assert not dst_jp.exists(), f"Already exists: {dst_jp}"
        os.rename(jp, dst_jp)

        src_aud = SRC_SUPP / "standard" / "audio" / ds
        dst_aud = DST / "standard" / "audio" / ds
        assert not dst_aud.exists(), f"Already exists: {dst_aud}"
        if src_aud.exists():
            os.rename(src_aud, dst_aud)

    (DST / "reports").mkdir(parents=True, exist_ok=True)
    for rpt in supp_reports:
        shutil.copy2(rpt, DST / "reports" / f"supp_{rpt.name}")
    print(f"Moved {len(supp_jsonls)} supplemental shards + {len(supp_reports)} reports into {DST.name} in {time.time()-t0:.2f}s")

    print("\n=== PHASE 3: FULL 37-SHARD PARALLEL 1:1 INTEGRITY VERIFICATION ===")
    all_jsonls = sorted((DST / "standard").glob("*.jsonl"))
    assert len(all_jsonls) == len(main_jsonls) + len(supp_jsonls), "Unexpected shard count!"

    origin_map = {}
    for s in main_stems:
        origin_map[s] = "v14_all_156899_v3_1"
    for s in supp_stems:
        origin_map[s] = "v14_supplement_15k_v3_1"

    with ThreadPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(scan_dataset, [(DST, p, origin_map[p.stem]) for p in all_jsonls]))

    seen_ids = set()
    dup_ids = 0
    total_records = 0
    total_disk_flacs = 0
    total_matched_flacs = 0
    total_missing = 0
    total_orphan = 0
    total_unretained = 0
    total_audio_sec = 0.0
    total_bytes = 0

    by_lang = Counter()
    by_pool = Counter()
    by_macro = {}
    by_model = Counter()
    by_strict = Counter()
    cn_refs = Counter()
    en_refs = Counter()
    per_dataset = {}

    for r in sorted(results, key=lambda x: (x["macro_bucket"], x["ds"])):
        for rid in r["ids"]:
            if rid in seen_ids:
                dup_ids += 1
            else:
                seen_ids.add(rid)

        total_records += r["published"]
        total_disk_flacs += r["disk_flacs"]
        total_matched_flacs += r["matched_flacs"]
        total_missing += r["missing_audio"]
        total_orphan += r["orphan_flacs"]
        total_unretained += r["unretained"]
        total_audio_sec += r["audio_sec"]
        total_bytes += r["flac_bytes"]

        by_lang.update(r["langs"])
        by_pool.update(r["pools"])
        by_model.update(r["models"])
        by_strict.update(r["stricts"])
        cn_refs.update(r["cn_refs"])
        en_refs.update(r["en_refs"])

        mb = r["macro_bucket"]
        if mb not in by_macro:
            by_macro[mb] = {"shards": 0, "published": 0, "CN": 0, "EN": 0, "audio_sec": 0.0, "bytes": 0}
        by_macro[mb]["shards"] += 1
        by_macro[mb]["published"] += r["published"]
        by_macro[mb]["CN"] += r["langs"].get("CN", 0)
        by_macro[mb]["EN"] += r["langs"].get("EN", 0)
        by_macro[mb]["audio_sec"] += r["audio_sec"]
        by_macro[mb]["bytes"] += r["flac_bytes"]

        per_dataset[r["ds"]] = {
            "macro_bucket": mb,
            "origin": r["origin"],
            "published": r["published"],
            "disk_flacs": r["disk_flacs"],
            "langs": dict(r["langs"]),
            "audio_hours": round(r["audio_sec"] / 3600.0, 2),
            "flac_gib": round(r["flac_bytes"] / (1024**3), 2),
        }
        print(
            f"  [{mb[:1]}] {r['ds']:24s} ({r['origin'][:10]}): "
            f"{r['published']:6,d} recs | disk={r['disk_flacs']:6,d} | "
            f"CN={r['langs'].get('CN',0):6,d} EN={r['langs'].get('EN',0):5,d} | "
            f"{r['audio_sec']/3600:6.2f}h | {r['flac_bytes']/(1024**3):5.2f} GiB"
        )

    # Check if there are any stray folders/files under standard/audio/ not belonging to the 37 shards
    audio_top_dirs = {p.name for p in (DST / "standard" / "audio").iterdir() if p.is_dir()}
    expected_dirs = {p.stem for p in all_jsonls}
    stray_audio_dirs = sorted(audio_top_dirs - expected_dirs)

    macro_summary = {}
    for mb, v in sorted(by_macro.items()):
        macro_summary[mb] = {
            "shards": v["shards"],
            "published": v["published"],
            "CN": v["CN"],
            "EN": v["EN"],
            "audio_hours": round(v["audio_sec"] / 3600.0, 2),
            "flac_gib": round(v["bytes"] / (1024**3), 2),
        }

    # Spot check actual FLAC decoding across 10 diverse shards (old + new)
    spot_targets = [
        "v1_2_1_wave_10k",
        "v1_3_2_ladder2",
        "v1_3_3_ladder2b",
        "v1_3_4_60_40_val",
        "v1_3_6_2k_accept",
        "v13_3_ladder3",
        "expiring_oai",
        "v141_prod_salvaged",
        "v145_oai_p07",
        "v145_oai_tail",
    ]
    res_by_ds = {r["ds"]: r for r in results}
    spot_checks = []
    try:
        import soundfile as sf
        for ds in spot_targets:
            if ds in res_by_ds and res_by_ds[ds]["first_flac_rel"]:
                fp = DST / res_by_ds[ds]["first_flac_rel"]
                info = sf.info(str(fp))
                spot_checks.append(
                    {
                        "ds": ds,
                        "path": res_by_ds[ds]["first_flac_rel"],
                        "sr": info.samplerate,
                        "ch": info.channels,
                        "fmt": info.format,
                        "sub": info.subtype,
                        "dur_s": round(info.duration, 2),
                    }
                )
    except Exception as e:
        spot_checks.append({"error": str(e)})

    exact_1to1 = (
        total_records == total_disk_flacs == total_matched_flacs == len(seen_ids)
        and dup_ids == 0
        and total_missing == 0
        and total_orphan == 0
        and total_unretained == 0
        and len(stray_audio_dirs) == 0
    )

    elapsed = round(time.time() - t0, 1)
    summary = {
        "version": "v3.1_all_172k",
        "path": str(DST),
        "merged_at_unix": int(time.time()),
        "elapsed_merge_verify_sec": elapsed,
        "shard_count": len(all_jsonls),
        "total_input_raw": TOTAL_INPUT_RAW,
        "total_published": total_records,
        "overall_pass_pct": round(100.0 * total_records / TOTAL_INPUT_RAW, 2),
        "unique_ids": len(seen_ids),
        "duplicate_ids": dup_ids,
        "flacs_matched": total_matched_flacs,
        "flacs_on_disk": total_disk_flacs,
        "stray_audio_dirs": stray_audio_dirs,
        "exact_1to1": exact_1to1,
        "missing_audio": total_missing,
        "orphan_flacs": total_orphan,
        "unretained": total_unretained,
        "total_audio_hours": round(total_audio_sec / 3600.0, 2),
        "total_flac_gib": round(total_bytes / (1024**3), 2),
        "by_macro_bucket": macro_summary,
        "by_language": dict(by_lang),
        "by_pool_group": dict(by_pool),
        "by_assistant_model": dict(by_model),
        "by_strict_standard": {str(k): v for k, v in by_strict.items()},
        "cn_s1_ref_distribution": dict(sorted(cn_refs.items())),
        "en_s1_ref_distribution": dict(sorted(en_refs.items())),
        "supp_failure_breakdown": dict(supp_fail_reasons.most_common(20)),
        "flac_spot_checks": spot_checks,
        "per_dataset": per_dataset,
    }

    out_sum = DST / "reports" / "v14_all_172k_v3_1_summary.json"
    out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ GRAND UNIFIED 172K SUMMARY ================")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_dataset"}, ensure_ascii=False, indent=2))
    assert exact_1to1, f"INTEGRITY FAILED: {summary}"
    print("\nEXACT 1:1 VERIFIED OK!")


if __name__ == "__main__":
    main()
