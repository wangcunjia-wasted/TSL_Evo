"""Build and verify the read-only source & split manifest for W-Real (cc0_music_16k) and W-Field (DEMAND)."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import wave


REAL_TSL_DIR = Path(__file__).resolve().parent
TSL_ROOT = REAL_TSL_DIR.parents[1] / "TSL"
MANIFEST_V2_PATH = TSL_ROOT / "datasets_web" / "web_audio_manifest_v2.json"
DEMAND_MANIFEST_PATH = REAL_TSL_DIR / "data" / "demand_16k" / "demand_sample_manifest.json"
OUT_DIR = REAL_TSL_DIR / "runs" / "phase0_audit"

S56_DEV_EXPLORED_IDS = frozenset({"09", "12", "15", "21"})


def wav_meta(path: Path) -> dict:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        nframes = w.getnframes()
    return {
        "sample_rate": sr,
        "channels": ch,
        "frames": nframes,
        "duration_actual_sec": round(nframes / float(sr), 4),
    }


def parse_orig_source(orig_path: str) -> tuple[str, str]:
    if "/" in orig_path:
        host, rest = orig_path.split("/", 1)
    else:
        host, rest = "unknown", orig_path
    return host, rest


def build_manifest() -> dict:
    raw = json.loads(MANIFEST_V2_PATH.read_text(encoding="utf-8-sig"))
    cc0_rows = []
    split_ge60 = Counter()
    split_lt60 = Counter()
    by_artist = defaultdict(list)

    for item in raw["cc0_music"]:
        tid = str(item["track_id"])
        split = str(item["split"])
        path = Path(item["path"])
        if not path.is_file():
            raise FileNotFoundError(f"Missing cc0_music file: {path}")
        meta = wav_meta(path)
        dur = float(meta["duration_actual_sec"])
        ge60 = dur >= 60.0
        if ge60:
            split_ge60[split] += 1
        else:
            split_lt60[split] += 1

        host, title_raw = parse_orig_source(str(item.get("orig_path", "")))
        artist_key = str(item.get("artist_key", ""))
        by_artist[artist_key].append((tid, split))

        if split == "train":
            m2_exposure = "seen_as_5s_slices_in_stage6_m2_foldA"
            audit_exposure = "train_rule_fitting"
        elif split == "dev":
            m2_exposure = "unseen_artist_and_recording_for_m2_foldA"
            audit_exposure = "dev_explored_in_s56" if tid in S56_DEV_EXPLORED_IDS else "dev_clean_uninspected"
        else:
            m2_exposure = "unseen_artist_and_recording_for_m2_foldA"
            audit_exposure = "test_sealed_untouched"

        cc0_rows.append({
            "track_id": tid,
            "split": split,
            "is_ge_60s": ge60,
            "duration_sec": dur,
            "sample_rate": meta["sample_rate"],
            "channels": meta["channels"],
            "artist_key": artist_key,
            "host_domain": host,
            "orig_path": item.get("orig_path", ""),
            "filename": path.name,
            "path": str(path),
            "m2_pretrain_exposure": m2_exposure,
            "audit_exposure": audit_exposure,
        })

    # Verify strict artist_key disjointness across splits
    cross_split_artists = {
        k: v for k, v in by_artist.items() if len({sp for _, sp in v}) > 1
    }
    if cross_split_artists:
        raise AssertionError(f"Cross-split artist_key leak detected: {cross_split_artists}")

    # Manual + heuristic cross-track overlap audit (same work / same artist / similar ensemble)
    overlap_findings = [
        {
            "severity": "cross_split_same_work_different_movement_and_performer",
            "tracks": ["01 (train)", "12 (dev)"],
            "detail": (
                "Track 01 (Aaron Dunn - Goldberg Variations BWV 988 - Aria, train) and "
                "Track 12 (Kimiko Ishizaka - Variatio 19 a 1 Clav., BWV 988, dev) are "
                "different movements by different pianists from the same Bach work (BWV 988). "
                "Dev results must report track 12 both included and excluded / per-track."
            ),
        },
        {
            "severity": "within_split_same_artist_two_keys",
            "tracks": ["19 (train, artist_key=john)", "30 (train, artist_key=johnbartmann)"],
            "detail": (
                "Both tracks are by John Bartmann (A Kwela Fella; Iyanetha). Both are in train, "
                "so there is NO cross-split leakage, but effective unique train artist count is 15 (12 for >=60s)."
            ),
        },
        {
            "severity": "cross_split_similar_genre_different_ensemble_and_piece",
            "tracks": ["29 (train, US Marine Band - Auld Lang Syne)", "11 (test <60s, US Army Old Guard Fife & Drum Corps - ERAFNAF Fanfare)"],
            "detail": (
                "Different ensembles and different pieces (both military brass/fife-drum genre); "
                "track 11 is also <60s and in sealed test."
            ),
        },
    ]

    # Load DEMAND field sample if downloaded
    demand_block = {"status": "missing", "entries": []}
    if DEMAND_MANIFEST_PATH.is_file():
        dmeta = json.loads(DEMAND_MANIFEST_PATH.read_text(encoding="utf-8"))
        entries = dmeta.get("entries", [])
        # Verify 1 channel per scene & unique source_id
        sids = [e["source_id"] for e in entries]
        if len(sids) != len(set(sids)):
            raise AssertionError(f"Duplicate DEMAND source_id: {sids}")
        for e in entries:
            if e.get("channels") != 1 or e.get("sample_rate") != 16000:
                raise AssertionError(f"Unexpected DEMAND format: {e}")
        demand_block = {
            "status": "ready",
            "dataset": dmeta.get("dataset"),
            "zenodo_url": dmeta.get("zenodo_url"),
            "license": dmeta.get("license"),
            "policy": dmeta.get("policy"),
            "count": len(entries),
            "entries": entries,
        }

    manifest = {
        "audit_stage": "phase0_s57_world_and_wiring_audit",
        "tsl_read_only_root": str(TSL_ROOT),
        "w_real_cc0_music": {
            "total_tracks": len(cc0_rows),
            "ge_60s_counts": dict(split_ge60),
            "lt_60s_counts": dict(split_lt60),
            "cross_split_artist_key_leaks": cross_split_artists,
            "overlap_and_provenance_findings": overlap_findings,
            "tracks": cc0_rows,
        },
        "w_field_demand_sample": demand_block,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "source_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build_manifest()
    w = m["w_real_cc0_music"]
    print(f"W-Real total={w['total_tracks']}, >=60s={w['ge_60s_counts']}, <60s={w['lt_60s_counts']}")
    print(f"Overlap findings={len(w['overlap_and_provenance_findings'])}")
    f = m["w_field_demand_sample"]
    print(f"W-Field DEMAND status={f['status']}, count={f.get('count', 0)}")
