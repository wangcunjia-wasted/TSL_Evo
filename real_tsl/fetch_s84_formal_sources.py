"""Resumable downloader for 104 brand-new >=16kHz independent sources for Section 84/85 Formal 5/3/5 Split:
- 52 brand-new open-license music tracks (13 completely disjoint 4-tuples: 5 train / 3 val / 5 blind)
  ZERO overlap with ALL 30 cc0_music_16k + 12 retired §72 + 16 retired §76 + 20 retired §80 music tracks.
- 52 brand-new open-license continuous field/soundscape recordings (13 completely disjoint 4-tuples: 5 train / 3 val / 5 blind)
  ZERO overlap with ALL 18 DEMAND + 16 retired §76 + 20 retired §80 env recordings.

Deterministic pre-registered screening & replacement order (§84.3 #1):
- Open Creative Commons / Public Domain license
- Single audio file 0.55..4.8 MB (.mp3/.ogg/.wav/.flac)
- orig_sample_rate >= 16000 Hz, duration 65..480s
- Non-silent RMS across [5s..60s]: music (min>=0.005, med>=0.015), env (min>=0.002, med>=0.005)
- Strictly 1 recording per creator/artist_key; zero model scoring during acquisition.
- Saves progress incrementally after every batch into `s84_formal_manifest_progress.json` so re-runs resume cleanly!
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
from typing import Any
import urllib.parse

import soundfile as sf

from fetch_s75_blind_sources import (
    ENV_BAD_WORDS,
    MIN_ORIG_SR,
    MUSIC_BAD_WORDS,
    TARGET_SR,
    decode_check_resample,
    has_bad_words,
    http_get_bytes,
    http_get_json,
    norm_key,
    pick_audio_file_from_meta,
    query_ia_buckets,
    sha256_file,
    slugify,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MUSIC_OUT = DATA_DIR / "s84_formal_music_16k"
ENV_OUT = DATA_DIR / "s84_formal_env_16k"
PROGRESS_PATH = DATA_DIR / "s84_formal_manifest_progress.json"
MANIFEST_OUT = DATA_DIR / "s84_formal_source_manifest.json"

OLD_CC0_MANIFEST = ROOT / "runs" / "phase0_audit" / "source_manifest.json"
RETIRED_MANIFESTS = (
    DATA_DIR / "replication_source_manifest.json",
    DATA_DIR / "s75_blind_source_manifest.json",
    DATA_DIR / "s79_blind_source_manifest.json",
)

TARGET_PER_DOMAIN = 52  # 13 completely disjoint 4-tuples = 5 train (20) + 3 val (12) + 5 blind (20)


def load_all_exclusions() -> tuple[set[str], set[str], set[str], set[str], set[str]]:
    mus_artists, mus_titles, mus_ids = set(), set(), set()
    env_artists, env_ids = set(), set()

    m0 = json.loads(OLD_CC0_MANIFEST.read_text(encoding="utf-8"))
    for t in m0["w_real_cc0_music"]["tracks"]:
        if t.get("artist_key"):
            mus_artists.add(norm_key(t["artist_key"]))
        if t.get("orig_path"):
            mus_titles.add(norm_key(Path(t["orig_path"]).stem))

    for mp in RETIRED_MANIFESTS:
        if not mp.exists():
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))
        for klist in ("music_new_sources", "music_sources"):
            for e in m.get(klist, []):
                for k in ("artist_key", "creator"):
                    if e.get(k):
                        mus_artists.add(norm_key(e[k]))
                if e.get("orig_filename"):
                    mus_titles.add(norm_key(Path(e["orig_filename"]).stem))
                if e.get("archive_id"):
                    mus_ids.add(str(e["archive_id"]))
        for klist in ("env_sources",):
            for e in m.get(klist, []):
                for k in ("artist_key", "creator"):
                    if e.get(k):
                        env_artists.add(norm_key(e[k]))
                if e.get("archive_id"):
                    env_ids.add(str(e["archive_id"]))

    return mus_artists, mus_titles, mus_ids, env_artists, env_ids


def load_progress() -> dict[str, list[dict[str, Any]]]:
    if PROGRESS_PATH.exists():
        p = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
        # Keep only entries whose WAV still exists on disk
        for k in ("music", "env"):
            p[k] = [e for e in p.get(k, []) if Path(e["path"]).exists()]
        return p
    return {"music": [], "env": []}


def save_progress(prog: dict[str, list[dict[str, Any]]]) -> None:
    PROGRESS_PATH.write_text(json.dumps(prog, indent=2, ensure_ascii=False), encoding="utf-8")


def fetch_52_sources(
    *,
    domain: str,
    out_dir: Path,
    file_prefix: str,
    queries: list[tuple[str, str]],
    bad_words: tuple[str, ...],
    blocked_artists: set[str],
    blocked_titles: set[str],
    blocked_ids: set[str],
    min_rms_floor: float,
    med_rms_floor: float,
    prog: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = list(prog[domain])
    if len(entries) >= TARGET_PER_DOMAIN:
        print(f"[{domain.upper()}] Already have {len(entries)}/{TARGET_PER_DOMAIN} on disk, skipping fetch.", flush=True)
        return entries[:TARGET_PER_DOMAIN]

    used_artists = set(blocked_artists) | {e["artist_key"] for e in entries}
    used_titles = set(blocked_titles) | {norm_key(Path(e["orig_filename"]).stem) for e in entries}
    used_ids = set(blocked_ids) | {e["archive_id"] for e in entries}
    used_shas = {e["wav_sha256"] for e in entries}

    # Query broad pages (pages 1..8 across diverse genre/field buckets)
    interleaved = query_ia_buckets(queries, rows=80, pages=(1, 2, 3, 4, 5, 6, 7))
    filtered_pool = []
    pool_artists = set(used_artists)
    pool_ids = set(used_ids)

    for bucket, doc in interleaved:
        ident = doc["identifier"]
        if ident in pool_ids:
            continue
        creator = doc.get("creator", "")
        if isinstance(creator, list):
            creator = " / ".join(str(x) for x in creator if x)
        title = doc.get("title", "")
        if isinstance(title, list):
            title = " ".join(str(x) for x in title if x)
        subj = doc.get("subject", "")
        if isinstance(subj, list):
            subj = " ".join(str(x) for x in subj if x)
        lic = doc.get("licenseurl", "")
        if isinstance(lic, list):
            lic = lic[0] if lic else ""
        lic_low = (lic or "").lower()
        if not any(tok in lic_low for tok in ("creativecommons.org", "publicdomain", "zero", "cc0")):
            continue
        creator_str = creator.strip() if creator and len(norm_key(creator)) >= 3 else ""
        if domain == "music" and not creator_str:
            continue
        ak = norm_key(creator_str) if creator_str else norm_key(ident)
        if not ak or ak in pool_artists or any((len(u) >= 6 and (u in ak or ak in u)) for u in pool_artists):
            continue
        if has_bad_words(f"{title} {subj} {ident} {creator_str}", bad_words):
            continue
        pool_artists.add(ak)
        pool_ids.add(ident)
        filtered_pool.append((bucket, doc, creator_str or ident, ak, title, lic))

    print(f"[{domain.upper()}] Filtered candidate pool: {len(filtered_pool)} distinct creators (need {TARGET_PER_DOMAIN - len(entries)} more).", flush=True)

    def try_one(item_tuple):
        bucket, doc, creator_str, ak, title, lic = item_tuple
        ident = doc["identifier"]
        try:
            meta = http_get_json(f"https://archive.org/metadata/{urllib.parse.quote(ident)}", timeout=20)
            picked = pick_audio_file_from_meta(meta, bad_words)
            if picked is None:
                return None
            fname, sz = picked
            tk = norm_key(Path(fname).stem)
            if tk in used_titles or any((len(u) >= 8 and u in tk) for u in used_titles):
                return None
            dl_url = f"https://archive.org/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(fname)}"
            raw = http_get_bytes(dl_url, timeout=15, max_bytes=5_500_000, wall_sec=25.0)
            mono, orig_sr, orig_dur, q = decode_check_resample(
                raw, min_rms_floor=min_rms_floor, med_rms_floor=med_rms_floor
            )
            if mono is None:
                return None
            return (bucket, ident, creator_str, ak, title, lic, fname, dl_url, mono, orig_sr, orig_dur, q)
        except Exception:
            return None

    cursor = 0
    batch_sz = 8
    while len(entries) < TARGET_PER_DOMAIN and cursor < len(filtered_pool):
        batch = filtered_pool[cursor : cursor + batch_sz]
        cursor += batch_sz
        print(f"[{domain.upper()}] Batch {cursor-len(batch)}..{cursor} (have {len(entries)}/{TARGET_PER_DOMAIN})...", flush=True)
        # Preserve deterministic order within batch by collecting results in submission order!
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(try_one, it) for it in batch]
            results = [f.result() for f in futs]

        added_any = False
        for res in results:
            if len(entries) >= TARGET_PER_DOMAIN:
                break
            if res is None:
                continue
            bucket, ident, creator_str, ak, title, lic, fname, dl_url, mono, orig_sr, orig_dur, q = res
            tk = norm_key(Path(fname).stem)
            if tk in used_titles or ak in used_artists or ident in used_ids:
                continue
            idx = len(entries) + 1
            out_name = f"{file_prefix}_{idx:02d}_{slugify(creator_str, 16)}_{slugify(Path(fname).stem, 20)}.wav"
            out_wav = out_dir / out_name
            sf.write(str(out_wav), mono, TARGET_SR, subtype="PCM_16")
            w_sha = sha256_file(out_wav)
            if w_sha in used_shas:
                out_wav.unlink()
                continue
            used_titles.add(tk)
            used_artists.add(ak)
            used_ids.add(ident)
            used_shas.add(w_sha)
            entries.append({
                "source_id": f"{file_prefix}:{idx:02d}",
                "track_idx": idx,
                "bucket": bucket,
                "archive_id": ident,
                "creator": creator_str,
                "artist_key": ak,
                "item_title": title,
                "orig_filename": fname,
                "license_url": lic,
                "download_url": dl_url,
                "orig_sample_rate": int(orig_sr),
                "orig_duration_sec": round(float(orig_dur), 4),
                "sample_rate": TARGET_SR,
                "channels": 1,
                "duration_sec": round(len(mono) / float(TARGET_SR), 4),
                "quality_rms": q,
                "wav_sha256": w_sha,
                "path": str(out_wav),
            })
            added_any = True
            print(f"  [OK {idx:02d}/{TARGET_PER_DOMAIN}] {out_name} (orig_sr={orig_sr}, dur={entries[-1]['duration_sec']:.1f}s, med_rms={q['med_rms']})", flush=True)
        if added_any:
            prog[domain] = entries
            save_progress(prog)

    assert len(entries) == TARGET_PER_DOMAIN, f"Only acquired {len(entries)}/{TARGET_PER_DOMAIN} for {domain}!"
    return entries


def assign_splits(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic 5/3/5 split assignment (20 train, 12 val, 20 blind) strictly by acquisition order."""
    out = []
    for i, e in enumerate(entries):
        rec = dict(e)
        if i < 20:
            rec["split"] = "evo_train"
        elif i < 32:
            rec["split"] = "evo_val"
        else:
            rec["split"] = "evo_blind"
        out.append(rec)
    return out


def main() -> None:
    mus_artists, mus_titles, mus_ids, env_artists, env_ids = load_all_exclusions()
    print(f"Loaded exclusions: music({len(mus_artists)} artists, {len(mus_ids)} ids), env({len(env_artists)} artists, {len(env_ids)} ids).", flush=True)
    prog = load_progress()
    print(f"Resuming progress: music={len(prog['music'])}/52, env={len(prog['env'])}/52", flush=True)

    music_queries = [
        ("netlabels_elec_minimal", "collection:netlabels AND mediatype:audio AND (subject:electronic OR subject:minimal OR subject:techno OR subject:ambient OR subject:idm)"),
        ("netlabels_rock_indie_punk", "collection:netlabels AND mediatype:audio AND (subject:rock OR subject:indie OR subject:punk OR subject:alternative OR subject:pop)"),
        ("netlabels_acoustic_classical", "collection:netlabels AND mediatype:audio AND (subject:acoustic OR subject:folk OR subject:classical OR subject:piano OR subject:guitar OR subject:instrumental)"),
        ("netlabels_jazz_hiphop_dub", "collection:netlabels AND mediatype:audio AND (subject:jazz OR subject:hiphop OR subject:dub OR subject:funk OR subject:soul OR subject:blues)"),
        ("audio_music_cc", "collection:audio_music AND mediatype:audio AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*)"),
    ]
    env_queries = [
        ("field_urban_city", 'mediatype:audio AND (subject:"field recording" OR subject:fieldrecording OR subject:soundscape) AND (subject:city OR subject:street OR subject:traffic OR subject:urban OR subject:train OR subject:metro)'),
        ("field_nature_water", 'mediatype:audio AND (subject:"field recording" OR subject:fieldrecording OR subject:soundscape) AND (subject:nature OR subject:forest OR subject:birds OR subject:water OR subject:river OR subject:ocean OR subject:rain OR subject:wind)'),
        ("field_ambience_places", 'mediatype:audio AND (subject:ambience OR subject:atmosphere OR subject:environment) AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*)'),
        ("field_recording_open", 'mediatype:audio AND (subject:"field recording" OR subject:"field recordings" OR subject:fieldrecording) AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*)'),
        ("soundscape_open", 'mediatype:audio AND subject:soundscape AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*)'),
    ]

    music_entries = fetch_52_sources(
        domain="music",
        out_dir=MUSIC_OUT,
        file_prefix="s84_music",
        queries=music_queries,
        bad_words=MUSIC_BAD_WORDS,
        blocked_artists=mus_artists,
        blocked_titles=mus_titles,
        blocked_ids=mus_ids | env_ids,
        min_rms_floor=0.005,
        med_rms_floor=0.015,
        prog=prog,
    )
    env_entries = fetch_52_sources(
        domain="env",
        out_dir=ENV_OUT,
        file_prefix="s84_env",
        queries=env_queries,
        bad_words=ENV_BAD_WORDS,
        blocked_artists=env_artists | {e["artist_key"] for e in music_entries},
        blocked_titles=set(),
        blocked_ids=env_ids | mus_ids | {e["archive_id"] for e in music_entries},
        min_rms_floor=0.002,
        med_rms_floor=0.005,
        prog=prog,
    )

    music_entries = assign_splits(music_entries)
    env_entries = assign_splits(env_entries)

    # Strict final integrity checks across all 104 sources!
    all_104 = music_entries + env_entries
    assert len(music_entries) == 52 and len(env_entries) == 52
    for e in all_104:
        assert int(e["orig_sample_rate"]) >= MIN_ORIG_SR
    assert len({e["archive_id"] for e in all_104}) == 104
    assert len({e["wav_sha256"] for e in all_104}) == 104
    assert len({e["artist_key"] for e in music_entries}) == 52
    assert len({e["artist_key"] for e in env_entries}) == 52
    assert {e["artist_key"] for e in music_entries}.isdisjoint(mus_artists)
    assert {e["artist_key"] for e in env_entries}.isdisjoint(env_artists)

    manifest = {
        "manifest_version": "s84_formal_5_3_5_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "screening_rules": {
            "min_orig_sr": MIN_ORIG_SR,
            "duration_sec": [65.0, 480.0],
            "file_size_mb": [0.55, 4.8],
            "rms_floors": {"music": [0.005, 0.015], "env": [0.002, 0.005]},
            "deterministic_replacement_order": "interleaved_bucket_order_with_in_batch_submission_order",
            "split_assignment": "indices 0..19 -> evo_train (5 disjoint 4-tuples); 20..31 -> evo_val (3); 32..51 -> evo_blind (5)",
            "model_scoring_used_in_screening": False,
        },
        "counts": {
            "music": {"evo_train": 20, "evo_val": 12, "evo_blind": 20, "total": 52},
            "env": {"evo_train": 20, "evo_val": 12, "evo_blind": 20, "total": 52},
        },
        "music_sources": music_entries,
        "env_sources": env_entries,
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE! Saved {MANIFEST_OUT} (52 music + 52 env = 104 sources, all orig_sr >= {MIN_ORIG_SR} Hz)", flush=True)


if __name__ == "__main__":
    main()
