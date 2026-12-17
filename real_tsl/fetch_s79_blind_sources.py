"""Fetch 40 brand-new >=16kHz single-blind sources for Section 79/80 (5 completely disjoint 4-tuples per domain):
- 20 brand-new open-license music tracks (orig_sr >= 16000, 65s..480s, 20 distinct artists,
  ZERO overlap with ALL 30 cc0_music_16k + 12 retired §72 + 16 retired §76 music tracks).
- 20 brand-new open-license continuous field/soundscape recordings (orig_sr >= 16000, 65s..480s,
  20 distinct creators, ZERO overlap with ALL 18 DEMAND + 16 retired §76 env recordings).

Pre-registered deterministic quality screening rules (§79.3 #1):
- Open Creative Commons / Public Domain license
- Single audio file 0.55 MB .. 4.8 MB (.mp3/.ogg/.wav/.flac)
- orig_sample_rate >= 16000 Hz, duration 65s .. 480s
- Non-silent RMS across every 5s window in [5s, 60s]: music (min>=0.005, med>=0.015), env (min>=0.002, med>=0.005)
- Zero model scoring during material acquisition; protocol lock written prior to any TSL/RLS inference.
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
MUSIC_OUT = DATA_DIR / "s79_blind_music_16k"
ENV_OUT = DATA_DIR / "s79_blind_env_16k"
MANIFEST_OUT = DATA_DIR / "s79_blind_source_manifest.json"

OLD_CC0_MANIFEST = ROOT / "runs" / "phase0_audit" / "source_manifest.json"
RETIRED_S72_MANIFEST = DATA_DIR / "replication_source_manifest.json"
RETIRED_S75_MANIFEST = DATA_DIR / "s75_blind_source_manifest.json"

TARGET_PER_DOMAIN = 20  # 5 completely disjoint 4-tuples (P, A, C, B) per domain!


def load_all_exclusions() -> tuple[set[str], set[str], set[str], set[str], set[str]]:
    mus_artists, mus_titles, mus_ids = set(), set(), set()
    env_artists, env_ids = set(), set()

    m0 = json.loads(OLD_CC0_MANIFEST.read_text(encoding="utf-8"))
    for t in m0["w_real_cc0_music"]["tracks"]:
        if t.get("artist_key"):
            mus_artists.add(norm_key(t["artist_key"]))
        if t.get("orig_path"):
            mus_titles.add(norm_key(Path(t["orig_path"]).stem))

    if RETIRED_S72_MANIFEST.exists():
        m72 = json.loads(RETIRED_S72_MANIFEST.read_text(encoding="utf-8"))
        for e in m72.get("music_new_sources", []):
            for k in ("artist_key", "creator"):
                if e.get(k):
                    mus_artists.add(norm_key(e[k]))
            if e.get("orig_filename"):
                mus_titles.add(norm_key(Path(e["orig_filename"]).stem))
            if e.get("archive_id"):
                mus_ids.add(str(e["archive_id"]))

    if RETIRED_S75_MANIFEST.exists():
        m75 = json.loads(RETIRED_S75_MANIFEST.read_text(encoding="utf-8"))
        for e in m75.get("music_sources", []):
            for k in ("artist_key", "creator"):
                if e.get(k):
                    mus_artists.add(norm_key(e[k]))
            if e.get("orig_filename"):
                mus_titles.add(norm_key(Path(e["orig_filename"]).stem))
            if e.get("archive_id"):
                mus_ids.add(str(e["archive_id"]))
        for e in m75.get("env_sources", []):
            for k in ("artist_key", "creator"):
                if e.get(k):
                    env_artists.add(norm_key(e[k]))
            if e.get("archive_id"):
                env_ids.add(str(e["archive_id"]))

    return mus_artists, mus_titles, mus_ids, env_artists, env_ids


def fetch_20_sources(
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
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_f in out_dir.glob(f"{file_prefix}_*.wav"):
        old_f.unlink()

    # Query pages 2, 3, 4 (offset from §75's pages 1-2!) so we immediately hit fresh untouched items!
    interleaved = query_ia_buckets(queries, rows=60, pages=(2, 3, 4))
    used_artists = set(blocked_artists)
    used_ids = set(blocked_ids)
    filtered_pool = []

    for bucket, doc in interleaved:
        ident = doc["identifier"]
        if ident in used_ids:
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
        if not ak or ak in used_artists or any((len(u) >= 6 and (u in ak or ak in u)) for u in used_artists):
            continue
        if has_bad_words(f"{title} {subj} {ident} {creator_str}", bad_words):
            continue
        used_artists.add(ak)
        used_ids.add(ident)
        filtered_pool.append((bucket, doc, creator_str or ident, ak, title, lic))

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
            if tk in blocked_titles or any((len(u) >= 8 and u in tk) for u in blocked_titles):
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

    entries: list[dict[str, Any]] = []
    used_titles = set(blocked_titles)
    cursor = 0
    batch_sz = 6
    while len(entries) < TARGET_PER_DOMAIN and cursor < len(filtered_pool):
        batch = filtered_pool[cursor : cursor + batch_sz]
        cursor += batch_sz
        print(f"[{domain.upper()}] Batch {cursor-len(batch)}..{cursor} (have {len(entries)}/{TARGET_PER_DOMAIN})...", flush=True)
        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(try_one, it) for it in batch]
            for fut in as_completed(futs):
                if len(entries) >= TARGET_PER_DOMAIN:
                    continue
                res = fut.result()
                if res is None:
                    continue
                bucket, ident, creator_str, ak, title, lic, fname, dl_url, mono, orig_sr, orig_dur, q = res
                tk = norm_key(Path(fname).stem)
                if tk in used_titles:
                    continue
                used_titles.add(tk)
                idx = len(entries) + 1
                out_name = f"{file_prefix}_{idx:02d}_{slugify(creator_str, 16)}_{slugify(Path(fname).stem, 20)}.wav"
                out_wav = out_dir / out_name
                sf.write(str(out_wav), mono, TARGET_SR, subtype="PCM_16")
                w_sha = sha256_file(out_wav)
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
                    "split": "s79_single_blind_online_rls_only",
                })
                print(f"  [OK {idx:02d}/{TARGET_PER_DOMAIN}] {out_name} (orig_sr={orig_sr}, dur={entries[-1]['duration_sec']:.1f}s, med_rms={q['med_rms']})", flush=True)

    assert len(entries) == TARGET_PER_DOMAIN, f"Only acquired {len(entries)}/{TARGET_PER_DOMAIN} for {domain}!"
    return entries


def main() -> None:
    mus_artists, mus_titles, mus_ids, env_artists, env_ids = load_all_exclusions()
    print(f"Loaded exclusions: music({len(mus_artists)} artists, {len(mus_ids)} ids), env({len(env_artists)} artists, {len(env_ids)} ids).", flush=True)

    music_queries = [
        ("netlabels_elec_breakbeat", "collection:netlabels AND mediatype:audio AND (subject:electronic OR subject:breakbeat OR subject:trip-hop OR subject:electro)"),
        ("netlabels_classical_strings", "collection:netlabels AND mediatype:audio AND (subject:classical OR subject:piano OR subject:strings OR subject:acoustic)"),
        ("netlabels_rock_pop_indie", "collection:netlabels AND mediatype:audio AND (subject:rock OR subject:indie OR subject:pop OR subject:folk)"),
        ("netlabels_jazz_dub_soul", "collection:netlabels AND mediatype:audio AND (subject:jazz OR subject:dub OR subject:soul OR subject:reggae)"),
    ]
    env_queries = [
        ("field_urban_transport", 'mediatype:audio AND (subject:"field recording" OR subject:fieldrecording OR subject:soundscape) AND (subject:city OR subject:street OR subject:traffic OR subject:train OR subject:metro)'),
        ("field_nature_weather", 'mediatype:audio AND (subject:"field recording" OR subject:fieldrecording OR subject:soundscape) AND (subject:nature OR subject:forest OR subject:birds OR subject:water OR subject:wind OR subject:rain)'),
        ("field_public_indoor", 'mediatype:audio AND (subject:"field recording" OR subject:fieldrecording OR subject:ambience) AND (subject:crowd OR subject:cafe OR subject:market OR subject:harbor OR subject:room OR subject:park)'),
        ("field_cc_open", 'mediatype:audio AND (subject:"field recording" OR subject:"field recordings" OR subject:soundscape) AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*)'),
    ]

    music_entries = fetch_20_sources(
        domain="music",
        out_dir=MUSIC_OUT,
        file_prefix="s79_music",
        queries=music_queries,
        bad_words=MUSIC_BAD_WORDS,
        blocked_artists=mus_artists,
        blocked_titles=mus_titles,
        blocked_ids=mus_ids | env_ids,
        min_rms_floor=0.005,
        med_rms_floor=0.015,
    )
    env_entries = fetch_20_sources(
        domain="env",
        out_dir=ENV_OUT,
        file_prefix="s79_env",
        queries=env_queries,
        bad_words=ENV_BAD_WORDS,
        blocked_artists=env_artists | set(e["artist_key"] for e in music_entries),
        blocked_titles=set(),
        blocked_ids=env_ids | mus_ids | set(e["archive_id"] for e in music_entries),
        min_rms_floor=0.002,
        med_rms_floor=0.005,
    )

    for e in music_entries + env_entries:
        assert e["orig_sample_rate"] >= MIN_ORIG_SR
    assert set(e["artist_key"] for e in music_entries).isdisjoint(mus_artists)
    assert set(e["artist_key"] for e in env_entries).isdisjoint(env_artists)
    assert len(set(e["archive_id"] for e in music_entries + env_entries)) == 2 * TARGET_PER_DOMAIN
    assert len(set(e["wav_sha256"] for e in music_entries + env_entries)) == 2 * TARGET_PER_DOMAIN

    manifest = {
        "manifest_version": "s79_single_blind_online_rls_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "screening_rules": {
            "min_orig_sr": MIN_ORIG_SR,
            "duration_sec": [65.0, 480.0],
            "file_size_mb": [0.55, 4.8],
            "rms_floors": {"music": [0.005, 0.015], "env": [0.002, 0.005]},
            "model_scoring_used_in_screening": False,
        },
        "counts": {"music": len(music_entries), "env": len(env_entries)},
        "music_sources": music_entries,
        "env_sources": env_entries,
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE! Saved {MANIFEST_OUT} (20 music + 20 env, all orig_sr >= {MIN_ORIG_SR} Hz)", flush=True)


if __name__ == "__main__":
    main()
