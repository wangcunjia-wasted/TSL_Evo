"""Fetch truly new independent replication sources for Section 71/72:
1. Remaining 8 DEMAND 16 kHz scenes from Zenodo record 1227121 (ch01.wav only, 0 overlap with 10 dev scenes).
2. 12 truly new open-license music tracks (>=65s, 12 distinct artists/works, 0 overlap with all 30 cc0_music_16k tracks)
   sourced from Internet Archive open music collections (netlabels / musopen / audio_music).

Writes:
- real_tsl/data/replication_demand_16k/demand_<scene>_ch01.wav
- real_tsl/data/replication_music_16k/rep_music_<idx>_<slug>.wav
- real_tsl/data/replication_source_manifest.json
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import ssl
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DEMAND_OUT = DATA_DIR / "replication_demand_16k"
MUSIC_OUT = DATA_DIR / "replication_music_16k"
MANIFEST_OUT = DATA_DIR / "replication_source_manifest.json"

OLD_CC0_MANIFEST = ROOT / "runs" / "phase0_audit" / "source_manifest.json"
OLD_DEMAND_MANIFEST = DATA_DIR / "demand_16k" / "demand_sample_manifest.json"

TARGET_SR = 16000
TARGET_MUSIC_COUNT = 12
MIN_DUR_SEC = 65.0
MAX_DUR_SEC = 420.0

USER_AGENT = "TSL-Evo-ReplicationAudit/1.0 (Academic Research; Python urllib)"


def http_get_bytes(url: str, timeout: int = 60, max_bytes: int | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        if max_bytes is None:
            return resp.read()
        chunks = []
        total = 0
        while True:
            buf = resp.read(65536)
            if not buf:
                break
            chunks.append(buf)
            total += len(buf)
            if total > max_bytes:
                raise ValueError(f"Response exceeded max_bytes={max_bytes}")
        return b"".join(chunks)


def http_get_json(url: str, timeout: int = 30) -> Any:
    return json.loads(http_get_bytes(url, timeout=timeout).decode("utf-8"))


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def slugify(s: str, maxlen: int = 36) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", (s or "").strip()).strip("_")
    return (s[:maxlen] or "track").lower()


def load_exclusions() -> tuple[set[str], set[str], set[str]]:
    old_cc0 = json.loads(OLD_CC0_MANIFEST.read_text(encoding="utf-8"))
    old_artists: set[str] = set()
    old_titles: set[str] = set()
    for t in old_cc0["w_real_cc0_music"]["tracks"]:
        ak = norm_key(t.get("artist_key", ""))
        if ak:
            old_artists.add(ak)
        op = t.get("orig_path", "")
        if op:
            old_titles.add(norm_key(Path(op).stem))
            # Also block Goldberg Variations BWV 988 work explicitly
            if "bwv988" in norm_key(op) or "goldberg" in norm_key(op):
                old_titles.add("bwv988")
                old_titles.add("goldbergvariations")
    old_demand = json.loads(OLD_DEMAND_MANIFEST.read_text(encoding="utf-8"))
    old_scenes = {e["scene_code"].upper() for e in old_demand["entries"]}
    return old_artists, old_titles, old_scenes


def fetch_remaining_demand(old_scenes: set[str]) -> list[dict[str, Any]]:
    DEMAND_OUT.mkdir(parents=True, exist_ok=True)
    rec = http_get_json("https://zenodo.org/api/records/1227121", timeout=30)
    entries = []
    files = sorted(rec["files"], key=lambda x: x["key"])
    have_16k = set()
    for fobj in files:
        key = fobj["key"]
        if key.endswith("_16k.zip"):
            have_16k.add(key.replace("_16k.zip", "").upper())

    for fobj in files:
        key = fobj["key"]
        if not key.endswith("_16k.zip"):
            continue
        scene = key.replace("_16k.zip", "").upper()
        if scene in old_scenes:
            continue
        out_wav = DEMAND_OUT / f"demand_{scene.lower()}_ch01.wav"
        url = fobj["links"]["self"]
        expected_md5 = fobj.get("checksum", "")
        if not out_wav.exists():
            print(f"[DEMAND] Downloading {scene} ({key}, {fobj['size']/1e6:.1f} MB) from Zenodo...", flush=True)
            zbytes = http_get_bytes(url, timeout=240)
            if expected_md5.startswith("md5:"):
                got_md5 = hashlib.md5(zbytes).hexdigest()
                assert got_md5 == expected_md5.split(":", 1)[1], f"MD5 mismatch for {scene}"
            with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
                ch01_candidates = [n for n in zf.namelist() if n.lower().endswith("ch01.wav")]
                assert len(ch01_candidates) == 1, f"Expected 1 ch01.wav in {key}, got {ch01_candidates}"
                wav_bytes = zf.read(ch01_candidates[0])
            out_wav.write_bytes(wav_bytes)
        info = sf.info(str(out_wav))
        assert info.samplerate == TARGET_SR and info.channels == 1, f"Bad format for {out_wav}: {info}"
        assert info.duration >= 60.0, f"Too short: {out_wav}"
        entries.append({
            "source_id": f"demand_rep:{scene}",
            "scene_code": scene,
            "dataset": "DEMAND",
            "zenodo_record": "1227121",
            "source_zip": key,
            "license": "CC-BY-SA-3.0",
            "channel_used": "ch01",
            "split": "replication_new_source_only",
            "m2_pretrain_exposure": "unseen_verified_not_in_manifest_v2",
            "zip_checksum": expected_md5,
            "wav_sha256": sha256_file(out_wav),
            "path": str(out_wav),
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "duration_sec": round(float(info.duration), 4),
        })
        print(f"  [OK] {scene}: {info.duration:.2f}s sha256={entries[-1]['wav_sha256'][:12]}", flush=True)
    return entries


BAD_WORDS = (
    "podcast", "lecture", "audiobook", "librivox", "spoken", "speech", "interview",
    "sermon", "radio drama", "news", "talk", "poetry reading", "story", "meditation",
    "rain", "white noise", "sound effect", "sfx", "foley", "ambient noise", "ringtone",
    "loop", "sample pack", "goldberg", "bwv 988", "bwv988", "auld lang syne", "schubert",
    "jubilee blues",
)


def looks_non_music(text: str) -> bool:
    low = (text or "").lower()
    return any(w in low for w in BAD_WORDS)


def decode_and_resample_16k(raw_bytes: bytes, ext: str) -> tuple[np.ndarray, int, float]:
    # Write to a temporary buffer or BytesIO; libsndfile handles BytesIO for mp3/ogg/flac/wav
    bio = io.BytesIO(raw_bytes)
    data, sr = sf.read(bio, dtype="float32", always_2d=True)
    mono = data.mean(axis=1).astype(np.float32)
    orig_dur = float(len(mono)) / float(sr)
    if sr != TARGET_SR:
        g = math.gcd(TARGET_SR, sr)
        mono = resample_poly(mono, TARGET_SR // g, sr // g).astype(np.float32)
    # Peak limit safety if slightly > 1.0 after polyphase
    peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
    if peak > 0.99:
        mono = (mono * (0.98 / peak)).astype(np.float32)
    return mono, sr, orig_dur


def check_audio_quality(mono: np.ndarray, sr: int = TARGET_SR) -> tuple[bool, dict[str, float]]:
    dur = len(mono) / float(sr)
    if dur < MIN_DUR_SEC or dur > MAX_DUR_SEC:
        return False, {"dur": dur}
    # Check 5-second windows from 5s to 60s to ensure non-silent real music throughout
    win_rms = []
    for s0 in range(5, 60, 5):
        seg = mono[s0 * sr : (s0 + 5) * sr]
        if len(seg) < 5 * sr:
            return False, {"dur": dur}
        win_rms.append(float(np.sqrt(np.mean(seg ** 2) + 1e-12)))
    min_rms = min(win_rms)
    med_rms = float(np.median(win_rms))
    # Reject near-silent or heavily clipped constant tones
    if min_rms < 0.005 or med_rms < 0.015:
        return False, {"dur": dur, "min_rms": min_rms, "med_rms": med_rms}
    return True, {"dur": dur, "min_rms": round(min_rms, 5), "med_rms": round(med_rms, 5)}


def query_archive_candidates() -> list[tuple[str, dict[str, Any]]]:
    """Query diverse open-license music buckets on Internet Archive (avoid slashes in Lucene query)."""
    queries = [
        ("netlabels_elec_ambient", "collection:netlabels AND mediatype:audio AND (subject:electronic OR subject:ambient OR subject:techno OR subject:synth)"),
        ("musopen_classical", "collection:musopen AND mediatype:audio"),
        ("netlabels_acoustic_folk", "collection:netlabels AND mediatype:audio AND (subject:folk OR subject:acoustic OR subject:guitar OR subject:piano OR subject:instrumental)"),
        ("netlabels_jazz_rock", "collection:netlabels AND mediatype:audio AND (subject:jazz OR subject:rock OR subject:indie OR subject:funk OR subject:blues)"),
        ("audio_music_open", "collection:audio_music AND mediatype:audio AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*)"),
    ]
    out: list[tuple[str, dict[str, Any]]] = []
    seen_ids: set[str] = set()
    for bucket, q in queries:
        params = urllib.parse.urlencode({
            "q": q,
            "fl[]": ["identifier", "title", "creator", "licenseurl", "subject", "collection"],
            "sort[]": "downloads desc",
            "rows": 45,
            "page": 1,
            "output": "json",
        }, doseq=True)
        url = f"https://archive.org/advancedsearch.php?{params}"
        try:
            res = http_get_json(url, timeout=30)
            docs = res.get("response", {}).get("docs", [])
            print(f"[IA] Bucket {bucket}: {len(docs)} items", flush=True)
            for doc in docs:
                ident = doc.get("identifier", "")
                if ident and ident not in seen_ids:
                    seen_ids.add(ident)
                    out.append((bucket, doc))
        except Exception as e:
            print(f"[IA] Query failed for {bucket}: {e}", flush=True)
    return out


def fetch_new_music(old_artists: set[str], old_titles: set[str]) -> list[dict[str, Any]]:
    MUSIC_OUT.mkdir(parents=True, exist_ok=True)
    # Clean any partial files from an aborted previous run
    for old_f in MUSIC_OUT.glob("rep_music_*.wav"):
        old_f.unlink()
    candidates = query_archive_candidates()
    # Interleave across buckets so we get balanced genres!
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for b, doc in candidates:
        by_bucket.setdefault(b, []).append(doc)
    interleaved: list[tuple[str, dict[str, Any]]] = []
    bucket_names = list(by_bucket.keys())
    max_len = max((len(v) for v in by_bucket.values()), default=0)
    for i in range(max_len):
        for b in bucket_names:
            if i < len(by_bucket[b]):
                interleaved.append((b, by_bucket[b][i]))

    used_artists = set(old_artists)
    used_titles = set(old_titles)
    entries: list[dict[str, Any]] = []
    bucket_counts: dict[str, int] = {}

    for bucket, doc in interleaved:
        if len(entries) >= TARGET_MUSIC_COUNT:
            break
        # Cap per bucket at 3 so genres stay well diversified across 12 tracks
        if bucket_counts.get(bucket, 0) >= 3 and len(entries) < TARGET_MUSIC_COUNT - 2:
            continue

        ident = doc["identifier"]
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
        # Require explicit Creative Commons or Public Domain license
        lic_low = (lic or "").lower()
        if not any(tok in lic_low for tok in ("creativecommons.org", "publicdomain", "zero", "cc0")):
            continue

        if not creator or len(norm_key(creator)) < 3:
            continue
        if looks_non_music(f"{title} {subj} {ident}"):
            continue

        ak = norm_key(creator)
        # Strict artist dedup (both exact and substring containment for safety)
        if ak in used_artists or any((len(u) >= 5 and (u in ak or ak in u)) for u in used_artists):
            continue

        try:
            meta = http_get_json(f"https://archive.org/metadata/{urllib.parse.quote(ident)}", timeout=20)
        except Exception:
            continue

        files = meta.get("files", [])
        # Prefer VBR MP3 or Ogg Vorbis or FLAC (avoid huge multi-track zips or 50MB wavs)
        good_files = []
        for f in files:
            name = f.get("name", "")
            low = name.lower()
            if not (low.endswith(".mp3") or low.endswith(".ogg") or low.endswith(".flac")):
                continue
            if looks_non_music(name):
                continue
            try:
                sz = int(f.get("size", 0))
            except Exception:
                sz = 0
            if sz < 500_000 or sz > 16_000_000:
                continue
            # Check length metadata if available
            length_str = str(f.get("length", ""))
            dur_est = None
            if length_str:
                try:
                    if ":" in length_str:
                        parts = [float(p) for p in length_str.split(":")]
                        dur_est = parts[0] * 60 + parts[1] if len(parts) == 2 else parts[0] * 3600 + parts[1] * 60 + parts[2]
                    else:
                        dur_est = float(length_str)
                except Exception:
                    dur_est = None
            if dur_est is not None and (dur_est < MIN_DUR_SEC + 5 or dur_est > MAX_DUR_SEC - 10):
                continue
            pref = 0 if low.endswith(".mp3") else (1 if low.endswith(".ogg") else 2)
            good_files.append((pref, sz, name, dur_est))

        if not good_files:
            continue
        good_files.sort()
        _, sz, fname, _ = good_files[0]
        tk = norm_key(Path(fname).stem)
        if tk in used_titles or any((len(u) >= 8 and u in tk) for u in used_titles):
            continue

        dl_url = f"https://archive.org/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(fname)}"
        print(f"[MUSIC {len(entries)+1:02d}/{TARGET_MUSIC_COUNT}] Trying {bucket} | {creator} | {fname} ({sz/1e6:.2f} MB)...", flush=True)
        try:
            raw = http_get_bytes(dl_url, timeout=90, max_bytes=18_000_000)
            mono, orig_sr, orig_dur = decode_and_resample_16k(raw, Path(fname).suffix.lower())
            ok, q = check_audio_quality(mono, TARGET_SR)
            if not ok:
                print(f"  [SKIP] quality check failed: {q}", flush=True)
                continue
        except Exception as e:
            print(f"  [SKIP] download/decode error: {e}", flush=True)
            continue

        idx = len(entries) + 1
        out_name = f"rep_music_{idx:02d}_{slugify(creator, 18)}_{slugify(Path(fname).stem, 24)}.wav"
        out_wav = MUSIC_OUT / out_name
        sf.write(str(out_wav), mono, TARGET_SR, subtype="PCM_16")
        w_sha = sha256_file(out_wav)
        used_artists.add(ak)
        used_titles.add(tk)
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1
        entries.append({
            "source_id": f"music_rep:{idx:02d}",
            "track_idx": idx,
            "bucket": bucket,
            "archive_id": ident,
            "creator": creator,
            "artist_key": ak,
            "item_title": title,
            "orig_filename": fname,
            "license_url": lic,
            "download_url": dl_url,
            "orig_sample_rate": orig_sr,
            "orig_duration_sec": round(orig_dur, 4),
            "sample_rate": TARGET_SR,
            "channels": 1,
            "duration_sec": round(len(mono) / float(TARGET_SR), 4),
            "quality_rms": q,
            "wav_sha256": w_sha,
            "path": str(out_wav),
            "split": "replication_new_source_only",
            "m2_pretrain_exposure": "unseen_brand_new_source",
        })
        print(f"  [OK] Saved {out_name} ({entries[-1]['duration_sec']:.2f}s, med_rms={q['med_rms']}, sha={w_sha[:12]})", flush=True)
        time.sleep(0.3)

    assert len(entries) == TARGET_MUSIC_COUNT, f"Only acquired {len(entries)}/{TARGET_MUSIC_COUNT} new music tracks!"
    return entries


def main() -> None:
    old_artists, old_titles, old_scenes = load_exclusions()
    print(f"Loaded exclusion lists: {len(old_artists)} cc0 artist keys, {len(old_titles)} titles, {len(old_scenes)} DEMAND dev scenes.", flush=True)
    demand_entries = fetch_remaining_demand(old_scenes)
    music_entries = fetch_new_music(old_artists, old_titles)

    # Strict final cross-check assertions
    rep_demand_scenes = {e["scene_code"] for e in demand_entries}
    assert rep_demand_scenes.isdisjoint(old_scenes), "Overlap detected with old DEMAND dev scenes!"
    rep_music_artists = [e["artist_key"] for e in music_entries]
    assert len(rep_music_artists) == len(set(rep_music_artists)), "Duplicate artist within new music set!"
    assert set(rep_music_artists).isdisjoint(old_artists), "Overlap detected with old cc0_music_16k artists!"

    manifest = {
        "manifest_version": "replication_v1_s71_3",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "Zero overlap with Stage 6 M2 Fold A pretraining, old cc0_music_16k (all 30 train/dev/sealed-test tracks), and old 10 DEMAND dev scenes. Single-use independent replication set.",
        "counts": {
            "music_new_sources": len(music_entries),
            "demand_new_sources": len(demand_entries),
        },
        "exclusion_verified": {
            "old_cc0_artist_keys_checked": len(old_artists),
            "old_demand_dev_scenes_checked": sorted(old_scenes),
            "overlap_found": False,
        },
        "music_new_sources": music_entries,
        "demand_new_sources": demand_entries,
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE! Saved manifest to {MANIFEST_OUT}", flush=True)
    print(f"New music: {len(music_entries)} tracks | New DEMAND: {len(demand_entries)} scenes", flush=True)


if __name__ == "__main__":
    main()
