"""Fetch truly new, >=16kHz, zero-overlap single-blind replication sources for Section 75/76:
1. 16 brand-new open-license music tracks (orig_sr >= 16000, >=65s, 16 distinct artists,
   ZERO overlap with ALL 30 cc0_music_16k tracks AND ALL 12 retired §72 replication_music_16k tracks)
   -> forms 4 completely disjoint 4-tuples (P, A, C, B) with ZERO role reuse across combos!
2. 16 brand-new real-world continuous environmental/field recordings (orig_sr >= 16000, >=65s,
   16 distinct creators/locations, ZERO overlap with ALL 18 DEMAND scenes)
   -> forms 4 completely disjoint 4-tuples (P, A, C, B) with ZERO role reuse across combos!

Writes:
- real_tsl/data/s75_blind_music_16k/s75_music_<idx>_<slug>.wav
- real_tsl/data/s75_blind_env_16k/s75_env_<idx>_<slug>.wav
- real_tsl/data/s75_blind_source_manifest.json
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MUSIC_OUT = DATA_DIR / "s75_blind_music_16k"
ENV_OUT = DATA_DIR / "s75_blind_env_16k"
MANIFEST_OUT = DATA_DIR / "s75_blind_source_manifest.json"

OLD_CC0_MANIFEST = ROOT / "runs" / "phase0_audit" / "source_manifest.json"
RETIRED_S72_MANIFEST = DATA_DIR / "replication_source_manifest.json"

TARGET_SR = 16000
MIN_ORIG_SR = 16000  # Strict §75.3 #2 requirement!
TARGET_COUNT_PER_DOMAIN = 16  # 4 completely disjoint 4-tuples (P, A, C, B) per domain!
MIN_DUR_SEC = 65.0
MAX_DUR_SEC = 480.0
USER_AGENT = "TSL-Evo-S75-BlindAudit/1.0 (Academic Research; Python urllib)"


def http_get_bytes(url: str, timeout: int = 25, max_bytes: int | None = None, wall_sec: float = 30.0) -> bytes:
    t0 = time.monotonic()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        chunks = []
        total = 0
        while True:
            if time.monotonic() - t0 > wall_sec:
                raise TimeoutError(f"Wall-clock deadline {wall_sec}s exceeded at {total/1e6:.2f} MB")
            buf = resp.read(65536)
            if not buf:
                break
            chunks.append(buf)
            total += len(buf)
            if max_bytes is not None and total > max_bytes:
                raise ValueError(f"Exceeded max_bytes={max_bytes}")
        return b"".join(chunks)


def http_get_json(url: str, timeout: int = 30) -> Any:
    return json.loads(http_get_bytes(url, timeout=timeout).decode("utf-8"))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def slugify(s: str, maxlen: int = 28) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", (s or "").strip()).strip("_")
    return (s[:maxlen] or "item").lower()


def load_music_exclusions() -> tuple[set[str], set[str], set[str]]:
    old_artists: set[str] = set()
    old_titles: set[str] = set()
    old_ids: set[str] = set()

    m0 = json.loads(OLD_CC0_MANIFEST.read_text(encoding="utf-8"))
    for t in m0["w_real_cc0_music"]["tracks"]:
        ak = norm_key(t.get("artist_key", ""))
        if ak:
            old_artists.add(ak)
        op = t.get("orig_path", "")
        if op:
            old_titles.add(norm_key(Path(op).stem))
            if "bwv988" in norm_key(op) or "goldberg" in norm_key(op):
                old_titles.update({"bwv988", "goldbergvariations"})

    if RETIRED_S72_MANIFEST.exists():
        m72 = json.loads(RETIRED_S72_MANIFEST.read_text(encoding="utf-8"))
        for e in m72.get("music_new_sources", []):
            if e.get("artist_key"):
                old_artists.add(norm_key(e["artist_key"]))
            if e.get("creator"):
                old_artists.add(norm_key(e["creator"]))
            if e.get("orig_filename"):
                old_titles.add(norm_key(Path(e["orig_filename"]).stem))
            if e.get("archive_id"):
                old_ids.add(str(e["archive_id"]))

    return old_artists, old_titles, old_ids


MUSIC_BAD_WORDS = (
    "podcast", "lecture", "audiobook", "librivox", "spoken", "speech", "interview",
    "sermon", "radio drama", "news", "talk", "poetry", "story", "meditation",
    "rain", "white noise", "sound effect", "sfx", "foley", "ambient noise", "ringtone",
    "loop", "sample pack", "goldberg", "bwv 988", "bwv988", "8khz", "8_khz",
    "various artists", "compilation",
)

ENV_BAD_WORDS = (
    "music", "song", "album", "band", "synth", "guitar", "piano", "violin", "orchestra",
    "remix", "beat", "hiphop", "hip-hop", "techno", "house", "jazz", "rock", "folk",
    "podcast", "lecture", "audiobook", "librivox", "interview", "speech", "spoken",
    "sermon", "radio", "news", "talk", "story", "poetry", "binaural", "432hz", "528hz",
    "isochronic", "meditation", "hypnosis", "affirmation", "asmr", "whisper",
    "white noise", "pink noise", "brown noise", "generator", "synthesized", "8khz",
    "demand", "dkitchen", "dliving", "dwashing", "nfield", "npark", "nriver",
)


def has_bad_words(text: str, bad_words: tuple[str, ...]) -> bool:
    low = (text or "").lower()
    return any(w in low for w in bad_words)


def decode_check_resample(
    raw_bytes: bytes,
    *,
    min_rms_floor: float,
    med_rms_floor: float,
) -> tuple[np.ndarray | None, int, float, dict[str, Any]]:
    bio = io.BytesIO(raw_bytes)
    data, sr = sf.read(bio, dtype="float32", always_2d=True)
    if sr < MIN_ORIG_SR:
        return None, sr, 0.0, {"reason": f"orig_sr={sr}<{MIN_ORIG_SR}"}
    mono = data.mean(axis=1).astype(np.float32)
    orig_dur = float(len(mono)) / float(sr)
    if orig_dur < MIN_DUR_SEC or orig_dur > MAX_DUR_SEC:
        return None, sr, orig_dur, {"reason": f"dur={orig_dur:.1f}s"}
    if sr != TARGET_SR:
        g = math.gcd(TARGET_SR, sr)
        mono = resample_poly(mono, TARGET_SR // g, sr // g).astype(np.float32)
    peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
    if peak > 0.99:
        mono = (mono * (0.98 / peak)).astype(np.float32)

    dur = len(mono) / float(TARGET_SR)
    if dur < MIN_DUR_SEC:
        return None, sr, orig_dur, {"reason": f"post_dur={dur:.1f}s"}
    win_rms = []
    for s0 in range(5, 60, 5):
        seg = mono[s0 * TARGET_SR : (s0 + 5) * TARGET_SR]
        if len(seg) < 5 * TARGET_SR:
            return None, sr, orig_dur, {"reason": "short_seg"}
        win_rms.append(float(np.sqrt(np.mean(seg ** 2) + 1e-12)))
    min_rms = min(win_rms)
    med_rms = float(np.median(win_rms))
    if min_rms < min_rms_floor or med_rms < med_rms_floor:
        return None, sr, orig_dur, {"reason": f"too_quiet min={min_rms:.5f} med={med_rms:.5f}"}
    return mono, sr, orig_dur, {"dur": round(dur, 3), "min_rms": round(min_rms, 5), "med_rms": round(med_rms, 5)}


def query_ia_buckets(queries: list[tuple[str, str]], rows: int = 60, pages: tuple[int, ...] = (1, 2)) -> list[tuple[str, dict[str, Any]]]:
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    seen_ids: set[str] = set()
    for bucket, q in queries:
        by_bucket[bucket] = []
        for page in pages:
            params = urllib.parse.urlencode({
                "q": q,
                "fl[]": ["identifier", "title", "creator", "licenseurl", "subject", "collection"],
                "sort[]": "downloads desc",
                "rows": rows,
                "page": page,
                "output": "json",
            }, doseq=True)
            url = f"https://archive.org/advancedsearch.php?{params}"
            try:
                res = http_get_json(url, timeout=30)
                docs = res.get("response", {}).get("docs", [])
                for doc in docs:
                    ident = doc.get("identifier", "")
                    if ident and ident not in seen_ids:
                        seen_ids.add(ident)
                        by_bucket[bucket].append(doc)
            except Exception as e:
                print(f"[IA] Query failed {bucket} p{page}: {e}", flush=True)
        print(f"[IA] Bucket {bucket}: {len(by_bucket[bucket])} unique items", flush=True)

    # Interleave across buckets for genre/scene diversity
    interleaved: list[tuple[str, dict[str, Any]]] = []
    bnames = list(by_bucket.keys())
    max_len = max((len(v) for v in by_bucket.values()), default=0)
    for i in range(max_len):
        for b in bnames:
            if i < len(by_bucket[b]):
                interleaved.append((b, by_bucket[b][i]))
    return interleaved


def pick_audio_file_from_meta(meta: dict, bad_words: tuple[str, ...]) -> tuple[str, int] | None:
    files = meta.get("files", [])
    cands = []
    for f in files:
        name = f.get("name", "")
        low = name.lower()
        # Avoid _64kb low-bitrate derivatives if higher-quality mp3/ogg/flac/wav exists!
        if not (low.endswith(".mp3") or low.endswith(".ogg") or low.endswith(".flac") or low.endswith(".wav")):
            continue
        if has_bad_words(name, bad_words):
            continue
        try:
            sz = int(f.get("size", 0))
        except Exception:
            sz = 0
        if sz < 550_000 or sz > 4_800_000:
            continue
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
        if dur_est is not None and (dur_est < MIN_DUR_SEC + 3 or dur_est > MAX_DUR_SEC - 5):
            continue
        # Prefer full-bitrate mp3/ogg (1-6.5 MB, fast download) over _64kb derivatives
        is_64k = 1 if ("64kb" in low) else 0
        ext_pref = 0 if low.endswith(".mp3") else (1 if low.endswith(".ogg") else (2 if low.endswith(".wav") else 3))
        cands.append((is_64k, ext_pref, sz, name))
    if not cands:
        return None
    cands.sort()
    _, _, sz, fname = cands[0]
    return fname, sz


def fetch_domain_sources(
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
    require_open_license: bool = True,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_f in out_dir.glob(f"{file_prefix}_*.wav"):
        old_f.unlink()

    interleaved = query_ia_buckets(queries)
    # Pre-filter distinct creators & bad words deterministically BEFORE parallel fetch
    used_artists = set(blocked_artists)
    used_ids = set(blocked_ids)
    filtered_pool: list[tuple[str, dict[str, Any], str, str, str, str]] = []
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
        if require_open_license and not any(tok in lic_low for tok in ("creativecommons.org", "publicdomain", "zero", "cc0")):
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

    from concurrent.futures import ThreadPoolExecutor, as_completed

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
    # Process in gentle batches of 6 (max_workers=3, zero IA throttling!) with strict 25s wall-clock cap per file
    cursor = 0
    batch_sz = 6
    while len(entries) < TARGET_COUNT_PER_DOMAIN and cursor < len(filtered_pool):
        batch = filtered_pool[cursor : cursor + batch_sz]
        cursor += batch_sz
        print(f"[{domain.upper()}] Batch {cursor-len(batch)}..{cursor} (have {len(entries)}/{TARGET_COUNT_PER_DOMAIN})...", flush=True)
        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(try_one, it) for it in batch]
            for fut in as_completed(futs):
                if len(entries) >= TARGET_COUNT_PER_DOMAIN:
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
                    "split": "s75_single_blind_new_source_only",
                })
                print(f"  [OK {idx:02d}/{TARGET_COUNT_PER_DOMAIN}] {out_name} (orig_sr={orig_sr}, dur={entries[-1]['duration_sec']:.1f}s, med_rms={q['med_rms']})", flush=True)

    assert len(entries) == TARGET_COUNT_PER_DOMAIN, f"Only acquired {len(entries)}/{TARGET_COUNT_PER_DOMAIN} for {domain}!"
    return entries


def main() -> None:
    blocked_artists, blocked_titles, blocked_ids = load_music_exclusions()
    print(f"Loaded music exclusions: {len(blocked_artists)} artist keys, {len(blocked_titles)} titles, {len(blocked_ids)} archive IDs.", flush=True)

    music_queries = [
        ("netlabels_elec_house", "collection:netlabels AND mediatype:audio AND (subject:electronic OR subject:house OR subject:idm OR subject:downtempo)"),
        ("netlabels_classical_piano", "collection:netlabels AND mediatype:audio AND (subject:classical OR subject:piano OR subject:chamber OR subject:cello)"),
        ("netlabels_folk_indie", "collection:netlabels AND mediatype:audio AND (subject:folk OR subject:indie OR subject:acoustic OR subject:guitar)"),
        ("netlabels_jazz_funk", "collection:netlabels AND mediatype:audio AND (subject:jazz OR subject:funk OR subject:soul OR subject:blues)"),
        ("musopen_open", "collection:musopen AND mediatype:audio"),
    ]
    env_queries = [
        ("field_urban_street", 'mediatype:audio AND (subject:"field recording" OR subject:fieldrecording OR subject:soundscape) AND (subject:city OR subject:street OR subject:traffic OR subject:urban OR subject:train)'),
        ("field_nature_outdoor", 'mediatype:audio AND (subject:"field recording" OR subject:fieldrecording OR subject:soundscape) AND (subject:nature OR subject:forest OR subject:birds OR subject:river OR subject:wind OR subject:ocean)'),
        ("field_indoor_public", 'mediatype:audio AND (subject:"field recording" OR subject:fieldrecording OR subject:ambience) AND (subject:cafe OR subject:market OR subject:station OR subject:crowd OR subject:rain OR subject:room)'),
        ("field_general_cc", 'mediatype:audio AND (subject:"field recording" OR subject:"field recordings") AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*)'),
        ("soundscape_general_cc", 'mediatype:audio AND subject:soundscape AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*)'),
    ]

    music_entries = fetch_domain_sources(
        domain="music",
        out_dir=MUSIC_OUT,
        file_prefix="s75_music",
        queries=music_queries,
        bad_words=MUSIC_BAD_WORDS,
        blocked_artists=blocked_artists,
        blocked_titles=blocked_titles,
        blocked_ids=blocked_ids,
        min_rms_floor=0.005,
        med_rms_floor=0.015,
    )
    env_entries = fetch_domain_sources(
        domain="env",
        out_dir=ENV_OUT,
        file_prefix="s75_env",
        queries=env_queries,
        bad_words=ENV_BAD_WORDS,
        blocked_artists=set(),
        blocked_titles=set(),
        blocked_ids=set(e["archive_id"] for e in music_entries) | blocked_ids,
        min_rms_floor=0.002,
        med_rms_floor=0.005,
    )

    # Final strict verification assertions
    for e in music_entries + env_entries:
        assert e["orig_sample_rate"] >= MIN_ORIG_SR, f"orig_sr violation: {e}"
    assert set(e["artist_key"] for e in music_entries).isdisjoint(blocked_artists)
    assert len(set(e["artist_key"] for e in music_entries)) == TARGET_COUNT_PER_DOMAIN
    assert len(set(e["artist_key"] for e in env_entries)) == TARGET_COUNT_PER_DOMAIN
    assert set(e["archive_id"] for e in music_entries).isdisjoint(set(e["archive_id"] for e in env_entries))

    manifest = {
        "manifest_version": "s75_single_blind_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "16 brand-new >=16kHz music tracks (4 completely disjoint 4-tuples) + 16 brand-new >=16kHz real-world continuous environment field recordings (4 completely disjoint 4-tuples). Zero overlap with cc0_music_16k (all 30), DEMAND (all 18), and retired §72 sources. Single-use blind verification set.",
        "min_orig_sample_rate_enforced": MIN_ORIG_SR,
        "counts": {"music": len(music_entries), "env": len(env_entries)},
        "music_sources": music_entries,
        "env_sources": env_entries,
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE! Saved {MANIFEST_OUT} (16 music + 16 env, all orig_sr >= {MIN_ORIG_SR} Hz)", flush=True)


if __name__ == "__main__":
    main()
