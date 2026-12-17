"""Section 96 Real Continuous Un-Spliced Recording Downloader & Multi-Field Anti-Overlap Checker.

Strictly implements ALL §96.1 #1-#3 rules:
1) Locks `s96_acquisition_rules_lock.json` BEFORE downloading ANY audio.
2) Reads ONLY existing historical manifest JSONs (ZERO opening/rehashing of old or sealed WAVs!)
   and checks multi-field overlap across archive_id, creator, artist_key, title, album, track name,
   collaborators, and non-generic normalized tokens (>=3 chars).
3) Acquires 12 independent live music sessions (IA Live Music Archive `etree` + open-license live
   performances with performer + date/venue/source/lineage evidence) + 12 independent real continuous
   field recordings (target 6 natural + 6 human/urban, strictly excluding netlabels/synth/drone/music
   albums and requiring real recordist + location/date/recording evidence).
4) Enforces duration in [300.0s, 600.0s], orig_sample_rate >= 16000 Hz, and exact §96.1 #3 mechanical
   QC on pre-norm [-1, 1] 16 kHz mono primary window [30.0s, 271.0s).
5) Saves full candidate manifest + complete exclusion log with `manual_review_status="pending_manual_audit"`
   so metadata can be audited BEFORE locking the final manifest and BEFORE any model scoring!
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import re
import time
from typing import Any
import urllib.parse

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from fetch_s75_blind_sources import (
    MIN_ORIG_SR,
    TARGET_SR,
    http_get_bytes,
    http_get_json,
    norm_key,
    sha256_file,
    slugify,
)
from s96_continuous_core import MAX_FULL_DUR_SEC, MIN_FULL_DUR_SEC, run_mechanical_qc
from wiring_v1 import V1_OUT_DIR

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MUSIC_OUT = DATA_DIR / "s96_real_live_music_16k"
ENV_OUT = DATA_DIR / "s96_real_field_env_16k"
RULES_LOCK_OUT = V1_OUT_DIR / "s96_acquisition_rules_lock.json"
PROGRESS_PATH = DATA_DIR / "s96_real_continuous_progress.json"
MANIFEST_CAND_OUT = DATA_DIR / "s96_real_continuous_candidates.json"
EXCLUSION_LOG_OUT = V1_OUT_DIR / "s96_real_continuous_exclusion_log.json"

HIST_MANIFESTS = (
    V1_OUT_DIR / "source_manifest_v1.json",
    ROOT / "runs" / "phase0_audit" / "source_manifest.json",
    DATA_DIR / "replication_source_manifest.json",
    DATA_DIR / "s75_blind_source_manifest.json",
    DATA_DIR / "s79_blind_source_manifest.json",
    DATA_DIR / "s84_formal_source_manifest.json",
    DATA_DIR / "s92_stepB_source_manifest.json",
)

BAD_CREATOR_KEYS = frozenset({
    "", "unknown", "anonymous", "anon", "various", "variousartists", "va", "none", "na", "null",
    "internetarchive", "archiveorg", "communityaudio", "opensourceaudio", "publicdomain",
    "freesound", "freesoundorg", "netlabels", "unknownartist", "uncredited", "nosource",
})

# Generic words excluded from creator-token overlap auto-block (only real artist/person tokens trigger block!)
GENERIC_STOP_TOKENS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "into", "over", "under", "near", "live",
    "band", "music", "sound", "sounds", "audio", "field", "recording", "recordings", "record",
    "records", "project", "ensemble", "orchestra", "trio", "quartet", "quintet", "choir", "group",
    "feat", "featuring", "presents", "sessions", "session", "concert", "festival", "show", "set",
    "tour", "hall", "club", "theater", "theatre", "park", "street", "city", "town", "village",
    "rain", "wind", "water", "river", "stream", "brook", "creek", "ocean", "waves", "sea", "beach",
    "forest", "woods", "woodland", "birds", "bird", "nature", "natural", "night", "morning",
    "evening", "summer", "winter", "spring", "autumn", "ambient", "ambience", "soundscape",
    "noise", "traffic", "train", "station", "subway", "metro", "market", "crowd", "people",
    "cafe", "harbor", "harbour", "airport", "church", "bell", "bells", "garden", "mountain",
    "lake", "valley", "island", "bridge", "road", "highway", "alley", "plaza", "square",
    "zoom", "tascam", "sony", "rode", "sennheiser", "olympus", "binaural", "stereo", "mono",
    "microphone", "mic", "wav", "flac", "mp3", "ogg", "vbr", "khz", "bit", "new", "old", "big",
    "little", "blue", "red", "black", "white", "green", "dark", "light", "one", "two", "three",
    "part", "vol", "volume", "track", "disc", "side", "version", "original", "master", "mix",
    "radio", "archive", "public", "domain", "open", "free", "creative", "commons", "podcast",
    "john", "james", "david", "michael", "robert", "paul", "mark", "chris", "peter", "alex",
    "daniel", "martin", "thomas", "richard", "george", "andrew", "kevin", "brian", "steve",
    "mike", "matt", "ryan", "adam", "ben", "dan", "tom", "sam", "joe", "jim", "bob", "tim",
    "nick", "max", "lee", "ray", "roy", "jay", "kim", "ann", "sara", "mary", "lisa", "anna",
    "london", "paris", "berlin", "tokyo", "york", "chicago", "boston", "seattle", "austin",
    "san", "los", "california", "oregon", "texas", "france", "germany", "italy", "spain",
    "japan", "england", "scotland", "canada", "australia", "poland", "sweden", "norway",
})

# Strict music/track exclusion words for continuous single live tracks
LIVE_MUSIC_BAD_TRACK = (
    "intro", "outro", "tuning", "banter", "talk", "speech", "interview", "applause", "crowd",
    "announcement", "encore break", "stage banter", "soundcheck", "medley", "megamix", "mixtape",
    "compilation", "various artists", "full show", "complete show", "entire set", "set 1", "set 2",
    "dj mix", "podcast", "radio show", "audiobook", "lecture", "sermon", "spoken",
)

# Strict exclusion words for real field recordings (rejects netlabels, ambient/drone/synth albums, loops!)
ENV_NON_FIELD_BAD = (
    # [RULE ADDENDUM v1] "sound art" removed from hard block (killed 481 subject:"field recording" items);
    # spoken-word / broadcast / audiobook / lecture terms added after manual review caught 4 such leaks.
    "netlabel", "netlabels", "synthesizer", "synth", "drone", "ambient album", "dark ambient",
    "electroacoustic", "experimental music", "noise music", "industrial", "techno",
    "electronica", "electronic music", "idm", "dub", "hip hop", "hiphop", "rock", "jazz", "metal",
    "punk", "classical", "piano", "guitar", "violin", "cello", "flute", "saxophone", "trumpet",
    "drums", "drum", "bassline", "beats", "lo-fi", "lofi", "chillout", "meditation music",
    "relaxing music", "sleep music", "healing", "chakra", "432hz", "528hz", "binaural beats",
    "isochronic", "white noise generator", "pink noise", "brown noise", "looped", "seamless loop",
    "sound effect pack", "sfx pack", "sample pack", "podcast", "interview", "audiobook", "lecture",
    "sermon", "speech", "spoken word", "news", "commentary", "radio show", "talk show",
    "bandcamp", "mixtape", "remix", "remixed", "composed by", "composition", "improvisation",
    "modular", "eurorack", "tape loop", "album", "discography", "compilation", "various artists",
    "librivox", "libravox", "audiobooks", "audio book", "radio program", "radio programme",
    "weekly radio", "radio broadcast", "broadcast", "lectures", "speaking", "talk", "interviews",
    "narrated", "narration", "narrator", "reading", "chapter", "professor", "discussion",
    "conversation", "episode", "panel", "presentation", "seminar", "webinar", "conference talk",
    "talkshow", "cafe scientifique", "university profiles",
)

# Positive continuous real field-recording evidence keywords (must appear in metadata/description/subject)
ENV_EVIDENCE_WORDS = (
    "recorded", "recording", "field recording", "field-recording", "captured", "microphone", "mic",
    "zoom", "tascam", "hydrophone", "binaural", "stereo", "soundscape", "ambience", "ambient sound",
    "location", "outdoor", "outdoors", "forest", "woods", "river", "stream", "creek", "ocean",
    "beach", "rain", "thunder", "storm", "wind", "birds", "birdsong", "dawn chorus", "frogs",
    "insects", "cicadas", "crickets", "waterfall", "street", "traffic", "train", "station",
    "subway", "metro", "tram", "bus", "ferry", "harbor", "harbour", "market", "plaza", "square",
    "cafe", "park", "city", "urban", "village", "church", "bells", "airport", "walk", "soundwalk",
)

# Locked query buckets (order strictly preserved!)
LIVE_MUSIC_QUERIES = [
    ("etree_acoustic_folk", 'collection:etree AND (subject:"acoustic" OR subject:"folk" OR subject:"bluegrass") AND NOT access-restricted-item:true'),
    ("etree_jazz_blues", 'collection:etree AND (subject:"jazz" OR subject:"blues" OR subject:"funk") AND NOT access-restricted-item:true'),
    ("etree_rock_jam", 'collection:etree AND (subject:"rock" OR subject:"indie" OR subject:"jam") AND NOT access-restricted-item:true'),
    ("etree_chamber_world", 'collection:etree AND (subject:"classical" OR subject:"chamber" OR subject:"world" OR subject:"solo") AND NOT access-restricted-item:true'),
    ("etree_general_live", 'collection:etree AND mediatype:etree AND NOT access-restricted-item:true'),
]

ENV_NATURAL_QUERIES = [
    # [RULE ADDENDUM v1, 2026-12-16] Strict positive-subject queries first (the original broad
    # queries returned mostly lectures/audiobooks/radio programs; 481 real field-recording items
    # were also wrongly killed by the bare "sound art" term — fixed in ENV_NON_FIELD_BAD below).
    ("nat_strict_fieldrec_feature", 'mediatype:audio AND subject:"field recording" AND (rain OR river OR stream OR creek OR ocean OR waves OR waterfall OR forest OR birds OR birdsong OR frogs OR crickets OR wind) AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*) AND NOT collection:netlabels AND NOT subject:music AND NOT subject:podcast AND NOT subject:"audiobook"'),
    ("nat_strict_nature_subjects", 'mediatype:audio AND (subject:"nature sounds" OR subject:"field recordings" OR subject:"environmental sounds" OR subject:"natural sounds") AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*) AND NOT collection:netlabels AND NOT subject:music AND NOT subject:podcast AND NOT subject:"audiobook"'),
    ("nat_strict_fieldrec_forest_birds", 'mediatype:audio AND subject:"field recording" AND (forest OR woodland OR birds OR birdsong OR dawn OR frogs OR crickets OR wildlife) AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*) AND NOT collection:netlabels AND NOT subject:music'),
    ("nat_rain_water", 'mediatype:audio AND (subject:"field recording" OR subject:"field recordings" OR title:"field recording") AND (rain OR river OR stream OR creek OR ocean OR waves OR waterfall) AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*) AND NOT collection:netlabels'),
    ("nat_forest_birds", 'mediatype:audio AND (subject:"field recording" OR subject:"field recordings" OR subject:"nature" OR title:"nature") AND (birds OR forest OR woodland OR dawn OR frogs OR crickets OR wind) AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*) AND NOT collection:netlabels'),
    ("nat_nature_general", 'mediatype:audio AND (subject:"nature sounds" OR subject:"natural sounds" OR subject:"wildlife" OR subject:"outdoors") AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*) AND NOT collection:netlabels'),
]

ENV_URBAN_QUERIES = [
    # [RULE ADDENDUM v1, 2026-12-16] Strict subject-scoped urban field-recording queries first.
    ("urb_strict_fieldrec_city_subject", 'mediatype:audio AND subject:"field recording" AND (subject:urban OR subject:city OR subject:street OR subject:traffic OR subject:market OR subject:subway OR subject:station OR subject:train OR subject:"city sounds" OR subject:soundwalk OR subject:"urban sounds") AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*) AND NOT collection:netlabels AND NOT subject:music AND NOT subject:podcast'),
    ("urb_strict_city_subjects", 'mediatype:audio AND (subject:"city sounds" OR subject:"urban soundscape" OR subject:"street sounds" OR subject:"soundwalk" OR subject:"city ambience" OR subject:"street ambience" OR subject:"urban ambience") AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*) AND NOT collection:netlabels AND NOT subject:music AND NOT subject:podcast'),
    ("urb_transit_train", 'mediatype:audio AND (subject:"field recording" OR subject:"field recordings" OR title:"field recording" OR subject:"soundscape") AND (train OR station OR subway OR metro OR tram OR ferry OR harbor OR airport) AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*) AND NOT collection:netlabels'),
    ("urb_street_city", 'mediatype:audio AND (subject:"field recording" OR subject:"field recordings" OR title:"field recording" OR subject:"urban") AND (street OR city OR traffic OR market OR square OR crowd OR cafe OR plaza) AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*) AND NOT collection:netlabels'),
    ("urb_soundwalk_env", 'mediatype:audio AND (subject:"soundwalk" OR subject:"city sounds" OR subject:"urban field recording" OR title:"street" OR title:"station") AND (subject:"field recording" OR subject:"ambience" OR subject:"soundscape") AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*) AND NOT collection:netlabels'),
]


def tokenize_names(text: str) -> set[str]:
    """Extract normalized alphanumeric tokens (>=3 chars) excluding generic stop words."""
    toks = re.findall(r"[a-z0-9]{3,}", (text or "").lower())
    return {t for t in toks if t not in GENERIC_STOP_TOKENS and not t.isdigit()}


def load_historical_exclusions() -> dict[str, Any]:
    """Read-only scan of ALL existing manifest JSONs (ZERO opening/rehashing of old/sealed WAVs!)."""
    hist_ids: set[str] = set()
    hist_shas: set[str] = set()
    hist_creator_keys: set[str] = set()
    hist_creator_tokens: set[str] = set()
    hist_title_keys: set[str] = set()
    sources_scanned: list[str] = []

    def ingest_creator(val: str) -> None:
        if not val:
            return
        k = norm_key(val)
        if len(k) >= 3 and k not in BAD_CREATOR_KEYS:
            hist_creator_keys.add(k)
        hist_creator_tokens.update(tokenize_names(val))

    for mp in HIST_MANIFESTS:
        if not mp.exists():
            continue
        sources_scanned.append(str(mp))
        m = json.loads(mp.read_text(encoding="utf-8"))

        # v0 / v1 source manifest structure
        if "w_real_cc0_music" in m:
            for t in m["w_real_cc0_music"].get("tracks", []):
                ingest_creator(str(t.get("artist_key", "")))
                if t.get("orig_path"):
                    stem = Path(str(t["orig_path"])).stem
                    hist_title_keys.add(norm_key(stem))
                    # Also extract artist prefix before " - " or "___"
                    for sep in (" - ", "_-_", "___"):
                        if sep in stem:
                            ingest_creator(stem.split(sep)[0])
        if "w_field_demand_sample" in m:
            for d in m["w_field_demand_sample"].get("entries", []):
                if d.get("name"):
                    hist_ids.add(str(d["name"]))

        # Retired blind / formal manifests
        for list_key in ("music_new_sources", "music_sources", "env_sources"):
            for e in m.get(list_key, []):
                if e.get("archive_id"):
                    hist_ids.add(str(e["archive_id"]))
                if e.get("wav_sha256"):
                    hist_shas.add(str(e["wav_sha256"]))
                ingest_creator(str(e.get("creator", "")))
                ingest_creator(str(e.get("artist_key", "")))
                for tk in ("item_title", "orig_filename"):
                    if e.get(tk):
                        raw = Path(str(e[tk])).stem if tk == "orig_filename" else str(e[tk])
                        nk = norm_key(raw)
                        if len(nk) >= 4:
                            hist_title_keys.add(nk)
                        # Catch §94.2 Buben-style "artist - title" inside titles!
                        if " - " in raw:
                            ingest_creator(raw.split(" - ")[0])

    return {
        "manifests_scanned": sources_scanned,
        "hist_ids": hist_ids,
        "hist_shas": hist_shas,
        "hist_creator_keys": hist_creator_keys,
        "hist_creator_tokens": hist_creator_tokens,
        "hist_title_keys": hist_title_keys,
    }


def is_valid_real_creator(creator_str: str, ident: str) -> tuple[bool, str]:
    c = (creator_str or "").strip()
    if not c:
        return False, ""
    ak = norm_key(c)
    ik = norm_key(ident)
    if len(ak) < 3 or ak in BAD_CREATOR_KEYS:
        return False, ""
    if ak == ik or (len(ik) >= 6 and ak == ik[: len(ak)] and len(ak) >= len(ik) - 2):
        return False, ""
    return True, ak


def check_multi_field_overlap(
    *,
    ident: str,
    creator: str,
    ak: str,
    title: str,
    track_name: str,
    desc: str,
    hist: dict[str, Any],
    batch_ids: set[str],
    batch_creators: set[str],
    batch_tokens: set[str],
    batch_titles: set[str],
) -> tuple[bool, str, list[str]]:
    """Strict §96.1 #2 multi-field overlap check across creator, aliases, collaborators, title, track."""
    flags: list[str] = []
    if ident in hist["hist_ids"] or ident in batch_ids:
        return False, "duplicate_archive_id", flags

    # Exact or substring creator match
    for existing in (hist["hist_creator_keys"] | batch_creators):
        if ak == existing or (min(len(ak), len(existing)) >= 5 and (ak in existing or existing in ak)):
            return False, f"creator_overlap ({ak} ~ {existing})", flags

    # Title / track match
    tk_title = norm_key(title)
    tk_track = norm_key(Path(track_name).stem)
    for tk in (tk_title, tk_track):
        if len(tk) >= 6 and (tk in hist["hist_title_keys"] or tk in batch_titles):
            return False, f"title_overlap ({tk})", flags

    # Multi-field token check (catches §94.2 Buben-style cross-domain creator-in-title/collaborator!)
    cand_creator_toks = tokenize_names(creator)
    cand_title_toks = tokenize_names(f"{title} {Path(track_name).stem}")
    hit_c = cand_creator_toks & (hist["hist_creator_tokens"] | batch_tokens)
    if hit_c:
        return False, f"creator_token_overlap ({sorted(hit_c)[:4]})", flags
    hit_t = cand_title_toks & (hist["hist_creator_tokens"] | batch_tokens)
    if hit_t:
        # Strict block if >= 5-char distinctive artist token appears in title/track!
        strong = [w for w in hit_t if len(w) >= 5]
        if strong:
            return False, f"title_matches_hist_creator_token ({sorted(strong)[:4]})", flags
        flags.append(f"short_token_review:{sorted(hit_t)[:4]}")

    # Description check (flag for manual review if distinctive historical creator token appears)
    desc_toks = tokenize_names(desc[:800])
    hit_d = {w for w in (desc_toks & hist["hist_creator_tokens"]) if len(w) >= 6}
    if hit_d:
        flags.append(f"desc_token_review:{sorted(hit_d)[:4]}")

    return True, "ok", flags


def query_ia_bucket_ordered(queries: list[tuple[str, str]], rows: int = 80, pages: tuple[int, ...] = (1, 2, 3, 4)) -> list[dict[str, Any]]:
    """Deterministic bucket query returning ordered unique candidates with full metadata fields."""
    fields = ["identifier", "title", "creator", "licenseurl", "rights", "subject", "collection", "date", "venue", "coverage", "source", "description"]
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for bname, q in queries:
        b_cnt = 0
        for page in pages:
            params = [("q", q), ("rows", str(rows)), ("page", str(page)), ("output", "json")]
            for fl in fields:
                params.append(("fl[]", fl))
            url = "https://archive.org/advancedsearch.php?" + urllib.parse.urlencode(params)
            try:
                data = http_get_json(url, timeout=30)
            except Exception as exc:
                print(f"  [IA WARN] {bname} p{page}: {exc}", flush=True)
                continue
            docs = data.get("response", {}).get("docs", [])
            if not docs:
                break
            for d in docs:
                ident = str(d.get("identifier", "")).strip()
                if not ident or ident in seen:
                    continue
                seen.add(ident)
                d["_bucket"] = bname
                out.append(d)
                b_cnt += 1
        print(f"[IA] Bucket {bname}: {b_cnt} unique items", flush=True)
    return out


def flatten_field(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, list):
        return "; ".join(str(x) for x in val if x is not None)
    return str(val)


def pick_continuous_track_from_meta(meta: dict[str, Any], domain: str) -> tuple[dict[str, Any] | None, str]:
    """Deterministic §96.1 #1 within-item track selector for [300.0s, 600.0s] single uninterrupted tracks."""
    files = meta.get("files", [])
    # Prefer lossless/WAV/FLAC/high-quality OGG/MP3; sort deterministically by format priority then filename
    ext_rank = {".flac": 0, ".wav": 1, ".ogg": 2, ".mp3": 3}
    cands = []
    for f in files:
        name = str(f.get("name", ""))
        low = name.lower()
        ext = Path(low).suffix
        if ext not in ext_rank:
            continue
        if any(bad in low for bad in ("_64kb", "sample", "preview", "spectrogram", "__ia_thumb")):
            continue
        if domain == "music" and any(bad in low for bad in LIVE_MUSIC_BAD_TRACK):
            continue
        # Check track title too
        ttitle = str(f.get("title", "")).lower()
        if domain == "music" and any(bad in ttitle for bad in LIVE_MUSIC_BAD_TRACK):
            continue
        # Parse declared length if present
        lstr = str(f.get("length", "")).strip()
        dur = None
        if lstr:
            try:
                if ":" in lstr:
                    parts = [float(p) for p in lstr.split(":")]
                    dur = parts[0] * 60.0 + parts[1] if len(parts) == 2 else (parts[0] * 3600.0 + parts[1] * 60.0 + parts[2] if len(parts) == 3 else None)
                else:
                    dur = float(lstr)
            except Exception:
                dur = None
        if dur is not None and (dur < MIN_FULL_DUR_SEC or dur > MAX_FULL_DUR_SEC):
            continue
        sz = int(f.get("size", 0) or 0)
        if sz <= 0 or sz > 95_000_000:  # avoid giant >95MB raw multi-channel files
            continue
        cands.append((ext_rank[ext], name, f, dur))

    if not cands:
        return None, "no_audio_file_in_300_600s_range"
    cands.sort(key=lambda x: (x[0], x[1].lower()))
    _, _, chosen, _ = cands[0]
    return chosen, "ok"


def validate_item_metadata(doc: dict[str, Any], meta_md: dict[str, Any], domain: str) -> tuple[bool, str, dict[str, str]]:
    """Check strict §96.1 #1 license + continuous-recording evidence BEFORE downloading audio."""
    ident = str(doc["identifier"])
    creator = flatten_field(meta_md.get("creator") or doc.get("creator"))
    title = flatten_field(meta_md.get("title") or doc.get("title"))
    desc = flatten_field(meta_md.get("description") or doc.get("description"))
    subj = flatten_field(meta_md.get("subject") or doc.get("subject"))
    coll = flatten_field(meta_md.get("collection") or doc.get("collection"))
    lic = flatten_field(meta_md.get("licenseurl") or doc.get("licenseurl"))
    rights = flatten_field(meta_md.get("rights") or doc.get("rights"))
    date = flatten_field(meta_md.get("date") or doc.get("date"))
    venue = flatten_field(meta_md.get("venue") or doc.get("venue"))
    cov = flatten_field(meta_md.get("coverage") or doc.get("coverage"))
    source = flatten_field(meta_md.get("source") or doc.get("source"))
    lineage = flatten_field(meta_md.get("lineage"))
    taper = flatten_field(meta_md.get("taper"))

    ok_c, ak = is_valid_real_creator(creator, ident)
    if not ok_c:
        return False, "invalid_or_missing_creator", {}

    blob_low = f"{title} {subj} {coll} {desc[:1200]}".lower()

    if domain == "music":
        # Must be trade-friendly etree OR explicit CC/PD license
        is_etree = "etree" in coll.lower()
        is_open_lic = ("creativecommons.org" in lic.lower()) or ("publicdomain" in lic.lower())
        if not (is_etree or is_open_lic):
            return False, "no_etree_or_open_license", {}
        if "netlabels" in coll.lower():
            return False, "excluded_netlabel_in_live_music", {}
        if any(b in title.lower() for b in ("compilation", "various artists", "mixtape", "megamix", "dj mix", "podcast")):
            return False, "excluded_mix_or_compilation", {}
        # Require continuous live concert evidence: >= 2 of {date, venue/coverage, source/lineage/taper}
        ev_fields = [bool(date.strip()), bool((venue + cov).strip()), bool((source + lineage + taper).strip())]
        if sum(ev_fields) < 2:
            return False, "insufficient_live_session_evidence", {}
        evidence = {
            "kind": "live_concert_etree" if is_etree else "live_open_license",
            "date": date.strip(),
            "venue_or_location": (venue.strip() + (" / " + cov.strip() if cov.strip() else "")).strip(" /"),
            "source_lineage": (source.strip() + (" | " + lineage.strip() if lineage.strip() else "")).strip(" |"),
            "taper": taper.strip(),
            "license_or_rights": lic.strip() or ("IA Live Music Archive (etree trade-friendly)" + (f"; {rights.strip()[:120]}" if rights.strip() else "")),
        }
        return True, "ok", evidence

    # Environment domain: real continuous natural / human field recordings ONLY!
    is_open_lic = ("creativecommons.org" in lic.lower()) or ("publicdomain" in lic.lower())
    if not is_open_lic:
        return False, "no_cc_or_pd_license", {}
    if "netlabels" in coll.lower() or "etree" in coll.lower():
        return False, "excluded_music_collection_in_env", {}
    for bw in ENV_NON_FIELD_BAD:
        if re.search(r"\b" + re.escape(bw) + r"\b", blob_low):
            return False, f"excluded_non_field_term:{bw}", {}
    # [RULE ADDENDUM v1] Strong positive evidence required: subject must carry an explicit
    # field-recording / nature-sounds / soundscape tag, OR the text must explicitly say
    # "field recording(s)" / "recorded with|on|at|using|by".
    subject_low = subj.lower()
    _strong_subjects = (
        "field recording", "field recordings", "nature sounds", "natural sounds",
        "environmental sounds", "environmental sound", "soundscape", "city sounds",
        "urban sounds", "street sounds", "soundwalk", "wildlife sounds", "nature recording",
    )
    _desc_low = desc[:1200].lower()
    has_strong_subject = any(ss in subject_low for ss in _strong_subjects)
    has_explicit_field_phrase = bool(re.search(r"field[- ]record(ing|ings|ed)", blob_low)) or bool(
        re.search(r"recorded\s+(with|on|at|using|by|in)\b", _desc_low)
    )
    if not (has_strong_subject or has_explicit_field_phrase):
        return False, "insufficient_strong_field_evidence", {}
    # Single file/collection tag alone is NOT enough -> require descriptive recording evidence + date/location/equipment/context
    has_ev_word = any(ew in blob_low for ew in ENV_EVIDENCE_WORDS)
    has_context = len(desc.strip()) >= 25 or bool(cov.strip()) or bool(source.strip()) or bool(date.strip())
    if not (has_ev_word and has_context):
        return False, "insufficient_continuous_field_evidence", {}
    evidence = {
        "kind": "continuous_field_recording",
        "date": date.strip(),
        "venue_or_location": (cov.strip() or venue.strip()),
        "source_lineage": source.strip(),
        "description_excerpt": re.sub(r"\s+", " ", desc.strip())[:240],
        "license_or_rights": lic.strip(),
    }
    return True, "ok", evidence


def decode_16k_mono_raw(raw_bytes: bytes) -> tuple[np.ndarray, int, float]:
    """Decode audio to 16 kHz mono [-1, 1] WITHOUT peak rescaling (§96.1 #3 exact pre-norm QC)."""
    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    if sr < MIN_ORIG_SR:
        raise ValueError(f"orig_sr_lt_16k ({sr})")
    mono = data.mean(axis=1).astype(np.float32)
    orig_dur = float(len(mono)) / float(sr)
    if orig_dur < MIN_FULL_DUR_SEC or orig_dur > MAX_FULL_DUR_SEC:
        raise ValueError(f"orig_dur_out_of_range ({orig_dur:.2f}s)")
    if sr != TARGET_SR:
        g = math.gcd(TARGET_SR, sr)
        mono = resample_poly(mono, TARGET_SR // g, sr // g).astype(np.float32)
    mono = np.clip(mono, -1.0, 1.0).astype(np.float32)
    return mono, int(sr), float(len(mono)) / float(TARGET_SR)


def fetch_group(
    *,
    domain: str,
    sub_quota_name: str,
    target_n: int,
    out_dir: Path,
    file_prefix: str,
    queries: list[tuple[str, str]],
    hist: dict[str, Any],
    existing: list[dict[str, Any]],
    exclusion_log: list[dict[str, Any]],
    batch_ids: set[str],
    batch_creators: set[str],
    batch_tokens: set[str],
    batch_titles: set[str],
    batch_shas: set[str],
    start_index: int,
    pages: tuple[int, ...] = (1, 2, 3, 4),
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    acquired = list(existing)
    if len(acquired) >= target_n:
        print(f"[{sub_quota_name}] Already have {len(acquired)}/{target_n} on disk.", flush=True)
        return acquired[:target_n]

    # [RULE ADDENDUM v1] Items rejected during manual metadata review are skipped on backfill.
    manual_rejected = {
        str(e.get("archive_id")) for e in exclusion_log
        if e.get("stage") == "manual_metadata_review" and e.get("archive_id")
    }

    raw_docs = query_ia_bucket_ordered(queries, rows=80, pages=pages)
    print(f"[{sub_quota_name}] Inspecting {len(raw_docs)} ordered IA items (need {target_n - len(acquired)} more)...", flush=True)

    # Batch-fetch item metadata in deterministic order using ThreadPoolExecutor
    def fetch_and_check_one(doc: dict[str, Any]) -> dict[str, Any]:
        ident = str(doc["identifier"])
        try:
            meta = http_get_json(f"https://archive.org/metadata/{ident}", timeout=25)
        except Exception as exc:
            return {"ok": False, "ident": ident, "reason": f"meta_fetch_error:{exc}"}
        md = meta.get("metadata", {}) or {}
        ok_m, reason_m, evidence = validate_item_metadata(doc, md, domain)
        if not ok_m:
            return {"ok": False, "ident": ident, "reason": reason_m}
        chosen_f, reason_f = pick_continuous_track_from_meta(meta, domain)
        if chosen_f is None:
            return {"ok": False, "ident": ident, "reason": reason_f}
        creator = flatten_field(md.get("creator") or doc.get("creator"))
        title = flatten_field(md.get("title") or doc.get("title"))
        desc = flatten_field(md.get("description") or doc.get("description"))
        _, ak = is_valid_real_creator(creator, ident)
        fname = str(chosen_f["name"])
        dl_url = f"https://archive.org/download/{ident}/{urllib.parse.quote(fname)}"
        try:
            raw_bytes = http_get_bytes(dl_url, timeout=90)
        except Exception as exc:
            return {"ok": False, "ident": ident, "reason": f"download_error:{exc}"}
        try:
            wav, orig_sr, dur_sec = decode_16k_mono_raw(raw_bytes)
        except Exception as exc:
            return {"ok": False, "ident": ident, "reason": f"decode_error:{exc}"}
        if orig_sr < MIN_ORIG_SR:
            return {"ok": False, "ident": ident, "reason": f"orig_sr_lt_16k ({orig_sr})"}
        qc = run_mechanical_qc(wav)
        if not qc["pass"]:
            return {"ok": False, "ident": ident, "reason": f"qc_failed:{qc['reason']}", "qc": qc}
        return {
            "ok": True,
            "ident": ident,
            "bucket": doc["_bucket"],
            "creator": creator,
            "artist_key": ak,
            "title": title,
            "track_title": str(chosen_f.get("title", "")).strip(),
            "orig_filename": fname,
            "desc": desc,
            "item_url": f"https://archive.org/details/{ident}",
            "download_url": dl_url,
            "orig_sample_rate": int(orig_sr),
            "duration_sec": float(len(wav)) / float(TARGET_SR),
            "evidence": evidence,
            "qc": qc,
            "wav": wav,
        }

    idx = 0
    batch_sz = 6
    while len(acquired) < target_n and idx < len(raw_docs):
        # Pre-filter obvious duplicate archive_id / creator before hitting network
        chunk = []
        while idx < len(raw_docs) and len(chunk) < batch_sz:
            d = raw_docs[idx]
            idx += 1
            ident = str(d["identifier"])
            if ident in manual_rejected:
                continue
            cr = flatten_field(d.get("creator"))
            ok_c, ak = is_valid_real_creator(cr, ident)
            if not ok_c:
                exclusion_log.append({"stage": "pre_meta", "sub_quota": sub_quota_name, "archive_id": ident, "reason": "invalid_or_missing_creator"})
                continue
            ok_ov, ov_r, _ = check_multi_field_overlap(
                ident=ident, creator=cr, ak=ak, title=flatten_field(d.get("title")),
                track_name="", desc=flatten_field(d.get("description")),
                hist=hist, batch_ids=batch_ids, batch_creators=batch_creators,
                batch_tokens=batch_tokens, batch_titles=batch_titles,
            )
            if not ok_ov:
                exclusion_log.append({"stage": "pre_meta_overlap", "sub_quota": sub_quota_name, "archive_id": ident, "creator": cr, "reason": ov_r})
                continue
            chunk.append(d)

        if not chunk:
            break
        print(f"[{sub_quota_name}] Checking batch up to idx {idx}/{len(raw_docs)} (have {len(acquired)}/{target_n})...", flush=True)
        with ThreadPoolExecutor(max_workers=4) as ex:
            res_list = list(ex.map(fetch_and_check_one, chunk))

        if idx % 60 < batch_sz and exclusion_log:
            from collections import Counter
            top_r = Counter(e["reason"].split(":")[0] for e in exclusion_log[-80:]).most_common(5)
            print(f"  [DIAG top reject reasons]: {top_r}", flush=True)

        for res in res_list:
            if len(acquired) >= target_n:
                break
            if not res["ok"]:
                exclusion_log.append({"stage": "fetch_or_qc", "sub_quota": sub_quota_name, "archive_id": res["ident"], "reason": res["reason"], "qc": res.get("qc")})
                continue

            # Re-verify multi-field overlap with full track title & item metadata sequentially!
            ok_ov, ov_r, flags = check_multi_field_overlap(
                ident=res["ident"], creator=res["creator"], ak=res["artist_key"],
                title=res["title"], track_name=res["orig_filename"], desc=res["desc"],
                hist=hist, batch_ids=batch_ids, batch_creators=batch_creators,
                batch_tokens=batch_tokens, batch_titles=batch_titles,
            )
            if not ok_ov:
                exclusion_log.append({"stage": "post_meta_overlap", "sub_quota": sub_quota_name, "archive_id": res["ident"], "creator": res["creator"], "reason": ov_r})
                continue

            slot_num = start_index + len(acquired) + 1
            out_name = f"{file_prefix}_{slot_num:02d}_{slugify(res['artist_key'], 16)}_{slugify(Path(res['orig_filename']).stem, 18)}.wav"
            out_path = out_dir / out_name
            sf.write(str(out_path), res["wav"], TARGET_SR, subtype="PCM_16")
            wsha = sha256_file(out_path)
            if wsha in hist["hist_shas"] or wsha in batch_shas:
                out_path.unlink(missing_ok=True)
                exclusion_log.append({"stage": "wav_sha_overlap", "sub_quota": sub_quota_name, "archive_id": res["ident"], "reason": "duplicate_wav_sha256"})
                continue

            rec = {
                "session_id": f"{file_prefix}_{slot_num:02d}",
                "domain": domain,
                "sub_category": sub_quota_name,
                "bucket": res["bucket"],
                "archive_id": res["ident"],
                "item_url": res["item_url"],
                "download_url": res["download_url"],
                "creator": res["creator"],
                "artist_key": res["artist_key"],
                "item_title": res["title"],
                "track_title": res["track_title"],
                "orig_filename": res["orig_filename"],
                "orig_sample_rate": res["orig_sample_rate"],
                "duration_sec": round(res["duration_sec"], 3),
                "n_samples": int(len(res["wav"])),
                "path": str(out_path),
                "wav_sha256": wsha,
                "continuous_evidence": res["evidence"],
                "mechanical_qc": res["qc"],
                "auto_review_flags": flags,
                "manual_review_status": "pending_manual_audit",
            }
            acquired.append(rec)
            batch_ids.add(res["ident"])
            batch_creators.add(res["artist_key"])
            batch_tokens.update(tokenize_names(res["creator"]))
            batch_titles.add(norm_key(res["title"]))
            batch_titles.add(norm_key(Path(res["orig_filename"]).stem))
            batch_shas.add(wsha)
            print(
                f"  [OK {len(acquired):02d}/{target_n}] {rec['session_id']} | creator='{rec['creator'][:28]}' "
                f"| sr={rec['orig_sample_rate']} | dur={rec['duration_sec']:.1f}s | rms={rec['mechanical_qc']['rms_primary']:.4f} | clip={rec['mechanical_qc']['clip_frame_ratio']:.4f}",
                flush=True,
            )

    return acquired


def main() -> None:
    t0 = time.perf_counter()
    hist = load_historical_exclusions()

    # 1) Lock acquisition rules BEFORE downloading ANY audio (§96.1 #1)!
    rules_lock = {
        "protocol_version": "s96_real_continuous_acquisition_rules_v1",
        "locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "targets": {"live_music": 12, "env_natural_target": 6, "env_urban_target": 6, "env_total": 12},
        "duration_range_sec": [MIN_FULL_DUR_SEC, MAX_FULL_DUR_SEC],
        "min_orig_sample_rate_hz": MIN_ORIG_SR,
        "primary_window_sec": [30.0, 271.0],
        "mechanical_qc_rules": {"rms_primary_gt": 1e-4, "max_zero_run_le_samples": 80000, "clip_frame_640_ratio_lt": 0.05, "clip_thresh": "32767/32768"},
        "within_item_track_selection": "deterministic: format priority (.flac > .wav > .ogg > .mp3) then alphabetical filename; length in [300, 600]s; excludes intro/tuning/banter/medley/full-show",
        "fallback_order": "exhaust env_natural buckets (target 6) and env_urban buckets (target 6); if either < 6, fill remainder from the other real field bucket in locked order and report exact composition",
        "live_music_queries": LIVE_MUSIC_QUERIES,
        "env_natural_queries": ENV_NATURAL_QUERIES,
        "env_urban_queries": ENV_URBAN_QUERIES,
        "rule_addendum_v1": {
            "date": "2026-12-16",
            "reason": "Manual metadata review found 3 of 6 first-round env_natural entries were a lecture, a LibriVox audiobook and a radio program; the original broad env queries also over-matched spoken/broadcast audio and the bare 'sound art' term had wrongly excluded 481 field-recording items.",
            "changes": [
                "env query pages extended from (1..4) to (1..8) per handoff step A.2",
                "strict positive-subject env queries prepended for natural and urban buckets",
                "ENV_NON_FIELD_BAD: removed 'sound art'; added spoken/broadcast/audiobook/lecture terms",
                "env metadata validation now requires strong positive field-recording evidence (strong subject tag or explicit 'field recording' / 'recorded with|on|at|using|by' phrase)",
                "manual_metadata_review entries in exclusion_log are skipped on backfill by archive_id",
            ],
            "thresholds_unchanged": {"min_orig_sample_rate_hz": MIN_ORIG_SR, "duration_range_sec": [MIN_FULL_DUR_SEC, MAX_FULL_DUR_SEC], "qc": "unchanged"},
        },
        "historical_exclusions_summary": {
            "manifests_scanned": hist["manifests_scanned"],
            "n_hist_ids": len(hist["hist_ids"]),
            "n_hist_shas": len(hist["hist_shas"]),
            "n_hist_creator_keys": len(hist["hist_creator_keys"]),
            "n_hist_creator_tokens": len(hist["hist_creator_tokens"]),
            "n_hist_title_keys": len(hist["hist_title_keys"]),
            "old_audio_opened_or_rehashed": False,
        },
    }
    RULES_LOCK_OUT.write_text(json.dumps(rules_lock, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[RULES LOCKED BEFORE DOWNLOAD] {RULES_LOCK_OUT}", flush=True)

    prog = {"music": [], "env_natural": [], "env_urban": [], "exclusion_log": []}
    if PROGRESS_PATH.exists():
        loaded = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
        for k in ("music", "env_natural", "env_urban"):
            prog[k] = [e for e in loaded.get(k, []) if Path(e["path"]).exists()]
        prog["exclusion_log"] = loaded.get("exclusion_log", [])

    batch_ids, batch_creators, batch_tokens, batch_titles, batch_shas = set(), set(), set(), set(), set()
    for k in ("music", "env_natural", "env_urban"):
        for e in prog[k]:
            batch_ids.add(e["archive_id"])
            batch_creators.add(e["artist_key"])
            batch_tokens.update(tokenize_names(e["creator"]))
            batch_titles.add(norm_key(e["item_title"]))
            batch_titles.add(norm_key(Path(e["orig_filename"]).stem))
            batch_shas.add(e["wav_sha256"])

    # Acquire 12 live music sessions
    prog["music"] = fetch_group(
        domain="music", sub_quota_name="live_music", target_n=12,
        out_dir=MUSIC_OUT, file_prefix="s96_music", queries=LIVE_MUSIC_QUERIES,
        hist=hist, existing=prog["music"], exclusion_log=prog["exclusion_log"],
        batch_ids=batch_ids, batch_creators=batch_creators, batch_tokens=batch_tokens,
        batch_titles=batch_titles, batch_shas=batch_shas, start_index=0,
    )
    PROGRESS_PATH.write_text(json.dumps(prog, indent=2, ensure_ascii=False), encoding="utf-8")

    # Acquire 6 natural field recordings
    prog["env_natural"] = fetch_group(
        domain="env", sub_quota_name="env_natural", target_n=6,
        out_dir=ENV_OUT, file_prefix="s96_env", queries=ENV_NATURAL_QUERIES,
        hist=hist, existing=prog["env_natural"], exclusion_log=prog["exclusion_log"],
        batch_ids=batch_ids, batch_creators=batch_creators, batch_tokens=batch_tokens,
        batch_titles=batch_titles, batch_shas=batch_shas, start_index=0,
        pages=(1, 2, 3, 4, 5, 6, 7, 8),
    )
    PROGRESS_PATH.write_text(json.dumps(prog, indent=2, ensure_ascii=False), encoding="utf-8")

    # Acquire 6 urban/human field recordings
    prog["env_urban"] = fetch_group(
        domain="env", sub_quota_name="env_urban", target_n=6,
        out_dir=ENV_OUT, file_prefix="s96_env", queries=ENV_URBAN_QUERIES,
        hist=hist, existing=prog["env_urban"], exclusion_log=prog["exclusion_log"],
        batch_ids=batch_ids, batch_creators=batch_creators, batch_tokens=batch_tokens,
        batch_titles=batch_titles, batch_shas=batch_shas, start_index=len(prog["env_natural"]),
        pages=(1, 2, 3, 4, 5, 6, 7, 8),
    )
    PROGRESS_PATH.write_text(json.dumps(prog, indent=2, ensure_ascii=False), encoding="utf-8")

    # Fallback strictly in locked order if one env sub-bucket came up short of 6
    env_all = prog["env_natural"] + prog["env_urban"]
    if len(env_all) < 12:
        need_more = 12 - len(env_all)
        print(f"[ENV FALLBACK] Have {len(prog['env_natural'])} natural + {len(prog['env_urban'])} urban; fetching {need_more} more from natural+urban fallback...", flush=True)
        extra = fetch_group(
            domain="env", sub_quota_name="env_fallback", target_n=need_more,
            out_dir=ENV_OUT, file_prefix="s96_env", queries=ENV_NATURAL_QUERIES + ENV_URBAN_QUERIES,
            hist=hist, existing=[], exclusion_log=prog["exclusion_log"],
            batch_ids=batch_ids, batch_creators=batch_creators, batch_tokens=batch_tokens,
            batch_titles=batch_titles, batch_shas=batch_shas, start_index=len(env_all),
            pages=(1, 2, 3, 4, 5, 6, 7, 8),
        )
        env_all = env_all + extra

    manifest_cand = {
        "manifest_version": "s96_real_continuous_candidates_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rules_lock_sha256": hashlib.sha256(RULES_LOCK_OUT.read_bytes()).hexdigest()[:16],
        "manual_audit_completed": False,
        "counts": {
            "music": len(prog["music"]),
            "env_natural": len(prog["env_natural"]),
            "env_urban": len(prog["env_urban"]),
            "env_total": len(env_all),
        },
        "music_sessions": prog["music"],
        "env_sessions": env_all,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    MANIFEST_CAND_OUT.write_text(json.dumps(manifest_cand, indent=2, ensure_ascii=False), encoding="utf-8")
    EXCLUSION_LOG_OUT.write_text(json.dumps({"total_excluded": len(prog["exclusion_log"]), "entries": prog["exclusion_log"]}, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\n[ACQUISITION COMPLETE] music={len(prog['music'])}/12, env={len(env_all)}/12 "
        f"(natural={len(prog['env_natural'])}, urban={len(prog['env_urban'])}) | excluded={len(prog['exclusion_log'])} | elapsed={manifest_cand['elapsed_sec']}s\n"
        f"Saved candidates -> {MANIFEST_CAND_OUT}\nSaved exclusion log -> {EXCLUSION_LOG_OUT}",
        flush=True,
    )
    assert len(prog["music"]) == 12 and len(env_all) == 12, f"Shortfall: music={len(prog['music'])}, env={len(env_all)}"


if __name__ == "__main__":
    main()
