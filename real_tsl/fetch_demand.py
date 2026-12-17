"""Download a small curated DEMAND 16 kHz field-audio sample (1 channel per independent scene).

Stores extracted ch01.wav files and provenance metadata strictly under TSL_Evo/real_tsl/data/demand_16k/.
"""

import hashlib
import json
from pathlib import Path
import urllib.request
import wave
import zipfile


OUT_DIR = Path(__file__).resolve().parent / "data" / "demand_16k"
RECORD_URL = "https://zenodo.org/api/records/1227121"
SCENES = (
    ("NFIELD", "nature", "Sports field / open natural field ambience"),
    ("NPARK", "nature", "City park (nature + distant urban ambience)"),
    ("NRIVER", "nature", "Creek/river running water (continuous natural water flow)"),
    ("PCAFETER", "public", "Busy office cafeteria (indoor public ambience)"),
    ("PSTATION", "public", "Main transit station (public hall ambience)"),
    ("SPSQUARE", "street", "Public town square (pedestrians, voices, urban ambience)"),
    ("STRAFFIC", "street", "Busy street traffic (real urban vehicle flow)"),
    ("TBUS", "transport", "Public transit bus interior"),
    ("TCAR", "transport", "Private passenger vehicle cabin"),
    ("TMETRO", "transport", "Subway / metro train interior"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wav_info(path: Path) -> dict:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        nframes = w.getnframes()
    return {
        "sample_rate": sr,
        "channels": ch,
        "sampwidth_bytes": sw,
        "frames": nframes,
        "duration_sec": round(nframes / float(sr), 4),
    }


def download_file(url: str, dst: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "TSL_Evo-Audit/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dst.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
        print(f"  downloaded {dst.name}: {done / 1e6:.1f} MB (expected {total / 1e6:.1f} MB)", flush=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    record = json.loads(urllib.request.urlopen(RECORD_URL, timeout=30).read().decode("utf-8"))
    by_key = {f["key"]: f for f in record["files"]}
    entries = []

    for code, category, desc in SCENES:
        zip_name = f"{code}_16k.zip"
        wav_dst = OUT_DIR / f"demand_{code.lower()}_ch01.wav"
        zip_tmp = OUT_DIR / f".tmp_{zip_name}"
        meta_entry = by_key[zip_name]

        if not wav_dst.is_file():
            print(f"[{code}] fetching {zip_name} ({meta_entry['size'] / 1e6:.1f} MB)...", flush=True)
            download_file(meta_entry["links"]["self"], zip_tmp)
            try:
                with zipfile.ZipFile(zip_tmp, "r") as zf:
                    ch01_members = [n for n in zf.namelist() if n.lower().endswith("ch01.wav")]
                    if len(ch01_members) != 1:
                        raise RuntimeError(f"Expected 1 ch01.wav in {zip_name}, got {ch01_members}")
                    member = ch01_members[0]
                    with zf.open(member, "r") as src, wav_dst.open("wb") as dst:
                        dst.write(src.read())
                    print(f"  extracted {member} -> {wav_dst.name}", flush=True)
            finally:
                if zip_tmp.exists():
                    zip_tmp.unlink()
        else:
            print(f"[{code}] already present: {wav_dst.name}", flush=True)

        info = wav_info(wav_dst)
        entries.append({
            "source": "DEMAND",
            "zenodo_record": "1227121",
            "license": "CC-BY-SA-3.0",
            "scene_code": code,
            "source_id": f"demand:{code}",
            "category": category,
            "description": desc,
            "channel_used": "ch01",
            "split": "field_dev_sample",
            "m2_pretrain_exposure": "unseen_verified_not_in_manifest_v2",
            "zip_checksum": meta_entry.get("checksum", ""),
            "wav_sha256": sha256_file(wav_dst),
            "path": str(wav_dst),
            **info,
        })

    out_manifest = OUT_DIR / "demand_sample_manifest.json"
    out_manifest.write_text(json.dumps({
        "dataset": "DEMAND (Diverse Environments Multichannel Acoustic Noise Database)",
        "zenodo_url": "https://zenodo.org/records/1227121",
        "license": "CC-BY-SA-3.0",
        "policy": "Exactly 1 channel (ch01) per independent array recording so each scene = 1 independent source.",
        "entries": entries,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_manifest} with {len(entries)} independent field sources.", flush=True)


if __name__ == "__main__":
    main()
