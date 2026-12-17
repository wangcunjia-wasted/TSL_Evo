"""Section 87 Dev-Only Regime Physics Probe v2: Testing which natural-audio H2 regimes genuinely
invert or collapse cue-conditional settled candidate gain (y_settled | rel_gain_10 > 0) in BOTH
Music (cc0_music dev) and Soundscape (DEMAND), while keeping H1 (0..112s) and Tail (224..276s)
100% BIT-FOR-BIT IDENTICAL across paired histories!

Tests 3 candidate H2 regimes against the already-probed H_stay baseline:
1. H_bait_1p2s   : Matched 14s block structure (1.2s false-return echo of seen source -> 12.8s other source)
2. H_turb_1p2s   : Rapid turbulent non-stationary switching (1.2s bursts cycling A/B/C/D across all of H2)
3. H_morph_3p5s  : Continuous slow crossfade drift (3.5s overlapping morphs across A/B/C/D in H2)

Strictly uses ONLY reusable old dev sources (5 cc0_music dev + 10 DEMAND). ZERO blind/sealed data,
ZERO selector training, ZERO model-win screening!
"""
from __future__ import annotations

import json
import time
import numpy as np

from audit_return_did import FADE_SEC, join_crossfade
from audit_s87_longlife_env_probe import (
    ORDERS,
    SEG_DUR_SEC,
    SLICE_OFFSETS_SEC,
    build_wave,
    get_peak_rss_mb,
    probe_stream_physics,
)
from manifest import build_manifest
from tsl_stream import SR, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR


def build_h1_and_tail(src_wavs: dict[str, np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    seg_n = int(round(SEG_DUR_SEC * SR))
    h1_ord = ORDERS["H_stay"][:8]
    tail_ord = ORDERS["H_stay"][16:]
    h1_segs = [src_wavs[sk][int(round(SLICE_OFFSETS_SEC[idx] * SR)) : int(round(SLICE_OFFSETS_SEC[idx] * SR)) + seg_n] for sk, idx in h1_ord]
    tail_segs = [src_wavs[sk][int(round(SLICE_OFFSETS_SEC[idx] * SR)) : int(round(SLICE_OFFSETS_SEC[idx] * SR)) + seg_n] for sk, idx in tail_ord]
    return h1_segs, tail_segs


def make_h2_wave(src_wavs: dict[str, np.ndarray], mode: str) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Build full 276s wave with IDENTICAL H1 (8 x 14s) and IDENTICAL Tail (4 x 14s), varying ONLY H2 (~112s)
    using strictly the unplayed H2 slice budget of each source (offsets 33s..61s = 28s per source)."""
    fade_n = int(round(FADE_SEC * SR))
    h1_segs, tail_segs = build_h1_and_tail(src_wavs)
    h1_wave, _ = join_crossfade(h1_segs, fade_n)
    tail_wave, _ = join_crossfade(tail_segs, fade_n)

    # Unplayed H2 pool per source: [33.0s .. 61.0s] = 28.0s each (strictly disjoint from H1 [3..32s] & Tail [63..77s]!)
    h2_pool = {k: src_wavs[k][int(round(33.0 * SR)) : int(round(61.0 * SR))] for k in ("A", "B", "C", "D")}
    cursors = {k: 0 for k in ("A", "B", "C", "D")}

    def take(k: str, dur_sec: float) -> np.ndarray:
        n = int(round(dur_sec * SR))
        c = cursors[k]
        if c + n > len(h2_pool[k]):
            c = 0
        seg = h2_pool[k][c : c + n]
        cursors[k] = c + n
        return seg

    if mode == "H_bait_1p2s":
        # 8 blocks of ~14s: each starts with 1.2s false-return echo of seen source then cuts to 12.8s different source
        h2_segs = []
        bait_pairs = [("A", "C"), ("B", "D"), ("A", "D"), ("B", "C"), ("C", "A"), ("D", "B"), ("C", "B"), ("D", "A")]
        for echo_s, main_s in bait_pairs:
            h2_segs.append(take(echo_s, 1.2))
            h2_segs.append(take(main_s, 12.8))
        h2_wave, _ = join_crossfade(h2_segs, fade_n)
    elif mode == "H_turb_1p2s":
        # Continuous turbulent rapid switching: 88 x 1.28s segments cycling A, C, B, D (~112s total)
        h2_segs = []
        cyc = ("A", "C", "B", "D")
        for i in range(88):
            h2_segs.append(take(cyc[i % 4], 1.45))
        h2_wave, _ = join_crossfade(h2_segs, fade_n)
    elif mode == "H_morph_3p5s":
        # Continuous slow crossfade drift: 3.5s cosine crossfade across 32 x 7.0s segments (~112s net)
        h2_segs = []
        cyc = ("A", "C", "B", "D")
        for i in range(32):
            h2_segs.append(take(cyc[i % 4], 7.0))
        h2_wave, _ = join_crossfade(h2_segs, int(round(3.5 * SR)))
    else:
        raise ValueError(mode)

    # Stitch H1 + H2 + Tail with exact standard 0.2s crossfade; build synthetic spans matching probe_stream_physics indices [8] and [16]
    full_wave, top_spans = join_crossfade([h1_wave, h2_wave, tail_wave], fade_n)
    spans_20 = [(0, 0)] * 20
    spans_20[8] = top_spans[1]
    spans_20[16] = top_spans[2]
    return full_wave, spans_20


def main() -> None:
    t0 = time.perf_counter()
    device = configure_deterministic()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)
    manifest = build_manifest()

    music_dev = [load_wav_16k_mono(t["path"]) for t in manifest["w_real_cc0_music"]["tracks"] if t["split"] == "dev" and t["is_ge_60s"]]
    demand_10 = [load_wav_16k_mono(d["path"]) for d in manifest["w_field_demand_sample"]["entries"]]

    tuples = [
        ("music_dev_T1", {"A": music_dev[0], "B": music_dev[1], "C": music_dev[2], "D": music_dev[3]}),
        ("music_dev_T2", {"A": music_dev[1], "B": music_dev[2], "C": music_dev[3], "D": music_dev[4]}),
        ("music_dev_T3", {"A": music_dev[2], "B": music_dev[3], "C": music_dev[4], "D": music_dev[0]}),
        ("demand_T1", {"A": demand_10[0], "B": demand_10[1], "C": demand_10[2], "D": demand_10[3]}),
        ("demand_T2", {"A": demand_10[4], "B": demand_10[5], "C": demand_10[6], "D": demand_10[7]}),
        ("demand_T3", {"A": demand_10[0], "B": demand_10[4], "C": demand_10[8], "D": demand_10[9]}),
    ]

    modes = ("H_bait_1p2s", "H_turb_1p2s", "H_morph_3p5s")
    results = {}
    for tid, smap in tuples:
        results[tid] = {}
        for mode in modes:
            wave, spans = make_h2_wave(smap, mode)
            res = probe_stream_physics(chain, wave, spans)
            results[tid][mode] = res
            h2a = res["bins_by_phase"]["H2"]["all_pos_rg10"]
            h2pl = res["bins_by_phase"]["H2"]["prior_live_pos_rg10"]
            h2ps = res["bins_by_phase"]["H2"]["prior_snap_pos_rg10"]
            print(
                f"[{tid:12s} | {mode:12s}] dur={res['duration_sec']}s snaps={res['n_archived_snaps_end']:2d} "
                f"sec/min={res['sec_per_audio_min']:.2f} | H2 all={h2a['std_mean']}(n={h2a['n']}) "
                f"| prior_live={h2pl['std_mean']}(n={h2pl['n']}) | prior_snap={h2ps['std_mean']}(n={h2ps['n']})",
                flush=True,
            )

    agg = {}
    for dom, tids in (
        ("music_dev", ("music_dev_T1", "music_dev_T2", "music_dev_T3")),
        ("demand", ("demand_T1", "demand_T2", "demand_T3")),
    ):
        agg[dom] = {}
        for mode in modes:
            agg[dom][mode] = {}
            for ph in ("H1", "H2", "Tail"):
                agg[dom][mode][ph] = {}
                for b in ("all_pos_rg10", "live_pos_rg10", "snap_pos_rg10", "prior_live_pos_rg10", "prior_snap_pos_rg10"):
                    vals = [results[t][mode]["bins_by_phase"][ph][b]["std_mean"] for t in tids if results[t][mode]["bins_by_phase"][ph][b]["std_mean"] is not None]
                    prs = [results[t][mode]["bins_by_phase"][ph][b]["pos_rate"] for t in tids if results[t][mode]["bins_by_phase"][ph][b]["pos_rate"] is not None]
                    ns = sum(results[t][mode]["bins_by_phase"][ph][b]["n"] for t in tids)
                    agg[dom][mode][ph][b] = {
                        "mean_std_y": round(float(np.mean(vals)), 4) if vals else None,
                        "mean_pos_rate": round(float(np.mean(prs)), 4) if prs else None,
                        "total_n": ns,
                    }

    out = {
        "probe_version": "s87_longlife_regime_probe_v2",
        "peak_rss_mb": get_peak_rss_mb(),
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "aggregate": agg,
        "per_tuple": results,
    }
    out_path = V1_OUT_DIR / "s87_longlife_regime_probe_v2.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {out['total_elapsed_sec']}s (peak RSS {out['peak_rss_mb']} MB). Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
