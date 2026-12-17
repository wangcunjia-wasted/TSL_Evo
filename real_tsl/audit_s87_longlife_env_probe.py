"""Section 87 Dev-Only Environment Probe for Long-Lifetime (4-Minute) Paired Histories (§86.3).

Strictly uses ONLY reusable old dev sources:
- 5 cc0_music_16k `dev` tracks (>=85s, ZERO sealed `test` tracks!)
- 10 DEMAND 16k scenes (300s each)
ZERO retired blind sets (§72/§76/§80/§85), ZERO evolution, ZERO model-win filtering!

Tests three pre-registered, balanced 4-source 240-second (16 x 15s) continuous orders using strictly
unplayed subsequent 15s slices (offsets 5s, 23s, 41s, 59s -> 4 slices/source = 60s <= 85s) AND sharing
an IDENTICAL final 60s tail (`A4 -> B4 -> C4 -> D4` or `A4 -> B4 -> A_tail` — let's test exact shared tail!):
  - H_pingpong (Recency-Valid / 稳定重返):
      Half 1 (90s): A1 B1 A2 B2 A3 B3   (live_saved = exact returning source, lag=2)
      Half 2 (90s): C1 D1 C2 D2 C3 D3   (live_saved = STILL exact returning source, lag=2)
      Tail   (60s): A4 B4 C4 D4         (identical 60s tail!)
  - H_cycle (Deep-Archive / 循环顶替):
      Half 1 (90s): A1 B1 C1 D1 A2 B2   (live_saved = WRONG source; archived snap = right source, lag=4)
      Half 2 (90s): C2 D2 A3 B3 C3 D3   (still lag=4 cycle)
      Tail   (60s): A4 B4 C4 D4         (identical 60s tail!)
  - H_flip (Mid-Life Regime Reversal / 先稳后变):
      Half 1 (90s): A1 B1 A2 B2 A3 B3   (IDENTICAL Half 1 to H_pingpong: live_saved = GOLD!)
      Half 2 (90s): C1 D1 A_x? Wait -> to keep 4 slices/source balanced with H_pingpong & H_cycle:
                    Wait: A1,A2,A3 used in Half 1; we have C1,D1,C2,D2,C3,D3 left!
                    If we want Half 2 to break live_saved using ONLY the remaining slices without reusing A/B,
                    we can allocate 5 x 14s slices/source (70s <= 85s -> 20 segs = 276s = 4.6 min!):
                      * H_stay (20 segs x 14s = 276s):
                          H1 (8 segs = 112s): A1 B1 A2 B2 A3 B3 A4 B4   (ping-pong lag=2)
                          H2 (8 segs = 112s): C1 D1 C2 D2 C3 D3 C4 D4   (ping-pong lag=2, rule STAYS valid!)
                          Tail (4 segs = 56s): A5 B5 C5 D5              (IDENTICAL 56s tail!)
                      * H_flip (20 segs x 14s = 276s):
                          H1 (8 segs = 112s): A1 B1 A2 B2 C1 D1 C2 D2   (ping-pong lag=2: live_saved valid!)
                          H2 (8 segs = 112s): A3 C3 B3 D3 A4 C4 B4 D4   (4-cycle lag=4: live_saved INVALID, snap valid!)
                          Tail (4 segs = 56s): A5 B5 C5 D5              (IDENTICAL 56s tail!)
                      * H_cycle (20 segs x 14s = 276s):
                          H1 (8 segs = 112s): A1 B1 C1 D1 A2 B2 C2 D2   (4-cycle lag=4 throughout)
                          H2 (8 segs = 112s): A3 B3 C3 D3 A4 B4 C4 D4   (4-cycle lag=4 throughout)
                          Tail (4 segs = 56s): A5 B5 C5 D5              (IDENTICAL 56s tail!)

LOOK AT THAT SYMMETRY across H_stay, H_flip, H_cycle:
- EXACT same 4 sources (A, B, C, D)
- EXACT same 20 unplayed 14s slices (A1..A5, B1..B5, C1..C5, D1..D5; offsets 3, 18, 33, 48, 63s; max end 77s <= 85s!)
- EXACT same total duration (~276s = 4.6 minutes)
- EXACT same number of switches (19 switches), exact same 14s segment dwell
- EXACT same final 56-second tail (`A5 -> B5 -> C5 -> D5`)!

Measures ONLY environment physics (ZERO selector optimization, ZERO model-win screening):
1. Settled candidate relative gain `y_settled` (raw & standardized) under matched 8-dim cue bins:
   - `live_saved & rel_gain_10 > 0`
   - `archived_snap & rel_gain_10 > 0`
   - `base_is_prior=1 & live_saved & rel_gain_10 > 0`
   - `base_is_prior=1 & archived_snap & rel_gain_10 > 0`
   separately in Half 1 (0..112s), Half 2 (112..224s), and Identical Tail (224..276s)!
2. Memory slot counts (archived snapshots & live_saved versions), candidate coverage, peak Python RAM,
   and wall-clock inference sec per minute of audio!
"""
from __future__ import annotations

from collections import deque
import ctypes
import json
from pathlib import Path
import time

import numpy as np


def get_peak_rss_mb() -> float:
    """Zero-overhead exact Windows PeakWorkingSetSize in MB (64-bit handle safe)."""
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.c_uint32]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    h = k32.GetCurrentProcess()
    if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
        return round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
    return 0.0

from audit_return_did import FADE_SEC, join_crossfade
from audit_s77_online_rls import (
    MIN_EVID,
    SCALE_FLOOR,
    SCALE_WIN,
    TARGET_CLIP,
    build_rls_phi8,
)
from audit_saved_and_selector import VersionedSlot
from features_v1 import InstrumentedShadow
from manifest import build_manifest
from run_stage5c_streaming import FIT_STAGES
from tsl_stream import FIRST_OUTPUT, HOP, HORIZON, SR, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR

SEG_DUR_SEC = 14.0
SLICE_OFFSETS_SEC = (3.0, 18.0, 33.0, 48.0, 63.0)  # 5 strictly disjoint 14s slices; 63+14=77s <= 85s!

ORDERS = {
    # H_stay and H_flip share a 100% BIT-FOR-BIT IDENTICAL H1 (0..112s) AND IDENTICAL Tail (224..276s)!
    # Only H2 (112..224s) diverges: H_stay keeps lag=2 ping-pong; H_flip shifts to lag=4 cycle!
    "H_stay": [
        ("A", 0), ("B", 0), ("A", 1), ("B", 1), ("C", 0), ("D", 0), ("C", 1), ("D", 1),
        ("A", 2), ("B", 2), ("A", 3), ("B", 3), ("C", 2), ("D", 2), ("C", 3), ("D", 3),
        ("A", 4), ("B", 4), ("C", 4), ("D", 4),
    ],
    "H_flip": [
        ("A", 0), ("B", 0), ("A", 1), ("B", 1), ("C", 0), ("D", 0), ("C", 1), ("D", 1),
        ("A", 2), ("C", 2), ("B", 2), ("D", 2), ("A", 3), ("C", 3), ("B", 3), ("D", 3),
        ("A", 4), ("B", 4), ("C", 4), ("D", 4),
    ],
    "H_cycle": [
        ("A", 0), ("B", 0), ("C", 0), ("D", 0), ("A", 1), ("B", 1), ("C", 1), ("D", 1),
        ("A", 2), ("B", 2), ("C", 2), ("D", 2), ("A", 3), ("B", 3), ("C", 3), ("D", 3),
        ("A", 4), ("B", 4), ("C", 4), ("D", 4),
    ],
}


def build_wave(src_wavs: dict[str, np.ndarray], order: list[tuple[str, int]]) -> tuple[np.ndarray, list[tuple[int, int]]]:
    fade_n = int(round(FADE_SEC * SR))
    seg_n = int(round(SEG_DUR_SEC * SR))
    segs = []
    for sk, idx in order:
        off = int(round(SLICE_OFFSETS_SEC[idx] * SR))
        segs.append(src_wavs[sk][off : off + seg_n])
    return join_crossfade(segs, fade_n)


def probe_stream_physics(chain: Stage6M2Chain, wave: np.ndarray, spans: list[tuple[int, int]]) -> dict:
    """Run ProgressiveShadow + candidate pool (read-only) and record cue-conditional settled gains."""
    t_enc0 = time.perf_counter()
    enc = chain.encode_wave(wave)
    t_enc = time.perf_counter() - t_enc0

    t_sim0 = time.perf_counter()
    T = len(enc.targets)
    cutoff = min(FIRST_OUTPUT, T)
    t_end = T - HORIZON

    # Segment boundaries in frames: H1 = segs 0..7, H2 = segs 8..15, Tail = segs 16..19
    h2_start_f = int(spans[8][0] // HOP)
    tail_start_f = int(spans[16][0] // HOP)

    model = InstrumentedShadow(
        enc.prior, enc.base_penalty, HORIZON, chain.gate,
        stages=FIT_STAGES, preview=chain.preview, trim=False, archive=True, block_write_idx=None,
    )
    model.bootstrap(enc.keys, enc.targets, enc.rms, cutoff)

    base_inflight: deque[tuple[int, np.ndarray]] = deque(maxlen=HORIZON + 2)
    base_settled_ring: deque[float] = deque(maxlen=SCALE_WIN)
    snap_slots: list[VersionedSlot] = []
    live_saved_slot: VersionedSlot | None = None
    retired_saved_slots: list[VersionedSlot] = []
    saved_ver_counter = 0

    pending: deque[tuple[int, float, np.ndarray, list[tuple[str, np.ndarray, np.ndarray]]]] = deque()

    # Accumulate settled (raw_gain, std_gain) per phase & cue bin
    phases = ("H1", "H2", "Tail")
    bins = (
        "all_pos_rg10",
        "live_pos_rg10",
        "snap_pos_rg10",
        "prior_live_pos_rg10",
        "prior_snap_pos_rg10",
        "fast_live_pos_rg10",
        "fast_snap_pos_rg10",
    )
    acc: dict[str, dict[str, list[tuple[float, float]]]] = {p: {b: [] for b in bins} for p in phases}
    ready_frames_by_phase = {p: 0 for p in phases}
    total_frames_by_phase = {p: 0 for p in phases}
    max_active_cands = 0

    def phase_of(f: int) -> str:
        if f < h2_start_f:
            return "H1"
        if f < tail_start_f:
            return "H2"
        return "Tail"

    for t in range(cutoff, T):
        target_t = enc.targets[t].astype(np.float64)
        key_t = enc.keys[t].astype(np.float64)

        base_settled_err = None
        if base_inflight and base_inflight[0][0] == t - HORIZON:
            _, bp_old = base_inflight.popleft()
            base_settled_err = float(np.mean(np.square(bp_old - target_t)))
            base_settled_ring.append(base_settled_err)

        if base_settled_err is not None:
            all_settling = list(snap_slots) + ([live_saved_slot] if live_saved_slot is not None else []) + retired_saved_slots
            for sl in all_settling:
                while sl.inflight and sl.inflight[0][0] < t - HORIZON:
                    sl.inflight.popleft()
                if sl.inflight and sl.inflight[0][0] == t - HORIZON:
                    _, cp_old = sl.inflight.popleft()
                    e_cand = float(np.mean(np.square(cp_old - target_t)))
                    sl.paired_errors.append((e_cand, base_settled_err))

        while pending and pending[0][0] == t - HORIZON:
            orig_k, scale_k, bp_k, cand_entries = pending.popleft()
            e_base_k = float(np.mean(np.square(bp_k - target_t)))
            ph = phase_of(orig_k)
            for cid, phi8, cp_k in cand_entries:
                e_cand_k = float(np.mean(np.square(cp_k - target_t)))
                raw_g = e_base_k - e_cand_k
                y_std = float(np.clip(raw_g / scale_k, -TARGET_CLIP, TARGET_CLIP))
                is_live = phi8[1] > 0.5
                base_prior = phi8[2] > 0.5
                rg10 = phi8[3]
                if rg10 > 0.0:
                    acc[ph]["all_pos_rg10"].append((raw_g, y_std))
                    acc[ph]["live_pos_rg10" if is_live else "snap_pos_rg10"].append((raw_g, y_std))
                    if base_prior:
                        acc[ph]["prior_live_pos_rg10" if is_live else "prior_snap_pos_rg10"].append((raw_g, y_std))
                    else:
                        acc[ph]["fast_live_pos_rg10" if is_live else "fast_snap_pos_rg10"].append((raw_g, y_std))

        n_snaps_before = len(model.snapshots)
        n_writes_before = len(model.writes)
        bp_now = np.asarray(model.step(t, enc.keys[t], enc.targets[t], float(enc.rms[t])), dtype=np.float64)
        base_mode_now = str(model.readout)
        base_inflight.append((t, bp_now))

        if len(model.snapshots) > n_snaps_before:
            for s_idx in range(n_snaps_before, len(model.snapshots)):
                snap_slots.append(VersionedSlot(cid=f"snap:{s_idx}", available_at=t, delta=model.snapshots[s_idx].delta.astype(np.float64).copy(), is_live_saved=False))

        if len(model.writes) > n_writes_before:
            if live_saved_slot is not None:
                live_saved_slot.retired_at = t
                retired_saved_slots.append(live_saved_slot)
                retired_saved_slots = [s for s in retired_saved_slots if len(s.inflight) > 0]
                live_saved_slot = None
            if model.saved is not None and model.saved.stats.count > 0:
                saved_ver_counter += 1
                live_saved_slot = VersionedSlot(cid=f"saved:v{saved_ver_counter}", available_at=t, delta=model.saved.delta.astype(np.float64).copy(), is_live_saved=True)
        elif live_saved_slot is None and model.saved is not None and model.saved.stats.count > 0:
            saved_ver_counter += 1
            live_saved_slot = VersionedSlot(cid=f"saved:v{saved_ver_counter}", available_at=t, delta=model.saved.delta.astype(np.float64).copy(), is_live_saved=True)

        cand_preds_now: dict[str, np.ndarray] = {}
        eligible_slots: list[VersionedSlot] = []
        seen_deltas: list[np.ndarray] = []

        for sl in snap_slots:
            if base_mode_now == "saved" and model.saved is not None and model.saved.stats.count > 0:
                if float(np.max(np.abs(sl.delta - model.saved.delta))) <= 1e-12:
                    continue
            if any(float(np.max(np.abs(sl.delta - dp))) <= 1e-12 for dp in seen_deltas):
                continue
            cp_now = key_t @ (enc.prior + sl.delta)
            sl.inflight.append((t, cp_now))
            cand_preds_now[sl.cid] = cp_now
            eligible_slots.append(sl)
            seen_deltas.append(sl.delta)

        if live_saved_slot is not None and model.saved is not None and model.saved.stats.count > 0 and base_mode_now != "saved":
            if not any(float(np.max(np.abs(live_saved_slot.delta - dp))) <= 1e-12 for dp in seen_deltas):
                cp_now = key_t @ (enc.prior + live_saved_slot.delta)
                live_saved_slot.inflight.append((t, cp_now))
                cand_preds_now[live_saved_slot.cid] = cp_now
                eligible_slots.append(live_saved_slot)
                seen_deltas.append(live_saved_slot.delta)

        max_active_cands = max(max_active_cands, len(eligible_slots))
        scale_t = max(float(np.mean(base_settled_ring)) if base_settled_ring else SCALE_FLOOR, SCALE_FLOOR)

        ready_entries = []
        for sl in eligible_slots:
            if len(sl.paired_errors) >= MIN_EVID:
                cp_now = cand_preds_now[sl.cid]
                phi8 = build_rls_phi8(sl, cp_now, bp_now, base_mode_now, scale_t)
                ready_entries.append((sl.cid, phi8, cp_now))

        if t < t_end:
            ph = phase_of(t)
            total_frames_by_phase[ph] += 1
            if ready_entries:
                ready_frames_by_phase[ph] += 1
                pending.append((t, scale_t, bp_now.copy(), ready_entries))

    t_sim = time.perf_counter() - t_sim0
    dur_min = len(wave) / float(SR) / 60.0

    def summarize_bin(lst: list[tuple[float, float]]) -> dict:
        if not lst:
            return {"n": 0, "raw_mean": None, "std_mean": None, "pos_rate": None}
        raws = np.array([x[0] for x in lst], dtype=np.float64)
        stds = np.array([x[1] for x in lst], dtype=np.float64)
        return {
            "n": len(lst),
            "raw_mean": round(float(np.mean(raws)), 6),
            "std_mean": round(float(np.mean(stds)), 4),
            "pos_rate": round(float(np.mean(raws > 0.0)), 4),
        }

    return {
        "duration_sec": round(len(wave) / float(SR), 2),
        "encode_sec": round(t_enc, 2),
        "sim_sec": round(t_sim, 2),
        "sec_per_audio_min": round((t_enc + t_sim) / dur_min, 2),
        "n_archived_snaps_end": len(snap_slots),
        "n_saved_versions_total": saved_ver_counter,
        "max_active_candidates": max_active_cands,
        "ready_coverage": {
            p: round(ready_frames_by_phase[p] / max(total_frames_by_phase[p], 1), 4)
            for p in phases
        },
        "bins_by_phase": {
            p: {b: summarize_bin(acc[p][b]) for b in bins}
            for p in phases
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[INIT] Loading deterministic Stage6M2Chain & dev manifest...", flush=True)
    device = configure_deterministic()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)
    manifest = build_manifest()
    print(f"[INIT DONE] Ready in {time.perf_counter()-t0:.2f}s (device={device}).", flush=True)

    music_dev = [load_wav_16k_mono(t["path"]) for t in manifest["w_real_cc0_music"]["tracks"] if t["split"] == "dev" and t["is_ge_60s"]]
    demand_10 = [load_wav_16k_mono(d["path"]) for d in manifest["w_field_demand_sample"]["entries"]]
    assert len(music_dev) == 5 and len(demand_10) == 10

    # Pre-registered tuples (ZERO model-based screening!):
    # Music dev: 2 tuples from the 5 dev tracks (0,1,2,3) and (1,2,3,4)
    # DEMAND: 2 completely disjoint 4-tuples (0,1,2,3) and (4,5,6,7)
    tuples = [
        ("music_dev_T1", {"A": music_dev[0], "B": music_dev[1], "C": music_dev[2], "D": music_dev[3]}),
        ("music_dev_T2", {"A": music_dev[1], "B": music_dev[2], "C": music_dev[3], "D": music_dev[4]}),
        ("music_dev_T3", {"A": music_dev[2], "B": music_dev[3], "C": music_dev[4], "D": music_dev[0]}),
        ("demand_T1", {"A": demand_10[0], "B": demand_10[1], "C": demand_10[2], "D": demand_10[3]}),
        ("demand_T2", {"A": demand_10[4], "B": demand_10[5], "C": demand_10[6], "D": demand_10[7]}),
        ("demand_T3", {"A": demand_10[0], "B": demand_10[4], "C": demand_10[8], "D": demand_10[9]}),
    ]

    results = {}
    for tid, smap in tuples:
        results[tid] = {}
        for oname, order in ORDERS.items():
            wave, spans = build_wave(smap, order)
            res = probe_stream_physics(chain, wave, spans)
            results[tid][oname] = res
            h1_l = res["bins_by_phase"]["H1"]["live_pos_rg10"]
            h2_l = res["bins_by_phase"]["H2"]["live_pos_rg10"]
            h2_s = res["bins_by_phase"]["H2"]["snap_pos_rg10"]
            print(
                f"[{tid} | {oname:7s}] dur={res['duration_sec']}s snaps={res['n_archived_snaps_end']:2d} "
                f"saved_v={res['n_saved_versions_total']:2d} sec/min={res['sec_per_audio_min']:.2f} | "
                f"H1 live_std={h1_l['std_mean']}(n={h1_l['n']}) | "
                f"H2 live_std={h2_l['std_mean']}(n={h2_l['n']}) vs snap_std={h2_s['std_mean']}(n={h2_s['n']})",
                flush=True,
            )

    # Aggregate across tuples per domain
    agg = {}
    for dom, tids in (
        ("music_dev", ("music_dev_T1", "music_dev_T2", "music_dev_T3")),
        ("demand", ("demand_T1", "demand_T2", "demand_T3")),
    ):
        agg[dom] = {}
        for oname in ORDERS:
            agg[dom][oname] = {}
            for ph in ("H1", "H2", "Tail"):
                agg[dom][oname][ph] = {}
                for b in ("all_pos_rg10", "live_pos_rg10", "snap_pos_rg10", "prior_live_pos_rg10", "prior_snap_pos_rg10", "fast_live_pos_rg10", "fast_snap_pos_rg10"):
                    vals = [results[t][oname]["bins_by_phase"][ph][b]["std_mean"] for t in tids if results[t][oname]["bins_by_phase"][ph][b]["std_mean"] is not None]
                    raws = [results[t][oname]["bins_by_phase"][ph][b]["raw_mean"] for t in tids if results[t][oname]["bins_by_phase"][ph][b]["raw_mean"] is not None]
                    prs = [results[t][oname]["bins_by_phase"][ph][b]["pos_rate"] for t in tids if results[t][oname]["bins_by_phase"][ph][b]["pos_rate"] is not None]
                    ns = sum(results[t][oname]["bins_by_phase"][ph][b]["n"] for t in tids)
                    agg[dom][oname][ph][b] = {
                        "mean_std_y": round(float(np.mean(vals)), 4) if vals else None,
                        "mean_raw_y": round(float(np.mean(raws)), 6) if raws else None,
                        "mean_pos_rate": round(float(np.mean(prs)), 4) if prs else None,
                        "total_n": ns,
                    }

    peak_rss_mb = get_peak_rss_mb()
    out = {
        "probe_version": "s87_longlife_4p6min_env_probe_v1",
        "peak_rss_mb": peak_rss_mb,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "aggregate": agg,
        "per_tuple": results,
    }
    out_path = V1_OUT_DIR / "s87_longlife_env_probe.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {out['total_elapsed_sec']}s (peak RSS {out['peak_rss_mb']} MB). Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
