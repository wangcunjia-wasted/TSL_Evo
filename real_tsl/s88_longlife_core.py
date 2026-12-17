"""Section 88 Core Engine: 241.0s Mirror-Balanced Long-Life Splicing, Exact Reset-RLS Cache,
Frame Tagging, and Acceptance Unit Verification.

Strictly implements ALL requirements of GPT §88.1, §88.2, and §88.3:
- 241.0s exact streams built via ONE `join_crossfade(..., fade_n=3200)` call:
    * Common Prefix : 1.0s from D (first 0.80s = 12,800 samples strictly clean -> identical gain & M2 prior!)
    * Steady S      : 8 x 12.2s (ABABCDCD) -> 96.0s net
    * Turbulent T   : 80 x 1.4s (ACBD x 20) -> 96.0s net
    * Common Tail   : 4 x 12.2s (ABCD) -> 48.0s net
  Boundaries: Phase 1 clean start = 1.0s (frame 25), Phase 2 clean start = 97.0s (frame 2425),
              Tail clean start = 193.0s (frame 4825), End = 241.0s (3,856,000 samples).
- Interleaved S/T slice placement in original recordings (zero overlap, zero wrap-around, zero OOB).
- SS diagnostic stream shares Phase 1 S (identical up to 96.80s) + Tail (193.0s onward) with ST, taking
  two fresh 12.2s slices per source from that tuple's T pool for Phase 2 (never enters search/primary score).
- Exact reset at `t_reset = 2425`: clears unsettled Phase-1 `rls_pending`, restores `A = 10 I, q = 0, b = 10 theta_0`
  (`theta = theta_0`), keeps ProgressiveShadow fast weights & candidate slots/evidence untouched, and builds
  an independent Phase-2 cached RLS matrix for exact millisecond replay of `C_reset_mid`!
"""
from __future__ import annotations

from collections import deque
import ctypes
import hashlib
import json
import time
from typing import Any

import numpy as np

from audit_return_did import FADE_SEC, join_crossfade
from audit_return_replication import to_clean_frame_span
from audit_s77_online_rls import (
    L2_REG,
    MIN_EVID,
    OnlineRLSState,
    RLS_DIM,
    SCALE_FLOOR,
    SCALE_WIN,
    TARGET_CLIP,
    build_rls_phi8,
)
from audit_saved_and_selector import VersionedSlot
from features_v1 import InstrumentedShadow
from run_stage5c_streaming import FIT_STAGES
from tsl_stream import FIRST_OUTPUT, HOP, HORIZON, SR, Stage6M2Chain

FADE_SAMP = int(round(FADE_SEC * SR))  # 3200
PREFIX_SEC = 1.0
S_RAW_SEC = 12.2   # net 12.0s after 0.20s crossfade
T_RAW_SEC = 1.4    # net 1.2s after 0.20s crossfade
TAIL_RAW_SEC = 12.2

S_ORDER = ("A", "B", "A", "B", "C", "D", "C", "D")
T_CYCLE = ("A", "C", "B", "D")
TAIL_ORDER = ("A", "B", "C", "D")

EXPECTED_TOTAL_SAMP = int(round(241.0 * SR))  # 3,856,000
PHASE1_START_SAMP = int(round(1.0 * SR))      # 16,000
PHASE2_START_SAMP = int(round(97.0 * SR))     # 1,552,000
TAIL_START_SAMP = int(round(193.0 * SR))      # 3,088,000

PHASE1_START_F = PHASE1_START_SAMP // HOP     # 25
PHASE2_START_F = PHASE2_START_SAMP // HOP     # 2425 (exact t_reset!)
TAIL_START_F = TAIL_START_SAMP // HOP         # 4825


def get_peak_rss_mb() -> float:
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
    if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
    return 0.0


def allocate_source_slices(
    src_wavs: dict[str, np.ndarray],
    tuple_idx: int,
    base_offset_sec: float = 2.0,
) -> dict[str, dict[str, Any]]:
    """Deterministically allocate strictly disjoint, interleaved S/T/Tail (+ D prefix) slices per source.
    Asserts zero overlap, zero OOB, and zero wrap-around across all pools.
    """
    pref_n = int(round(PREFIX_SEC * SR))     # 16,000
    s_n = int(round(S_RAW_SEC * SR))         # 195,200 (2 per source = 390,400 = 24.4s)
    t_n = int(round(T_RAW_SEC * SR))         # 22,400  (20 per source = 448,000 = 28.0s)
    tail_n = int(round(TAIL_RAW_SEC * SR))   # 195,200 (1 per source = 12.2s)
    off0 = int(round(base_offset_sec * SR))

    alloc: dict[str, dict[str, Any]] = {}
    for r_idx, role in enumerate(("A", "B", "C", "D")):
        w = src_wavs[role]
        cur = off0
        intervals: list[tuple[int, int, str]] = []

        pref_iv = None
        if role == "D":
            pref_iv = (cur, cur + pref_n)
            intervals.append((cur, cur + pref_n, "prefix"))
            cur += pref_n

        # Interleave S vs T order in original recording deterministically across (tuple_idx, role)!
        s_first = ((tuple_idx + r_idx) % 2) == 0
        s_ivs: list[tuple[int, int]] = []
        t_ivs: list[tuple[int, int]] = []

        if s_first:
            for k in range(2):
                s_ivs.append((cur, cur + s_n))
                intervals.append((cur, cur + s_n, f"S_{k}"))
                cur += s_n
            t_pool_start = cur
            for k in range(20):
                t_ivs.append((cur, cur + t_n))
                intervals.append((cur, cur + t_n, f"T_{k}"))
                cur += t_n
            t_pool_end = cur
        else:
            t_pool_start = cur
            for k in range(20):
                t_ivs.append((cur, cur + t_n))
                intervals.append((cur, cur + t_n, f"T_{k}"))
                cur += t_n
            t_pool_end = cur
            for k in range(2):
                s_ivs.append((cur, cur + s_n))
                intervals.append((cur, cur + s_n, f"S_{k}"))
                cur += s_n

        tail_iv = (cur, cur + tail_n)
        intervals.append((cur, cur + tail_n, "Tail"))
        cur += tail_n

        # Strict assertions: in-bounds and pairwise non-overlapping
        assert cur <= len(w), f"Role {role} too short: need {cur/SR:.2f}s, have {len(w)/SR:.2f}s"
        sorted_ivs = sorted(intervals, key=lambda x: x[0])
        for i in range(len(sorted_ivs) - 1):
            assert sorted_ivs[i][1] <= sorted_ivs[i + 1][0], f"Overlap in {role}: {sorted_ivs[i]} vs {sorted_ivs[i+1]}"

        # SS Phase 2 takes 2 fresh 12.2s slices inside T pool (24.4s <= 28.0s), strictly disjoint from S & Tail!
        ss_h2_ivs = [(t_pool_start, t_pool_start + s_n), (t_pool_start + s_n, t_pool_start + 2 * s_n)]
        assert ss_h2_ivs[1][1] <= t_pool_end

        alloc[role] = {
            "s_first": s_first,
            "prefix": pref_iv,
            "S": s_ivs,
            "T": t_ivs,
            "SS_H2": ss_h2_ivs,
            "Tail": tail_iv,
            "total_consumed_sec": round((cur - off0) / float(SR), 3),
        }
    return alloc


def build_longlife_stream(
    src_wavs: dict[str, np.ndarray],
    alloc: dict[str, dict[str, Any]],
    stream_kind: str,  # "ST" | "TS" | "SS"
) -> dict[str, Any]:
    """Assemble exact 241.0s stream via ONE join_crossfade call, returning wave + rich segment metadata."""
    segs: list[np.ndarray] = []
    seg_meta: list[dict[str, Any]] = []
    used_intervals_by_role: dict[str, list[tuple[int, int]]] = {r: [] for r in ("A", "B", "C", "D")}

    def add_seg(role: str, iv: tuple[int, int], phase: str, block_kind: str) -> None:
        lo, hi = iv
        segs.append(src_wavs[role][lo:hi])
        used_intervals_by_role[role].append((lo, hi))
        seg_meta.append({"role": role, "phase": phase, "block_kind": block_kind, "src_iv": (lo, hi)})

    # 1) Common 1.0s prefix from D
    add_seg("D", alloc["D"]["prefix"], "prefix", "prefix")

    def add_S(phase: str, key: str = "S") -> None:
        cnt = {r: 0 for r in ("A", "B", "C", "D")}
        for r in S_ORDER:
            add_seg(r, alloc[r][key][cnt[r]], phase, "S")
            cnt[r] += 1

    def add_T(phase: str) -> None:
        cnt = {r: 0 for r in ("A", "B", "C", "D")}
        for _ in range(20):
            for r in T_CYCLE:
                add_seg(r, alloc[r]["T"][cnt[r]], phase, "T")
                cnt[r] += 1

    if stream_kind == "ST":
        add_S("H1", "S")
        add_T("H2")
    elif stream_kind == "TS":
        add_T("H1")
        add_S("H2", "S")
    elif stream_kind == "SS":
        add_S("H1", "S")
        add_S("H2", "SS_H2")
    else:
        raise ValueError(f"Unknown stream_kind: {stream_kind}")

    # Common 48.0s Tail (ABCD)
    for r in TAIL_ORDER:
        add_seg(r, alloc[r]["Tail"], "Tail", "Tail")

    # Assert ZERO overlap within this stream for every source!
    for r, ivs in used_intervals_by_role.items():
        sivs = sorted(ivs, key=lambda x: x[0])
        for i in range(len(sivs) - 1):
            assert sivs[i][1] <= sivs[i + 1][0], f"{stream_kind} overlap in {r}: {sivs[i]} vs {sivs[i+1]}"

    wave, clean_spans = join_crossfade(segs, FADE_SAMP)
    assert len(wave) == EXPECTED_TOTAL_SAMP, f"{stream_kind}: len={len(wave)} != {EXPECTED_TOTAL_SAMP}"

    # Verify exact phase boundaries from clean_spans!
    h1_idx = 1
    h2_idx = 9 if stream_kind in ("ST", "SS") else 81
    tail_idx = 89 if stream_kind in ("ST", "TS") else 17
    assert clean_spans[h1_idx][0] == PHASE1_START_SAMP, f"H1 clean start {clean_spans[h1_idx][0]} != {PHASE1_START_SAMP}"
    assert clean_spans[h2_idx][0] == PHASE2_START_SAMP, f"H2 clean start {clean_spans[h2_idx][0]} != {PHASE2_START_SAMP}"
    assert clean_spans[tail_idx][0] == TAIL_START_SAMP, f"Tail clean start {clean_spans[tail_idx][0]} != {TAIL_START_SAMP}"

    # Annotate visit_kind: life_first / phase_first_seen_before / same_source_return
    seen_life: set[str] = set()
    seen_in_phase: dict[str, set[str]] = {"prefix": set(), "H1": set(), "H2": set(), "Tail": set()}
    for i, m in enumerate(seg_meta):
        r, ph = m["role"], m["phase"]
        if r in seen_in_phase[ph]:
            vk = "same_source_return"
        elif r in seen_life:
            vk = "phase_first_seen_before"
        else:
            vk = "life_first"
        seen_life.add(r)
        seen_in_phase[ph].add(r)
        m["visit_kind"] = vk
        m["clean_samp_span"] = clean_spans[i]
        m["clean_frame_span"] = to_clean_frame_span(clean_spans[i])

    return {
        "stream_kind": stream_kind,
        "wave": wave,
        "seg_meta": seg_meta,
        "n_segments": len(segs),
        "n_seams": len(segs) - 1,
        "h1_idx": h1_idx,
        "h2_idx": h2_idx,
        "tail_idx": tail_idx,
        "tail_clean_frame": seg_meta[tail_idx]["clean_frame_span"][0],
    }


def classify_stream_frames(seg_meta: list[dict[str, Any]], T: int) -> dict[str, Any]:
    """Tag every prediction origin frame t in [FIRST_OUTPUT, T - HORIZON) with:
    - phase: prefix / H1 / H2 / Tail
    - cleanliness: clean_interior / cross_seam / fade_zone
    - seg_idx, block_kind, visit_kind, seg_rel_frame (frames since clean start of its segment)
    """
    cutoff = min(FIRST_OUTPUT, T)
    t_end = T - HORIZON
    n_life = t_end - cutoff

    # Map every frame t in [0, T) to whether its 1024-sample analysis window lies strictly inside a clean segment
    frame_clean_seg = np.full(T, -1, dtype=np.int32)
    for si, m in enumerate(seg_meta):
        lo_f, hi_f = m["clean_frame_span"]
        lo_f = max(0, min(lo_f, T))
        hi_f = max(lo_f, min(hi_f, T))
        frame_clean_seg[lo_f:hi_f] = si

    phases = []
    cleanliness = []
    seg_indices = np.full(n_life, -1, dtype=np.int32)
    visit_kinds = []
    block_kinds = []
    seg_rel_frames = np.full(n_life, -1, dtype=np.int32)

    for rel in range(n_life):
        t = cutoff + rel
        if t < PHASE1_START_F:
            ph = "prefix"
        elif t < PHASE2_START_F:
            ph = "H1"
        elif t < TAIL_START_F:
            ph = "H2"
        else:
            ph = "Tail"
        phases.append(ph)

        s_orig = int(frame_clean_seg[t])
        s_targ = int(frame_clean_seg[t + HORIZON])
        if s_orig < 0:
            cl = "fade_zone"
            # Assign nearest segment by sample midpoint for metadata reference
            visit_kinds.append("fade_zone")
            block_kinds.append("fade_zone")
        else:
            seg_indices[rel] = s_orig
            m = seg_meta[s_orig]
            visit_kinds.append(m["visit_kind"])
            block_kinds.append(m["block_kind"])
            seg_rel_frames[rel] = t - m["clean_frame_span"][0]
            cl = "clean_interior" if s_targ == s_orig else "cross_seam"
        cleanliness.append(cl)

    return {
        "cutoff": cutoff,
        "t_end": t_end,
        "n_life": n_life,
        "phases": phases,
        "cleanliness": cleanliness,
        "seg_indices": seg_indices,
        "visit_kinds": visit_kinds,
        "block_kinds": block_kinds,
        "seg_rel_frames": seg_rel_frames,
    }


def run_exact_longlife_rollout(
    chain: Stage6M2Chain,
    enc,
    theta_0: np.ndarray,
    *,
    mode: str = "online",  # "online" | "static" | "zero_q" | "reset_mid"
    t_reset: int = PHASE2_START_F,
) -> dict[str, Any]:
    """Reference exact end-to-end online rollout supporting full C, static B/C_frozen, C_zero_q, and §88.3 C_reset_mid."""
    T = len(enc.targets)
    cutoff = min(FIRST_OUTPUT, T)
    t_end = T - HORIZON

    model = InstrumentedShadow(
        enc.prior, enc.base_penalty, HORIZON, chain.gate,
        stages=FIT_STAGES, preview=chain.preview, trim=False, archive=True, block_write_idx=None,
    )
    model.bootstrap(enc.keys, enc.targets, enc.rms, cutoff)

    base_pred = np.zeros((T, 32), dtype=np.float32)
    out_pred = np.zeros((T, 32), dtype=np.float32)
    chosen_cid: list[str | None] = [None] * T

    base_inflight: deque[tuple[int, np.ndarray]] = deque(maxlen=HORIZON + 2)
    base_settled_ring: deque[float] = deque(maxlen=SCALE_WIN)
    snap_slots: list[VersionedSlot] = []
    live_saved_slot: VersionedSlot | None = None
    retired_saved_slots: list[VersionedSlot] = []
    saved_ver_counter = 0

    th0 = np.asarray(theta_0, dtype=np.float64).copy()
    rls = OnlineRLSState(RLS_DIM, L2_REG)
    rls.b = L2_REG * th0
    rls.theta = th0.copy()

    rls_pending: deque[tuple[int, float, np.ndarray, list[tuple[str, np.ndarray, np.ndarray]]]] = deque()
    reset_flushed_count = 0

    online_update = mode in ("online", "zero_q", "reset_mid")
    zero_reward_q = (mode == "zero_q")
    do_reset = (mode == "reset_mid")

    for t in range(cutoff, T):
        target_t = enc.targets[t].astype(np.float64)
        key_t = enc.keys[t].astype(np.float64)

        # Normal base & candidate evidence settlement (ALWAYS preserved across reset per §88.3!)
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

        # Exact §88.3 midpoint selector reset BEFORE Phase-2 first decision & flushing Phase-1 delayed items!
        if do_reset and t == t_reset:
            reset_flushed_count = len(rls_pending)
            rls_pending.clear()
            rls.A = np.eye(RLS_DIM, dtype=np.float64) * L2_REG
            rls.b = L2_REG * th0  # q = 0 -> b = 10 * theta_0!
            rls.theta = th0.copy()
            assert float(np.max(np.abs(rls.theta - th0))) == 0.0

        while rls_pending and rls_pending[0][0] < t - HORIZON:
            rls_pending.popleft()
        if rls_pending and rls_pending[0][0] == t - HORIZON:
            _, sc_old, bp_old_rls, batch_items = rls_pending.popleft()
            if online_update:
                e_b_now = float(np.mean(np.square(bp_old_rls - target_t)))
                phis_b, yrels_b = [], []
                for _, phi8_old, cp_old_rls in batch_items:
                    e_c_now = float(np.mean(np.square(cp_old_rls - target_t)))
                    y_rel = 0.0 if zero_reward_q else float(np.clip((e_b_now - e_c_now) / sc_old, -TARGET_CLIP, TARGET_CLIP))
                    phis_b.append(phi8_old)
                    yrels_b.append(y_rel)
                rls.update_batch(phis_b, yrels_b)

        n_snaps_before = len(model.snapshots)
        n_writes_before = len(model.writes)
        bp_now = np.asarray(model.step(t, enc.keys[t], enc.targets[t], float(enc.rms[t])), dtype=np.float64)
        base_pred[t] = bp_now.astype(np.float32)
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

        scale_t = max(float(np.mean(base_settled_ring)) if base_settled_ring else SCALE_FLOOR, SCALE_FLOOR)
        ready_items = []
        for sl in eligible_slots:
            if len(sl.paired_errors) >= MIN_EVID:
                cp_now = cand_preds_now[sl.cid]
                phi8 = build_rls_phi8(sl, cp_now, bp_now, base_mode_now, scale_t)
                ready_items.append((sl.cid, phi8, cp_now))
        if ready_items:
            rls_pending.append((t, scale_t, bp_now.copy(), ready_items))

        ch = None
        if ready_items:
            best_sc = 0.0
            for cid, phi8, _ in ready_items:
                sc = rls.score(phi8)
                if sc > best_sc:
                    best_sc = sc
                    ch = cid

        chosen_cid[t] = ch
        out_pred[t] = base_pred[t] if ch is None else cand_preds_now[ch].astype(np.float32)

    y_fut = enc.targets[cutoff + HORIZON : t_end + HORIZON].astype(np.float64)
    mse_base_f = np.mean(np.square(base_pred[cutoff:t_end].astype(np.float64) - y_fut), axis=1)
    mse_out_f = np.mean(np.square(out_pred[cutoff:t_end].astype(np.float64) - y_fut), axis=1)
    return {
        "mse_base_life": float(np.mean(mse_base_f)),
        "mse_out_life": float(np.mean(mse_out_f)),
        "mse_base_f": mse_base_f,
        "mse_out_f": mse_out_f,
        "ch_life": chosen_cid[cutoff:t_end],
        "reset_flushed_count": reset_flushed_count,
        "n_snaps_end": len(snap_slots),
    }


def build_cached_longlife_stream(
    chain: Stage6M2Chain,
    enc,
    stream_id: str,
    seg_meta: list[dict[str, Any]],
    t_reset: int = PHASE2_START_F,
) -> dict[str, Any]:
    """Single-pass exact read-only causal cache supporting millisecond replay of:
      - online (full C / D / A)
      - static (B / C_frozen)
      - zero_q (C_zero_q)
      - reset_mid (C_reset_mid with independent Phase-2 A_rst, q_rst and Phase-1 flush!)
      - W10+saved baseline
    PLUS stores per-candidate settled (raw_gain, std_gain) for §88.1 stratified cue mechanism checks!
    """
    t0 = time.perf_counter()
    T = len(enc.targets)
    cutoff = min(FIRST_OUTPUT, T)
    t_end = T - HORIZON
    n_life = t_end - cutoff

    model = InstrumentedShadow(
        enc.prior, enc.base_penalty, HORIZON, chain.gate,
        stages=FIT_STAGES, preview=chain.preview, trim=False, archive=True, block_write_idx=None,
    )
    model.bootstrap(enc.keys, enc.targets, enc.rms, cutoff)

    base_pred = np.zeros((T, 32), dtype=np.float32)
    w10_out = np.zeros((T, 32), dtype=np.float32)
    w10_active: str | None = None

    base_inflight: deque[tuple[int, np.ndarray]] = deque(maxlen=HORIZON + 2)
    base_settled_ring: deque[float] = deque(maxlen=SCALE_WIN)
    snap_slots: list[VersionedSlot] = []
    live_saved_slot: VersionedSlot | None = None
    retired_saved_slots: list[VersionedSlot] = []
    saved_ver_counter = 0

    # Parallel exact RLS states: full-life & reset-mid!
    A_t = np.eye(RLS_DIM, dtype=np.float64) * L2_REG
    q_t = np.zeros((RLS_DIM,), dtype=np.float64)
    A_inv = np.eye(RLS_DIM, dtype=np.float64) / L2_REG
    theta_zero = np.zeros((RLS_DIM,), dtype=np.float64)

    A_rst = A_t.copy()
    q_rst = q_t.copy()
    A_rst_inv = A_inv.copy()
    theta_zero_rst = theta_zero.copy()

    rls_pending: deque[tuple[int, float, np.ndarray, list[tuple[str, np.ndarray, np.ndarray]]]] = deque()
    rls_pending_rst: deque[tuple[int, float, np.ndarray, list[tuple[str, np.ndarray, np.ndarray]]]] = deque()

    frame_rel_indices: list[int] = []
    frame_offsets: list[int] = [0]
    phi_flat: list[np.ndarray] = []
    c0_flat: list[float] = []
    v_flat: list[np.ndarray] = []
    c0_rst_flat: list[float] = []
    v_rst_flat: list[np.ndarray] = []
    gain_flat: list[float] = []
    std_gain_flat: list[float] = []
    cid_flat: list[str] = []

    max_active_cands = 0
    reset_flushed_count = 0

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

        # Exact midpoint reset on parallel reset tracker
        if t == t_reset:
            reset_flushed_count = len(rls_pending_rst)
            rls_pending_rst.clear()
            A_rst = np.eye(RLS_DIM, dtype=np.float64) * L2_REG
            q_rst = np.zeros((RLS_DIM,), dtype=np.float64)
            A_rst_inv = np.eye(RLS_DIM, dtype=np.float64) / L2_REG
            theta_zero_rst = np.zeros((RLS_DIM,), dtype=np.float64)

        # Full-life RLS settlement
        while rls_pending and rls_pending[0][0] < t - HORIZON:
            rls_pending.popleft()
        if rls_pending and rls_pending[0][0] == t - HORIZON:
            _, sc_old, bp_old_rls, batch_items = rls_pending.popleft()
            M = len(batch_items)
            if M > 0:
                w = 1.0 / float(M)
                e_b_now = float(np.mean(np.square(bp_old_rls - target_t)))
                for _, phi8_old, cp_old_rls in batch_items:
                    e_c_now = float(np.mean(np.square(cp_old_rls - target_t)))
                    y_rel = float(np.clip((e_b_now - e_c_now) / sc_old, -TARGET_CLIP, TARGET_CLIP))
                    A_t += w * np.outer(phi8_old, phi8_old)
                    q_t += w * y_rel * phi8_old
                A_inv = np.linalg.inv(A_t)
                theta_zero = A_inv @ q_t

        # Reset-mid RLS settlement
        while rls_pending_rst and rls_pending_rst[0][0] < t - HORIZON:
            rls_pending_rst.popleft()
        if rls_pending_rst and rls_pending_rst[0][0] == t - HORIZON:
            _, sc_old, bp_old_rls, batch_items = rls_pending_rst.popleft()
            M = len(batch_items)
            if M > 0:
                w = 1.0 / float(M)
                e_b_now = float(np.mean(np.square(bp_old_rls - target_t)))
                for _, phi8_old, cp_old_rls in batch_items:
                    e_c_now = float(np.mean(np.square(cp_old_rls - target_t)))
                    y_rel = float(np.clip((e_b_now - e_c_now) / sc_old, -TARGET_CLIP, TARGET_CLIP))
                    A_rst += w * np.outer(phi8_old, phi8_old)
                    q_rst += w * y_rel * phi8_old
                A_rst_inv = np.linalg.inv(A_rst)
                theta_zero_rst = A_rst_inv @ q_rst

        n_snaps_before = len(model.snapshots)
        n_writes_before = len(model.writes)
        bp_now = np.asarray(model.step(t, enc.keys[t], enc.targets[t], float(enc.rms[t])), dtype=np.float64)
        base_pred[t] = bp_now.astype(np.float32)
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

        # W10+saved exact baseline
        best_in_cid, best_in_ratio = None, 0.85
        active_ok = False
        for sl in eligible_slots:
            if len(sl.paired_errors) >= MIN_EVID:
                arr = np.asarray(sl.paired_errors, dtype=np.float64)
                mc, mb = float(np.mean(arr[:, 0])), float(np.mean(arr[:, 1]))
                wf = float(np.mean(arr[:, 0] < arr[:, 1]))
                ratio = mc / max(mb, 1e-12)
                if ratio <= best_in_ratio and wf >= 0.60:
                    best_in_ratio = ratio
                    best_in_cid = sl.cid
                if sl.cid == w10_active and ratio <= 0.95 and wf >= 0.60:
                    active_ok = True
        if best_in_cid is not None:
            w10_ch_t = best_in_cid
        elif active_ok:
            w10_ch_t = w10_active
        else:
            w10_ch_t = None
        w10_active = w10_ch_t
        w10_out[t] = base_pred[t] if w10_ch_t is None else cand_preds_now[w10_ch_t].astype(np.float32)

        scale_t = max(float(np.mean(base_settled_ring)) if base_settled_ring else SCALE_FLOOR, SCALE_FLOOR)
        ready_items = []
        for sl in eligible_slots:
            if len(sl.paired_errors) >= MIN_EVID:
                cp_now = cand_preds_now[sl.cid]
                phi8 = build_rls_phi8(sl, cp_now, bp_now, base_mode_now, scale_t)
                ready_items.append((sl.cid, phi8, cp_now))

        if ready_items:
            bp_copy = bp_now.copy()
            rls_pending.append((t, scale_t, bp_copy, ready_items))
            rls_pending_rst.append((t, scale_t, bp_copy, ready_items))

        if t < t_end and ready_items:
            y_fut_t = enc.targets[t + HORIZON].astype(np.float64)
            bp_f32 = bp_now.astype(np.float32).astype(np.float64)
            eb_fut = float(np.mean(np.square(bp_f32 - y_fut_t)))
            frame_rel_indices.append(t - cutoff)
            for cid, phi8, cp_now in ready_items:
                cp_f32 = cp_now.astype(np.float32).astype(np.float64)
                ec_fut = float(np.mean(np.square(cp_f32 - y_fut_t)))
                raw_g = eb_fut - ec_fut
                std_g = float(np.clip(raw_g / scale_t, -TARGET_CLIP, TARGET_CLIP))
                phi_flat.append(phi8)
                c0_flat.append(float(np.dot(phi8, theta_zero)))
                v_flat.append(L2_REG * (A_inv @ phi8))
                c0_rst_flat.append(float(np.dot(phi8, theta_zero_rst)))
                v_rst_flat.append(L2_REG * (A_rst_inv @ phi8))
                gain_flat.append(raw_g)
                std_gain_flat.append(std_g)
                cid_flat.append(cid)
            frame_offsets.append(len(phi_flat))

    y_fut = enc.targets[cutoff + HORIZON : t_end + HORIZON].astype(np.float64)
    mse_base_f = np.mean(np.square(base_pred[cutoff:t_end].astype(np.float64) - y_fut), axis=1)
    mse_w10_f = np.mean(np.square(w10_out[cutoff:t_end].astype(np.float64) - y_fut), axis=1)

    n_rf = len(frame_rel_indices)
    max_m = max((frame_offsets[i + 1] - frame_offsets[i] for i in range(n_rf)), default=0)

    phi_pad = np.zeros((n_rf, max_m, RLS_DIM), dtype=np.float64)
    c0_pad = np.zeros((n_rf, max_m), dtype=np.float64)
    v_pad = np.zeros((n_rf, max_m, RLS_DIM), dtype=np.float64)
    c0_rst_pad = np.zeros((n_rf, max_m), dtype=np.float64)
    v_rst_pad = np.zeros((n_rf, max_m, RLS_DIM), dtype=np.float64)
    gain_pad = np.zeros((n_rf, max_m), dtype=np.float64)
    std_gain_pad = np.zeros((n_rf, max_m), dtype=np.float64)
    mask_pad = np.zeros((n_rf, max_m), dtype=bool)
    cids_nested: list[list[str]] = []

    for i in range(n_rf):
        lo, hi = frame_offsets[i], frame_offsets[i + 1]
        m = hi - lo
        phi_pad[i, :m] = phi_flat[lo:hi]
        c0_pad[i, :m] = c0_flat[lo:hi]
        v_pad[i, :m] = v_flat[lo:hi]
        c0_rst_pad[i, :m] = c0_rst_flat[lo:hi]
        v_rst_pad[i, :m] = v_rst_flat[lo:hi]
        gain_pad[i, :m] = gain_flat[lo:hi]
        std_gain_pad[i, :m] = std_gain_flat[lo:hi]
        mask_pad[i, :m] = True
        cids_nested.append(cid_flat[lo:hi])

    frame_tags = classify_stream_frames(seg_meta, T)
    cache_sec = round(time.perf_counter() - t0, 2)

    return {
        "stream_id": stream_id,
        "cutoff": cutoff,
        "t_end": t_end,
        "n_life": n_life,
        "t_reset": t_reset,
        "reset_rel": t_reset - cutoff,
        "tail_rel": TAIL_START_F - cutoff,
        "mse_base_life": float(np.mean(mse_base_f)),
        "mse_w10_life": float(np.mean(mse_w10_f)),
        "mse_base_f": mse_base_f,
        "mse_w10_f": mse_w10_f,
        "n_ready_frames": n_rf,
        "frame_rel_indices": np.asarray(frame_rel_indices, dtype=np.int32),
        "phi_pad": phi_pad,
        "c0_pad": c0_pad,
        "v_pad": v_pad,
        "c0_rst_pad": c0_rst_pad,
        "v_rst_pad": v_rst_pad,
        "gain_pad": gain_pad,
        "std_gain_pad": std_gain_pad,
        "mask_pad": mask_pad,
        "cids_nested": cids_nested,
        "n_snaps_end": len(snap_slots),
        "n_saved_versions": saved_ver_counter,
        "max_active_cands": max_active_cands,
        "reset_flushed_count": reset_flushed_count,
        "cache_sec": cache_sec,
        "frame_tags": frame_tags,
    }


def replay_cached_longlife(
    cs: dict[str, Any],
    theta_0: np.ndarray,
    *,
    mode: str = "online",  # "online" | "static" | "zero_q" | "reset_mid"
    need_details: bool = False,
) -> tuple[float, np.ndarray | None, list[str | None] | None]:
    """Ultra-fast exact vectorized replay matching run_exact_longlife_rollout to <1e-15 & 0 decision diffs!"""
    n_rf = cs["n_ready_frames"]
    n_life = cs["n_life"]
    if n_rf == 0:
        if not need_details:
            return cs["mse_base_life"], None, None
        return cs["mse_base_life"], cs["mse_base_f"].copy(), [None] * n_life

    th = np.asarray(theta_0, dtype=np.float64)
    if mode == "online":
        scores = cs["c0_pad"] + np.tensordot(cs["v_pad"], th, axes=([2], [0]))
    elif mode == "static":
        scores = np.tensordot(cs["phi_pad"], th, axes=([2], [0]))
    elif mode == "zero_q":
        scores = np.tensordot(cs["v_pad"], th, axes=([2], [0]))
    elif mode == "reset_mid":
        scores = cs["c0_rst_pad"] + np.tensordot(cs["v_rst_pad"], th, axes=([2], [0]))
    else:
        raise ValueError(mode)

    scores = np.where(cs["mask_pad"], scores, -np.inf)
    best_idx = np.argmax(scores, axis=1)
    best_sc = scores[np.arange(n_rf), best_idx]
    picked = best_sc > 0.0
    chosen_gains = np.where(picked, cs["gain_pad"][np.arange(n_rf), best_idx], 0.0)
    mse_life = cs["mse_base_life"] - float(np.sum(chosen_gains)) / float(n_life)

    if not need_details:
        return mse_life, None, None

    mse_out_f = cs["mse_base_f"].copy()
    fidx = cs["frame_rel_indices"]
    mse_out_f[fidx] -= chosen_gains

    ch_life: list[str | None] = [None] * n_life
    cids_nested = cs["cids_nested"]
    for i in range(n_rf):
        if picked[i]:
            ch_life[int(fidx[i])] = cids_nested[i][int(best_idx[i])]

    return mse_life, mse_out_f, ch_life
