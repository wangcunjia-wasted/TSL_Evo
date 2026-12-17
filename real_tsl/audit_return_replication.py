"""Independent Four-Stream Crossover Replication & Route A Read-Only Archive Accounting (§71.3).

Strictly adheres to GPT §71.1–§71.3:
1. Pre-registers protocol lock (`replication_protocol_lock.json`) BEFORE opening any replication results.
2. Uses ONLY truly new independent sources from `replication_source_manifest.json` (zero overlap with old
   cc0_music_16k train/dev/sealed-test and old 10 DEMAND dev scenes).
3. Four-stream crossover pairing per independent combo (P, A, C, B):
     AA: P -> A1 -> B -> A2   (seen A2)
     AC: P -> A1 -> B -> C2   (unseen C2; exact same pre-final-seam history as AA!)
     CA: P -> C1 -> B -> A2   (unseen A2; exact same pre-final-seam history as CC!)
     CC: P -> C1 -> B -> C2   (seen C2)
   Short B (5s) uses the EXACT last 5.0s of long B (15s), verified bit-for-bit on end-of-B and final crossfade seams.
4. Upgraded full-content unit tests: compares full write records, preview events, preview fit times, abort counts,
   snapshot archive times, and snapshot weight matrices (not just counts), plus pre-final-seam equivalence across
   (AA vs AC) and (CA vs CC), plus future-perturbation zero-diff.
5. Evaluates frozen W10_M5_R85 (primary) and W6_M3_R85 (auxiliary) with Layer 1 & Layer 2 acceptance criteria,
   leave-max-combo-out means, steady-state & unseen worst-case costs, and per-frame candidate compute cost.
6. Runs Route A read-only 5-bucket archive accounting on both old dev (15 streams) and new replication (reported
   strictly separately), including counterfactual offline utility of the end-of-X1 live state.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from audit_path2_incremental import causal_moving_avg
from audit_return_did import (
    A_DUR_SEC,
    FADE_SEC,
    P_DUR_SEC,
    frame_mse_issued,
    join_crossfade,
)
from audit_return_retriever import (
    PRELOCKED_CONFIGS,
    CandidateSlot,
    RetrieverConfig,
    window_invoked_stats,
)
from features_v1 import InstrumentedShadow
from manifest import build_manifest
from run_stage5c_streaming import FIT_STAGES
from tsl_stream import FIRST_OUTPUT, HOP, HORIZON, SR, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR, code_digests

ROOT = Path(__file__).resolve().parent
REP_MANIFEST_PATH = ROOT / "data" / "replication_source_manifest.json"
LOCK_OUT = V1_OUT_DIR / "replication_protocol_lock.json"
AUDIT_OUT = V1_OUT_DIR / "return_replication_audit.json"
ROUTE_A_OUT = V1_OUT_DIR / "route_a_archive_accounting.json"

B_LONG_SEC = 15.0
B_SHORT_SEC = 5.0
# Non-overlapping segment offsets (all >=65s for music, 300s for DEMAND)
MUSIC_OFFSETS = {"p": 0.0, "x1": 5.0, "x2": 40.0, "b_long": 10.0}
DEMAND_OFFSETS = {"p": 0.0, "x1": 10.0, "x2": 150.0, "b_long": 10.0}


def serialize_writes(writes: list) -> list[dict]:
    return [
        {
            "time": int(w.time),
            "kind": str(w.kind),
            "archived": bool(w.archived),
            "retained": float(w.retained),
            "pairs": [(int(o), int(a)) for o, a in w.pairs],
        }
        for w in writes
    ]


def trace_provenance_general(
    writes: list,
    clean_frame_spans: dict[str, tuple[int, int]],
    target_clean_f: int,
    first_seg_name: str,  # "A1" or "C1"
) -> tuple[list[dict], dict[str, float]]:
    """Post-hoc support-sample provenance for every archived snapshot AND final live saved mass at target_clean_f."""
    def pair_label(origin: int, arrived: int) -> str:
        for seg_name, (lo, hi) in clean_frame_spans.items():
            if lo <= origin < hi and lo <= arrived < hi:
                return seg_name
        return "seam_mix"

    cur_mass: dict[str, float] = {}
    pre_target_live_mass: dict[str, float] | None = None
    snap_provs: list[dict] = []

    for w in writes:
        if pre_target_live_mass is None and int(w.time) >= target_clean_f:
            pre_target_live_mass = dict(cur_mass)
        if w.archived:
            tot = sum(cur_mass.values()) + 1e-12
            fracs = {k: round(v / tot, 4) for k, v in sorted(cur_mass.items()) if v > 1e-9}
            if int(w.time) >= target_clean_f:
                primary = "post_target_archived"
            elif not fracs:
                primary = "empty"
            else:
                top_k, top_v = max(fracs.items(), key=lambda kv: kv[1])
                primary = top_k if top_v >= 0.70 else "mixed"
            snap_provs.append({
                "archived_at": int(w.time),
                "primary_source": primary,
                "has_first_seg": fracs.get(first_seg_name, 0.0) > 0.0,
                "first_seg_name": first_seg_name,
                "mass_first_seg_frac": fracs.get(first_seg_name, 0.0),
                "source_fracs": fracs,
            })

        if w.kind == "fresh":
            cur_mass = {}
        else:
            cur_mass = {k: v * float(w.retained) for k, v in cur_mass.items()}
        for origin, arrived in w.pairs:
            lbl = pair_label(int(origin), int(arrived))
            cur_mass[lbl] = cur_mass.get(lbl, 0.0) + 1.0

    if pre_target_live_mass is None:
        pre_target_live_mass = dict(cur_mass)
    tot_live = sum(pre_target_live_mass.values())
    live_fracs = (
        {k: round(v / tot_live, 4) for k, v in sorted(pre_target_live_mass.items()) if v > 1e-9}
        if tot_live > 1e-9
        else {}
    )
    return snap_provs, live_fracs


def run_readonly_retriever_full(
    chain: Stage6M2Chain,
    enc,
    cfg: RetrieverConfig,
    *,
    mode: str = "all_snaps",  # "disabled" | "latest_only" | "all_snaps"
    masked_snap_indices: frozenset[int] = frozenset(),
    capture_delta_at_frame: int | None = None,
) -> dict:
    """Exact frozen §70 retriever decision logic + full-content telemetry for §71.1 unit tests & compute cost."""
    T = len(enc.targets)
    cutoff = min(FIRST_OUTPUT, T)

    model = InstrumentedShadow(
        enc.prior,
        enc.base_penalty,
        HORIZON,
        chain.gate,
        stages=FIT_STAGES,
        preview=chain.preview,
        trim=False,
        archive=True,
        block_write_idx=None,
    )
    model.bootstrap(enc.keys, enc.targets, enc.rms, cutoff)

    base_pred = np.zeros((T, 32), dtype=np.float32)
    out_pred = np.zeros((T, 32), dtype=np.float32)
    chosen_snap = np.full((T,), -1, dtype=np.int32)
    base_modes = ["unissued"] * T
    active_cand_counts = np.zeros((T,), dtype=np.int32)

    base_inflight: deque[tuple[int, np.ndarray]] = deque(maxlen=HORIZON)
    slots: list[CandidateSlot] = []
    active_snap: int = -1
    readout_switches = 0
    captured_delta: np.ndarray | None = None
    captured_saved_exists = False

    for t in range(cutoff, T):
        target_t = enc.targets[t].astype(np.float64)
        key_t = enc.keys[t].astype(np.float64)

        base_settled_err = None
        if base_inflight and base_inflight[0][0] == t - HORIZON:
            _, bp_old = base_inflight.popleft()
            base_settled_err = float(np.mean(np.square(bp_old - target_t)))

        if base_settled_err is not None and mode != "disabled":
            for sl in slots:
                if sl.inflight and sl.inflight[0][0] == t - HORIZON:
                    _, cp_old = sl.inflight.popleft()
                    e_cand = float(np.mean(np.square(cp_old - target_t)))
                    sl.paired_errors.append((e_cand, base_settled_err))
                    if len(sl.paired_errors) > cfg.evid_win:
                        sl.paired_errors.popleft()
                    if sl.first_settled_at is None:
                        sl.first_settled_at = t

        n_snaps_before = len(model.snapshots)
        bp_now = np.asarray(model.step(t, enc.keys[t], enc.targets[t], float(enc.rms[t])), dtype=np.float64)
        base_pred[t] = bp_now.astype(np.float32)
        base_modes[t] = str(model.readout)
        base_inflight.append((t, bp_now))

        if capture_delta_at_frame is not None and t == capture_delta_at_frame:
            if model.saved is not None:
                captured_delta = model.saved.delta.astype(np.float64).copy()
                captured_saved_exists = True

        if len(model.snapshots) > n_snaps_before:
            for s_idx in range(n_snaps_before, len(model.snapshots)):
                slots.append(CandidateSlot(
                    snap_idx=s_idx,
                    available_at=t,
                    delta=model.snapshots[s_idx].delta.astype(np.float64).copy(),
                ))

        cand_preds_now: dict[int, np.ndarray] = {}
        if mode != "disabled":
            for sl in slots:
                if sl.snap_idx in masked_snap_indices:
                    continue
                cp_now = key_t @ (enc.prior + sl.delta)
                sl.inflight.append((t, cp_now))
                cand_preds_now[sl.snap_idx] = cp_now
            active_cand_counts[t] = len(cand_preds_now)

        if mode == "disabled" or not cand_preds_now:
            chosen = -1
        else:
            eligible_slots = [sl for sl in slots if sl.snap_idx in cand_preds_now]
            if mode == "latest_only":
                eligible_slots = eligible_slots[-1:]

            best_in_idx = -1
            best_in_err = float("inf")
            active_ok = False

            for sl in eligible_slots:
                n_ev = len(sl.paired_errors)
                if n_ev < cfg.min_evid:
                    continue
                arr = np.asarray(sl.paired_errors, dtype=np.float64)
                m_cand = float(np.mean(arr[:, 0]))
                m_base = float(np.mean(arr[:, 1]))
                win_frac = float(np.mean(arr[:, 0] < arr[:, 1]))
                if sl.snap_idx == active_snap and m_cand <= cfg.ratio_stay * m_base:
                    active_ok = True
                if m_cand <= cfg.ratio_in * m_base and win_frac >= cfg.min_win_frac:
                    if m_cand < best_in_err:
                        best_in_err = m_cand
                        best_in_idx = sl.snap_idx

            if best_in_idx != -1:
                chosen = best_in_idx
            elif active_ok:
                chosen = active_snap
            else:
                chosen = -1

        if t > cutoff and chosen != active_snap:
            readout_switches += 1
        active_snap = chosen
        chosen_snap[t] = chosen

        if chosen == -1:
            out_pred[t] = base_pred[t]
        else:
            out_pred[t] = cand_preds_now[chosen].astype(np.float32)
            sl_chosen = slots[chosen]
            sl_chosen.invoked_frames += 1
            if sl_chosen.first_invoked_at is None:
                sl_chosen.first_invoked_at = t

    return {
        "base_pred": base_pred,
        "out_pred": out_pred,
        "chosen_snap": chosen_snap,
        "base_modes": base_modes,
        "active_cand_counts": active_cand_counts,
        "writes": model.writes,
        "writes_serialized": serialize_writes(model.writes),
        "preview_events": [(int(pt), str(pk)) for pt, pk in model.preview_events],
        "preview_fit_times": [int(pt) for pt in model.preview_fit_times],
        "aborts": int(model.aborts),
        "n_snapshots": len(model.snapshots),
        "snapshot_deltas": [s.delta.astype(np.float64).copy() for s in model.snapshots],
        "snapshot_times": [sl.available_at for sl in slots],
        "readout_switches": readout_switches,
        "captured_delta": captured_delta,
        "captured_saved_exists": captured_saved_exists,
        "slots": [
            {
                "snap_idx": sl.snap_idx,
                "available_at": sl.available_at,
                "first_settled_at": sl.first_settled_at,
                "first_invoked_at": sl.first_invoked_at,
                "invoked_frames": sl.invoked_frames,
            }
            for sl in slots
        ],
    }


def assert_full_internal_parity(r1: dict, r2: dict, upto_frame: int | None = None) -> dict:
    """Compare FULL internal ProgressiveShadow state: preds, modes, writes content, preview events, aborts, snap times & weights."""
    if upto_frame is None:
        bp_diff = float(np.max(np.abs(r1["base_pred"] - r2["base_pred"])))
        assert bp_diff == 0.0, f"base_pred diff={bp_diff}"
        assert r1["base_modes"] == r2["base_modes"], "base_modes mismatch"
        assert r1["writes_serialized"] == r2["writes_serialized"], "writes content mismatch"
        assert r1["preview_events"] == r2["preview_events"], "preview_events mismatch"
        assert r1["preview_fit_times"] == r2["preview_fit_times"], "preview_fit_times mismatch"
        assert r1["aborts"] == r2["aborts"], "aborts mismatch"
        assert r1["snapshot_times"] == r2["snapshot_times"], "snapshot_times mismatch"
        assert len(r1["snapshot_deltas"]) == len(r2["snapshot_deltas"]), "snapshot count mismatch"
        max_w_diff = 0.0
        for d1, d2 in zip(r1["snapshot_deltas"], r2["snapshot_deltas"]):
            max_w_diff = max(max_w_diff, float(np.max(np.abs(d1 - d2))))
        assert max_w_diff == 0.0, f"snapshot delta diff={max_w_diff}"
        return {
            "base_pred_max_diff": bp_diff,
            "writes_content_identical": True,
            "n_writes": len(r1["writes_serialized"]),
            "preview_events_identical": True,
            "n_preview_events": len(r1["preview_events"]),
            "aborts_identical": True,
            "snapshot_times_identical": True,
            "snapshot_weights_max_diff": max_w_diff,
            "n_snapshots": len(r1["snapshot_deltas"]),
        }
    else:
        bp_diff = float(np.max(np.abs(r1["base_pred"][:upto_frame] - r2["base_pred"][:upto_frame])))
        out_diff = float(np.max(np.abs(r1["out_pred"][:upto_frame] - r2["out_pred"][:upto_frame])))
        ch_eq = bool(np.array_equal(r1["chosen_snap"][:upto_frame], r2["chosen_snap"][:upto_frame]))
        assert bp_diff == 0.0 and out_diff == 0.0 and ch_eq, f"pre-seam mismatch bp={bp_diff}, out={out_diff}, ch={ch_eq}"
        assert r1["base_modes"][:upto_frame] == r2["base_modes"][:upto_frame], "pre-seam base_modes mismatch"
        w1 = [w for w in r1["writes_serialized"] if w["time"] < upto_frame]
        w2 = [w for w in r2["writes_serialized"] if w["time"] < upto_frame]
        assert w1 == w2, "pre-seam writes content mismatch"
        pe1 = [e for e in r1["preview_events"] if e[0] < upto_frame]
        pe2 = [e for e in r2["preview_events"] if e[0] < upto_frame]
        assert pe1 == pe2, "pre-seam preview_events mismatch"
        sn1 = [(t, d) for t, d in zip(r1["snapshot_times"], r1["snapshot_deltas"]) if t < upto_frame]
        sn2 = [(t, d) for t, d in zip(r2["snapshot_times"], r2["snapshot_deltas"]) if t < upto_frame]
        assert len(sn1) == len(sn2) and [x[0] for x in sn1] == [x[0] for x in sn2], "pre-seam snapshot times mismatch"
        max_w_diff = 0.0
        for (_, d1), (_, d2) in zip(sn1, sn2):
            max_w_diff = max(max_w_diff, float(np.max(np.abs(d1 - d2))))
        assert max_w_diff == 0.0, f"pre-seam snapshot weight diff={max_w_diff}"
        return {
            "upto_frame": upto_frame,
            "base_pred_max_diff": bp_diff,
            "out_pred_max_diff": out_diff,
            "chosen_snap_identical": ch_eq,
            "writes_content_identical": True,
            "snapshot_weights_max_diff": max_w_diff,
        }


def run_upgraded_unit_tests(chain: Stage6M2Chain, dev_stream: np.ndarray, cfg: RetrieverConfig) -> dict:
    """§71.1 strengthened unit tests: full-content writes/previews/aborts/snapshots parity + future perturbation."""
    enc = chain.encode_wave(dev_stream)
    r_dis = run_readonly_retriever_full(chain, enc, cfg, mode="disabled")
    r_all = run_readonly_retriever_full(chain, enc, cfg, mode="all_snaps")

    dis_diff = float(np.max(np.abs(r_dis["out_pred"] - r_dis["base_pred"])))
    assert dis_diff == 0.0
    bypass_check = assert_full_internal_parity(r_dis, r_all)

    t_cut = 1000
    rng = np.random.default_rng(20261215)
    w_pert = dev_stream.copy()
    cut_s = (t_cut + 1) * HOP
    w_pert[cut_s:] = -0.3 * w_pert[cut_s:] + 0.05 * rng.standard_normal(len(w_pert) - cut_s).astype(np.float32)
    enc_p = chain.encode_wave(w_pert)
    r_pert = run_readonly_retriever_full(chain, enc_p, cfg, mode="all_snaps")
    pre_out_diff = float(np.max(np.abs(r_all["out_pred"][:t_cut + 1] - r_pert["out_pred"][:t_cut + 1])))
    pre_ch_eq = bool(np.array_equal(r_all["chosen_snap"][:t_cut + 1], r_pert["chosen_snap"][:t_cut + 1]))
    post_out_diff = float(np.max(np.abs(r_all["out_pred"][t_cut + 5:] - r_pert["out_pred"][t_cut + 5:])))
    assert pre_out_diff == 0.0 and pre_ch_eq and post_out_diff > 1e-3

    return {
        "pass": True,
        "disabled_vs_base_max_diff": dis_diff,
        "readonly_bypass_full_content": bypass_check,
        "future_pert_t1000_pre_out_diff": pre_out_diff,
        "future_pert_t1000_pre_choice_identical": pre_ch_eq,
        "future_pert_t1000_post_out_diff": round(post_out_diff, 5),
    }


def to_clean_frame_span(samp_span: tuple[int, int]) -> tuple[int, int]:
    lo_s, hi_s = samp_span
    lo_f = max(0, int(np.ceil((lo_s + 1024) / float(HOP))) - 1)
    hi_f = max(lo_f, int(hi_s // HOP))
    return (lo_f, hi_f)


def build_combo_plan(entries: list[dict], domain_label: str, offsets: dict[str, float]) -> list[dict]:
    """Build strictly disjoint (A, C) crossover combos from N sources (N//2 independent combos).
    Within each combo k, (A, C, P, B) are 4 distinct sources; across combos, every target source (A or C) appears ONCE.
    If N is odd (e.g., 7 native 16k DEMAND scenes), the spare N-1 source is used cleanly as P/B while keeping 3 disjoint (A, C) pairs.
    """
    N = len(entries)
    assert N >= 4, f"Need N>=4 sources, got {N}"
    n_combos = N // 2
    combos = []
    for k in range(n_combos):
        a_idx = 2 * k
        c_idx = 2 * k + 1
        p_idx = (2 * k + 2) % N
        b_idx = (2 * k + 3) % N
        if p_idx in (a_idx, c_idx):
            p_idx = (p_idx + 1) % N
        while b_idx in (a_idx, c_idx, p_idx):
            b_idx = (b_idx + 1) % N
        assert len({a_idx, c_idx, p_idx, b_idx}) == 4
        combos.append({
            "combo_id": f"{domain_label}_C{k+1}",
            "A": entries[a_idx]["source_id"],
            "C": entries[c_idx]["source_id"],
            "P": entries[p_idx]["source_id"],
            "B": entries[b_idx]["source_id"],
            "A_idx": a_idx,
            "C_idx": c_idx,
            "P_idx": p_idx,
            "B_idx": b_idx,
            "offsets_sec": {
                "P": [offsets["p"], offsets["p"] + P_DUR_SEC],
                "X1": [offsets["x1"], offsets["x1"] + A_DUR_SEC],
                "X2": [offsets["x2"], offsets["x2"] + A_DUR_SEC],
                "B_15s": [offsets["b_long"], offsets["b_long"] + B_LONG_SEC],
                "B_5s": [offsets["b_long"] + (B_LONG_SEC - B_SHORT_SEC), offsets["b_long"] + B_LONG_SEC],
            },
        })
    return combos


def write_protocol_lock(rep_manifest: dict, music_combos: list[dict], demand_combos: list[dict]) -> dict:
    """§71.3 #1: Lock manifest, pairings, offsets, code digests, and acceptance criteria BEFORE running inference."""
    lock = {
        "protocol_version": "s71_3_independent_crossover_replication_v1",
        "locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_sha256": hashlib.sha256(REP_MANIFEST_PATH.read_bytes()).hexdigest(),
        "code_sha256_prefix": {
            **code_digests(),
            "audit_return_retriever.py": hashlib.sha256((ROOT / "audit_return_retriever.py").read_bytes()).hexdigest()[:16],
            "audit_return_replication.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        },
        "frozen_configs": {c.name: c.__dict__ for c in PRELOCKED_CONFIGS},
        "primary_spec": {
            "config": "W10_M5_R85",
            "b_dur_sec": B_LONG_SEC,
            "window": "primary_0_2s",
            "auxiliary": ["W6_M3_R85", "B5s_exact_tail_of_B15s"],
        },
        "acceptance_criteria": {
            "layer1": "Combo-level mean G_seen > 0, DiD = G_seen - G_unseen > 0, matched-source mask_drop > 0 (all combos incl. 0-cand); report win/tie/loss, leave-max-combo-out mean, unseen & steady-state costs, per-frame candidate compute.",
            "layer2": "Compare all_snaps vs latest_only + count multi-source non-latest opportunities (pre-target pool >=2 distinct primary sources and matched source is NOT latest). If opportunities < 3, leave Layer 2 unjudged.",
        },
        "music_combos": music_combos,
        "demand_combos": demand_combos,
        "sealed_and_paused": ["cc0_music_8_test_tracks", "B1_evolution", "generational_evolution"],
    }
    LOCK_OUT.parent.mkdir(parents=True, exist_ok=True)
    LOCK_OUT.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    return lock


def build_window_slices(target_clean_f: int, total_len: int) -> dict[str, slice]:
    t_end = total_len - HORIZON
    return {
        "cross_seam": slice(max(FIRST_OUTPUT, target_clean_f - 5), target_clean_f),
        "first_5f_0_0.2s": slice(target_clean_f, min(target_clean_f + 5, t_end)),
        "primary_0_2s": slice(target_clean_f, min(target_clean_f + 50, t_end)),
        "mid_2_5s": slice(min(target_clean_f + 50, t_end), min(target_clean_f + 125, t_end)),
        "steady_5_20s": slice(min(target_clean_f + 125, t_end), t_end),
        "full_target": slice(target_clean_f, t_end),
        "full_life": slice(FIRST_OUTPUT, t_end),
    }


def eval_stream_bundle(
    chain: Stage6M2Chain,
    enc,
    cfg: RetrieverConfig,
    clean_spans: dict[str, tuple[int, int]],
    target_clean_f: int,
    first_seg_name: str,  # "A1" or "C1"
    is_seen: bool,
    x1_end_frame: int | None = None,
) -> dict:
    """Run all_snaps, latest_only, and (if seen) matched-source mask on one encoded stream."""
    r_all = run_readonly_retriever_full(
        chain, enc, cfg, mode="all_snaps", capture_delta_at_frame=x1_end_frame
    )
    r_lat = run_readonly_retriever_full(chain, enc, cfg, mode="latest_only")

    provs, live_fracs_pre_target = trace_provenance_general(
        r_all["writes"], clean_spans, target_clean_f, first_seg_name
    )
    assert len(provs) == r_all["n_snapshots"]

    pre_snaps = [i for i, p in enumerate(provs) if p["archived_at"] < target_clean_f]
    pre_first_seg_snaps = [i for i in pre_snaps if p_has_first(provs[i])]

    if is_seen and pre_first_seg_snaps:
        r_mask = run_readonly_retriever_full(
            chain, enc, cfg, mode="all_snaps", masked_snap_indices=frozenset(pre_first_seg_snaps)
        )
    else:
        r_mask = r_all

    # Check Layer 2 opportunity condition on seen streams:
    # >= 2 distinct primary sources among pre_snaps AND matched source is NOT the latest pre-target snapshot
    pre_primaries = [provs[i]["primary_source"] for i in pre_snaps]
    distinct_pre_sources = sorted(set(pre_primaries))
    latest_pre_has_match = bool(pre_snaps and provs[pre_snaps[-1]]["has_first_seg"])
    is_layer2_opportunity = bool(
        is_seen
        and len(pre_first_seg_snaps) >= 1
        and len(distinct_pre_sources) >= 2
        and (not latest_pre_has_match)
    )

    m10_pred = causal_moving_avg(enc.targets, win=10)
    win_slices = build_window_slices(target_clean_f, len(enc.targets))
    win_metrics = {}
    for wname, sl in win_slices.items():
        mse_base = frame_mse_issued(r_all["base_pred"], enc.targets, sl)
        mse_all = frame_mse_issued(r_all["out_pred"], enc.targets, sl)
        mse_lat = frame_mse_issued(r_lat["out_pred"], enc.targets, sl)
        mse_msk = frame_mse_issued(r_mask["out_pred"], enc.targets, sl)
        mse_m10 = frame_mse_issued(m10_pred, enc.targets, sl)
        inv = window_invoked_stats(r_all["out_pred"], r_all["base_pred"], r_all["chosen_snap"], enc.targets, sl, provs)
        # Detailed per-snapshot invocation breakdown in primary window
        ch_slice = r_all["chosen_snap"][sl.start:sl.stop]
        inv_snap_details = []
        if wname == "primary_0_2s":
            for s_idx in sorted(set(int(x) for x in ch_slice if x >= 0)):
                cnt = int(np.sum(ch_slice == s_idx))
                inv_snap_details.append({
                    "snap_idx": s_idx,
                    "frames": cnt,
                    "archived_at": provs[s_idx]["archived_at"],
                    "primary_source": provs[s_idx]["primary_source"],
                    "source_fracs": provs[s_idx]["source_fracs"],
                })
        win_metrics[wname] = {
            "mse_base": mse_base,
            "mse_all": mse_all,
            "mse_lat": mse_lat,
            "mse_mask": mse_msk,
            "mse_m10": mse_m10,
            "G_all": mse_base - mse_all,
            "G_lat": mse_base - mse_lat,
            "mask_drop": mse_msk - mse_all,
            "all_vs_lat": mse_lat - mse_all,  # positive = all_snaps beats latest_only
            "invoked": inv,
            "invoked_snap_details": inv_snap_details,
        }

    # Per-frame candidate compute cost across full_life
    life_sl = win_slices["full_life"]
    cand_counts_life = r_all["active_cand_counts"][life_sl.start:life_sl.stop]
    p02_sl = win_slices["primary_0_2s"]
    cand_counts_p02 = r_all["active_cand_counts"][p02_sl.start:p02_sl.stop]

    # Counterfactual offline utility of end_X1 live delta and pre-target archived X1 snapshots on primary_0_2s
    end_x1_offline_gain = None
    if r_all["captured_delta"] is not None:
        pred_end_x1 = (enc.keys.astype(np.float64) @ (enc.prior.astype(np.float64) + r_all["captured_delta"])).astype(np.float32)
        mse_end_x1 = frame_mse_issued(pred_end_x1, enc.targets, p02_sl)
        end_x1_offline_gain = win_metrics["primary_0_2s"]["mse_base"] - mse_end_x1

    best_arch_x1_offline_gain = None
    if pre_first_seg_snaps:
        best_m = float("inf")
        for s_idx in pre_first_seg_snaps:
            pred_s = (enc.keys.astype(np.float64) @ (enc.prior.astype(np.float64) + r_all["snapshot_deltas"][s_idx])).astype(np.float32)
            best_m = min(best_m, frame_mse_issued(pred_s, enc.targets, p02_sl))
        best_arch_x1_offline_gain = win_metrics["primary_0_2s"]["mse_base"] - best_m

    return {
        "raw_all": r_all,  # stripped before JSON dump
        "target_clean_frame": target_clean_f,
        "first_seg_name": first_seg_name,
        "n_writes_total": len(r_all["writes"]),
        "n_snaps_total": r_all["n_snapshots"],
        "n_snaps_pre_target": len(pre_snaps),
        "n_snaps_pre_target_matched": len(pre_first_seg_snaps),
        "distinct_pre_sources": distinct_pre_sources,
        "is_layer2_opportunity": is_layer2_opportunity,
        "readout_switches_full": r_all["readout_switches"],
        "compute_cost": {
            "mean_active_cands_life": round(float(np.mean(cand_counts_life)), 4),
            "mean_active_cands_p02": round(float(np.mean(cand_counts_p02)), 4),
            "max_active_cands": int(np.max(cand_counts_life)) if len(cand_counts_life) else 0,
            "total_shadow_matmuls_life": int(np.sum(cand_counts_life)),
        },
        "live_fracs_pre_target": live_fracs_pre_target,
        "end_x1_saved_exists": r_all["captured_saved_exists"],
        "end_x1_offline_gain_p02": round(end_x1_offline_gain, 6) if end_x1_offline_gain is not None else None,
        "best_arch_x1_offline_gain_p02": round(best_arch_x1_offline_gain, 6) if best_arch_x1_offline_gain is not None else None,
        "provenance": provs,
        "slots": r_all["slots"],
        "windows": win_metrics,
    }


def p_has_first(prov_entry: dict) -> bool:
    return bool(prov_entry.get("has_first_seg", False))


def classify_route_a_bucket(stream_res: dict, clean_spans: dict[str, tuple[int, int]], writes: list) -> dict:
    """§71.3 #4: Mutually exclusive 5-bucket Route A read-only archive accounting."""
    first_seg = stream_res["first_seg_name"]
    lo, hi = clean_spans[first_seg]
    # Count writes that included at least one clean pair inside first_seg
    n_writes_with_x1 = 0
    for w in writes:
        if any(lo <= int(o) < hi and lo <= int(a) < hi for o, a in w.pairs):
            n_writes_with_x1 += 1

    live_x1_frac = float(stream_res["live_fracs_pre_target"].get(first_seg, 0.0))
    n_arch_x1 = int(stream_res["n_snaps_pre_target_matched"])
    p02 = stream_res["windows"]["primary_0_2s"]
    inv_details = p02["invoked_snap_details"]
    inv_x1_frames = sum(d["frames"] for d in inv_details if d["source_fracs"].get(first_seg, 0.0) > 0.0)
    g_seen = float(p02["G_all"])

    if n_writes_with_x1 == 0:
        bucket = "1_never_learned"
    elif n_arch_x1 == 0 and live_x1_frac >= 0.10:
        bucket = "2_still_in_live_weights"
    elif n_arch_x1 == 0:
        bucket = "3_merged_diluted"
    elif inv_x1_frames == 0:
        bucket = "4_archived_uninvoked"
    elif g_seen > 1e-9:
        bucket = "5a_invoked_helpful"
    else:
        bucket = "5b_invoked_harmful"

    return {
        "bucket": bucket,
        "n_writes_with_x1": n_writes_with_x1,
        "live_x1_frac_at_target": round(live_x1_frac, 4),
        "n_arch_x1_pre_target": n_arch_x1,
        "inv_x1_frames_p02": inv_x1_frames,
        "G_seen_p02": round(g_seen, 6),
        "end_x1_offline_gain_p02": stream_res["end_x1_offline_gain_p02"],
        "best_arch_x1_offline_gain_p02": stream_res["best_arch_x1_offline_gain_p02"],
        "unarchived_useful_state": bool(
            bucket in ("2_still_in_live_weights", "3_merged_diluted")
            and stream_res["end_x1_offline_gain_p02"] is not None
            and stream_res["end_x1_offline_gain_p02"] > 0.002
        ),
    }


def summarize_combos(combo_rows: list[dict]) -> dict:
    """Aggregate strictly at independent combo level (N = len(combo_rows))."""
    win_names = list(combo_rows[0]["windows"].keys())
    win_summary = {}
    for wn in win_names:
        b_s = [r["windows"][wn]["mse_base_seen"] for r in combo_rows]
        a_s = [r["windows"][wn]["mse_all_seen"] for r in combo_rows]
        a_u = [r["windows"][wn]["mse_all_unseen"] for r in combo_rows]
        l_s = [r["windows"][wn]["mse_lat_seen"] for r in combo_rows]
        m_s = [r["windows"][wn]["mse_mask_seen"] for r in combo_rows]
        m10 = [r["windows"][wn]["mse_m10_seen"] for r in combo_rows]
        gs = [r["windows"][wn]["G_seen"] for r in combo_rows]
        gu = [r["windows"][wn]["G_unseen"] for r in combo_rows]
        did = [r["windows"][wn]["DiD"] for r in combo_rows]
        mdr = [r["windows"][wn]["mask_drop"] for r in combo_rows]
        avl = [r["windows"][wn]["all_vs_lat"] for r in combo_rows]
        inv_s = [r["windows"][wn]["invoke_rate_seen"] for r in combo_rows]
        inv_u = [r["windows"][wn]["invoke_rate_unseen"] for r in combo_rows]

        def wtl(vals: list[float], eps: float = 1e-9) -> str:
            w = sum(1 for v in vals if v > eps)
            t = sum(1 for v in vals if abs(v) <= eps)
            lo = sum(1 for v in vals if v < -eps)
            return f"{w}/{t}/{lo}"

        # Leave-max-combo-out mean for G_seen and DiD
        max_gs_i = int(np.argmax(gs))
        lmo_gs = float(np.mean([v for i, v in enumerate(gs) if i != max_gs_i])) if len(gs) > 1 else gs[0]
        max_did_i = int(np.argmax(did))
        lmo_did = float(np.mean([v for i, v in enumerate(did) if i != max_did_i])) if len(did) > 1 else did[0]

        win_summary[wn] = {
            "n_combos": len(combo_rows),
            "mse_base_seen": round(float(np.mean(b_s)), 6),
            "mse_all_seen": round(float(np.mean(a_s)), 6),
            "mse_all_unseen": round(float(np.mean(a_u)), 6),
            "mse_lat_seen": round(float(np.mean(l_s)), 6),
            "mse_mask_seen": round(float(np.mean(m_s)), 6),
            "mse_m10_seen": round(float(np.mean(m10)), 6),
            "G_seen_mean": round(float(np.mean(gs)), 6),
            "G_seen_wtl": wtl(gs),
            "G_seen_leave_max_out": round(lmo_gs, 6),
            "G_seen_worst": round(float(min(gs)), 6),
            "G_unseen_mean": round(float(np.mean(gu)), 6),
            "G_unseen_worst": round(float(min(gu)), 6),
            "DiD_mean": round(float(np.mean(did)), 6),
            "DiD_wtl": wtl(did),
            "DiD_leave_max_out": round(lmo_did, 6),
            "mask_drop_mean": round(float(np.mean(mdr)), 6),
            "mask_drop_wtl": wtl(mdr),
            "all_vs_lat_mean": round(float(np.mean(avl)), 6),
            "all_vs_lat_wtl": wtl(avl),
            "invoke_rate_seen": round(float(np.mean(inv_s)), 4),
            "invoke_rate_unseen": round(float(np.mean(inv_u)), 4),
        }

    # Layer 2 opportunity count across seen halves (2 seen halves per combo)
    opp_halves = []
    for r in combo_rows:
        for hkey in ("AA", "CC"):
            h = r["halves"][hkey]
            if h["is_layer2_opportunity"]:
                opp_halves.append({
                    "combo_id": r["combo_id"],
                    "half": hkey,
                    "all_vs_lat_p02": round(h["windows"]["primary_0_2s"]["all_vs_lat"], 6),
                    "G_all_p02": round(h["windows"]["primary_0_2s"]["G_all"], 6),
                    "G_lat_p02": round(h["windows"]["primary_0_2s"]["G_lat"], 6),
                })

    l1_p02 = win_summary["primary_0_2s"]
    layer1_pass = bool(l1_p02["G_seen_mean"] > 0 and l1_p02["DiD_mean"] > 0 and l1_p02["mask_drop_mean"] > 0)
    if len(opp_halves) < 3:
        layer2_status = "opportunity_insufficient_unjudged"
    elif l1_p02["all_vs_lat_mean"] > 0 and sum(1 for x in opp_halves if x["all_vs_lat_p02"] > 0) > len(opp_halves) / 2:
        layer2_status = "pass_multi_candidate_advantage"
    else:
        layer2_status = "fail_no_multi_candidate_advantage"

    mean_cands_life = float(np.mean([r["mean_active_cands_life"] for r in combo_rows]))
    mean_cands_p02 = float(np.mean([r["mean_active_cands_p02"] for r in combo_rows]))
    max_cands = max(r["max_active_cands"] for r in combo_rows)

    return {
        "n_combos": len(combo_rows),
        "n_seen_halves": 2 * len(combo_rows),
        "layer1_pass": layer1_pass,
        "layer2_status": layer2_status,
        "layer2_opportunity_count": len(opp_halves),
        "layer2_opportunities": opp_halves,
        "compute_cost": {
            "mean_active_cands_life": round(mean_cands_life, 4),
            "mean_active_cands_p02": round(mean_cands_p02, 4),
            "max_active_cands": int(max_cands),
        },
        "windows": win_summary,
    }


def run_route_a_on_old_dev(chain: Stage6M2Chain, cfg: RetrieverConfig) -> dict:
    """Run exact Route A 5-bucket archive accounting on the original 15 dev seen streams (B=15s, W10)."""
    manifest = build_manifest()
    tracks = manifest["w_real_cc0_music"]["tracks"]
    demand = manifest["w_field_demand_sample"]["entries"]
    music_dev = [(f"cc0_{t['track_id']}", load_wav_16k_mono(t["path"]))
                 for t in tracks if t["split"] == "dev" and t["is_ge_60s"]]
    demand_10 = [(f"demand_{d['scene_code'].lower()}", load_wav_16k_mono(d["path"])) for d in demand]

    fade_n = int(round(FADE_SEC * SR))
    p_n = int(round(P_DUR_SEC * SR))
    a_n = int(round(A_DUR_SEC * SR))
    b_n = int(round(B_LONG_SEC * SR))

    out = {}
    for dom_name, pool, a1_off, a2_off, bc_off in (
        ("old_dev_music_5", music_dev, 5 * SR, 50 * SR, 10 * SR),
        ("old_dev_demand_10", demand_10, 10 * SR, 150 * SR, 10 * SR),
    ):
        N = len(pool)
        rows = []
        bucket_counts: dict[str, int] = {}
        n_unarch_useful = 0
        for i in range(N):
            name_a, wav_a = pool[i]
            name_b, wav_b = pool[(i + 1) % N]
            name_p, wav_p = pool[(i + 3) % N]
            stream_s, spans_s = join_crossfade(
                [wav_p[:p_n], wav_a[a1_off:a1_off + a_n], wav_b[bc_off:bc_off + b_n], wav_a[a2_off:a2_off + a_n]], fade_n
            )
            enc_s = chain.encode_wave(stream_s)
            c_spans = {
                "P": to_clean_frame_span(spans_s[0]),
                "A1": to_clean_frame_span(spans_s[1]),
                "B": to_clean_frame_span(spans_s[2]),
                "A2": to_clean_frame_span(spans_s[3]),
            }
            a2_f = max(c_spans["A2"][0], FIRST_OUTPUT + HORIZON)
            a1_end_f = c_spans["A1"][1] - 1
            res = eval_stream_bundle(chain, enc_s, cfg, c_spans, a2_f, "A1", is_seen=True, x1_end_frame=a1_end_f)
            ra = classify_route_a_bucket(res, c_spans, res["raw_all"]["writes"])
            ra["source_id"] = name_a
            rows.append(ra)
            bucket_counts[ra["bucket"]] = bucket_counts.get(ra["bucket"], 0) + 1
            if ra["unarchived_useful_state"]:
                n_unarch_useful += 1
        out[dom_name] = {
            "n_streams": len(rows),
            "bucket_counts": dict(sorted(bucket_counts.items())),
            "unarchived_useful_state_count": n_unarch_useful,
            "per_stream": rows,
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    assert REP_MANIFEST_PATH.exists(), f"Missing {REP_MANIFEST_PATH}! Run fetch_replication_sources.py first."
    rep_manifest = json.loads(REP_MANIFEST_PATH.read_text(encoding="utf-8"))
    music_entries = rep_manifest["music_new_sources"]
    demand_entries = rep_manifest["demand_new_sources"]

    # Step 1: Lock protocol BEFORE running any inference on new sources!
    music_combos = build_combo_plan(music_entries, "music_rep", MUSIC_OFFSETS)
    demand_combos = build_combo_plan(demand_entries, "demand_rep", DEMAND_OFFSETS)
    lock = write_protocol_lock(rep_manifest, music_combos, demand_combos)
    print(f"[LOCK] Pre-registered protocol written to {LOCK_OUT} (manifest_sha={lock['manifest_sha256'][:12]})", flush=True)

    device = configure_deterministic()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)

    # Step 2: Upgraded full-content unit tests on a dev stream (cc0_09 B=15s)
    old_manifest = build_manifest()
    dev_tracks = [load_wav_16k_mono(t["path"]) for t in old_manifest["w_real_cc0_music"]["tracks"] if t["split"] == "dev" and t["is_ge_60s"]]
    fade_n = int(round(FADE_SEC * SR))
    p_n = int(round(P_DUR_SEC * SR))
    a_n = int(round(A_DUR_SEC * SR))
    dev_test_wave, _ = join_crossfade([dev_tracks[3][:p_n], dev_tracks[0][5*SR:25*SR], dev_tracks[1][10*SR:25*SR], dev_tracks[0][50*SR:70*SR]], fade_n)
    unit_res = run_upgraded_unit_tests(chain, dev_test_wave, PRELOCKED_CONFIGS[0])
    print(f"[UNIT] Upgraded full-content unit tests PASSED: {unit_res}", flush=True)

    # Load all new audio waveforms
    music_wavs = [load_wav_16k_mono(e["path"]) for e in music_entries]
    demand_wavs = [load_wav_16k_mono(e["path"]) for e in demand_entries]

    report: dict[str, Any] = {
        "audit_version": "s71_3_independent_crossover_replication_v1",
        "protocol_lock_sha256": hashlib.sha256(LOCK_OUT.read_bytes()).hexdigest()[:16],
        "code_sha256_prefix": lock["code_sha256_prefix"],
        "unit_tests": unit_res,
        "structural_assertions": {
            "pre_final_seam_parity_checked": 0,
            "short_B_tail_seam_parity_checked": 0,
            "all_passed": True,
        },
        "results": {},
    }

    route_a_new: dict[str, Any] = {}

    for dom_name, combos, wavs, offsets in (
        ("music_rep", music_combos, music_wavs, MUSIC_OFFSETS),
        ("demand_rep", demand_combos, demand_wavs, DEMAND_OFFSETS),
    ):
        report["results"][dom_name] = {}
        # Pre-check B_15s vs B_5s exact tail & seam parity per combo
        tail_cache: dict[tuple[str, str], np.ndarray] = {}

        for b_key, b_dur in (("B15s", B_LONG_SEC), ("B5s", B_SHORT_SEC)):
            b_n = int(round(b_dur * SR))
            b_start_s = int(round((offsets["b_long"] + (B_LONG_SEC - b_dur)) * SR))
            p_s = int(round(offsets["p"] * SR))
            x1_s = int(round(offsets["x1"] * SR))
            x2_s = int(round(offsets["x2"] * SR))

            # Pre-encode all 4 streams per combo once
            encoded_combos = []
            for c in combos:
                wp = wavs[c["P_idx"]][p_s : p_s + p_n]
                wa1 = wavs[c["A_idx"]][x1_s : x1_s + a_n]
                wa2 = wavs[c["A_idx"]][x2_s : x2_s + a_n]
                wc1 = wavs[c["C_idx"]][x1_s : x1_s + a_n]
                wc2 = wavs[c["C_idx"]][x2_s : x2_s + a_n]
                wb = wavs[c["B_idx"]][b_start_s : b_start_s + b_n]

                if b_key == "B15s":
                    tail_cache[(c["combo_id"], "B_tail")] = wb[-int(round(B_SHORT_SEC * SR)):].copy()
                else:
                    assert np.array_equal(wb, tail_cache[(c["combo_id"], "B_tail")]), f"B5s != tail(B15s) on {c['combo_id']}"

                streams = {}
                for skey, s1, s1_name, s2, s2_name in (
                    ("AA", wa1, "A1", wa2, "A2"),
                    ("AC", wa1, "A1", wc2, "C2"),
                    ("CA", wc1, "C1", wa2, "A2"),
                    ("CC", wc1, "C1", wc2, "C2"),
                ):
                    wave, spans = join_crossfade([wp, s1, wb, s2], fade_n)
                    # Check exact clean-B-tail + B->target crossfade + target waveform parity (24.60s) between B15s and B5s!
                    seam_tail = wave[-(int(round((B_SHORT_SEC + A_DUR_SEC - 2 * FADE_SEC) * SR))):]
                    if b_key == "B15s":
                        tail_cache[(c["combo_id"], skey)] = seam_tail.copy()
                    else:
                        assert np.array_equal(seam_tail, tail_cache[(c["combo_id"], skey)]), f"Seam mismatch B5s vs B15s on {c['combo_id']} {skey}"
                        report["structural_assertions"]["short_B_tail_seam_parity_checked"] += 1

                    enc = chain.encode_wave(wave)
                    c_spans = {
                        "P": to_clean_frame_span(spans[0]),
                        s1_name: to_clean_frame_span(spans[1]),
                        "B": to_clean_frame_span(spans[2]),
                        s2_name: to_clean_frame_span(spans[3]),
                    }
                    tgt_f = max(c_spans[s2_name][0], FIRST_OUTPUT + HORIZON)
                    pre_seam_f = c_spans["B"][1]  # strictly before final crossfade begins!
                    streams[skey] = (enc, c_spans, tgt_f, pre_seam_f, s1_name, s2_name)

                # Verify bit-for-bit identical M2 prior across all 4 streams in combo
                p_ref = streams["AA"][0].prior
                for skey in ("AC", "CA", "CC"):
                    assert float(np.max(np.abs(p_ref - streams[skey][0].prior))) == 0.0
                encoded_combos.append((c, streams))

            report["results"][dom_name][b_key] = {}

            for cfg in PRELOCKED_CONFIGS:
                combo_rows = []
                route_a_rows = []
                for c, streams in encoded_combos:
                    halves = {}
                    for skey, is_seen in (("AA", True), ("AC", False), ("CA", False), ("CC", True)):
                        enc, c_spans, tgt_f, pre_seam_f, s1_name, s2_name = streams[skey]
                        x1_end_f = (c_spans[s1_name][1] - 1) if (is_seen and b_key == "B15s" and cfg.name == "W10_M5_R85") else None
                        halves[skey] = eval_stream_bundle(
                            chain, enc, cfg, c_spans, tgt_f, s1_name, is_seen=is_seen, x1_end_frame=x1_end_f
                        )

                    # Strict §71.3 #2 assertion: identical state/writes/snapshots before final crossfade for (AA==AC) and (CA==CC)!
                    pre_f_a = streams["AA"][3]
                    assert_full_internal_parity(halves["AA"]["raw_all"], halves["AC"]["raw_all"], upto_frame=pre_f_a)
                    pre_f_c = streams["CA"][3]
                    assert_full_internal_parity(halves["CA"]["raw_all"], halves["CC"]["raw_all"], upto_frame=pre_f_c)
                    report["structural_assertions"]["pre_final_seam_parity_checked"] += 2

                    # Route A archive accounting for primary B=15s W10
                    if b_key == "B15s" and cfg.name == "W10_M5_R85":
                        for skey in ("AA", "CC"):
                            enc, c_spans, tgt_f, _, s1_name, _ = streams[skey]
                            ra = classify_route_a_bucket(halves[skey], c_spans, halves[skey]["raw_all"]["writes"])
                            ra["combo_id"] = c["combo_id"]
                            ra["half"] = skey
                            ra["source_id"] = c["A"] if skey == "AA" else c["C"]
                            route_a_rows.append(ra)

                    # Combine 4 streams into ONE independent combo-level observation
                    win_names = list(halves["AA"]["windows"].keys())
                    combo_wins = {}
                    for wn in win_names:
                        aa, ac, ca, cc = (halves[k]["windows"][wn] for k in ("AA", "AC", "CA", "CC"))
                        g_seen = 0.5 * (aa["G_all"] + cc["G_all"])
                        g_unseen = 0.5 * (ca["G_all"] + ac["G_all"])
                        combo_wins[wn] = {
                            "mse_base_seen": round(0.5 * (aa["mse_base"] + cc["mse_base"]), 6),
                            "mse_all_seen": round(0.5 * (aa["mse_all"] + cc["mse_all"]), 6),
                            "mse_all_unseen": round(0.5 * (ca["mse_all"] + ac["mse_all"]), 6),
                            "mse_lat_seen": round(0.5 * (aa["mse_lat"] + cc["mse_lat"]), 6),
                            "mse_mask_seen": round(0.5 * (aa["mse_mask"] + cc["mse_mask"]), 6),
                            "mse_m10_seen": round(0.5 * (aa["mse_m10"] + cc["mse_m10"]), 6),
                            "G_seen": round(g_seen, 6),
                            "G_unseen": round(g_unseen, 6),
                            "DiD": round(g_seen - g_unseen, 6),
                            "mask_drop": round(0.5 * (aa["mask_drop"] + cc["mask_drop"]), 6),
                            "all_vs_lat": round(0.5 * (aa["all_vs_lat"] + cc["all_vs_lat"]), 6),
                            "invoke_rate_seen": round(0.5 * (aa["invoked"]["invoke_rate"] + cc["invoked"]["invoke_rate"]), 4),
                            "invoke_rate_unseen": round(0.5 * (ca["invoked"]["invoke_rate"] + ac["invoked"]["invoke_rate"]), 4),
                        }

                    # Strip heavy raw_all before storing in JSON
                    halves_clean = {}
                    for skey in ("AA", "AC", "CA", "CC"):
                        h = dict(halves[skey])
                        h.pop("raw_all", None)
                        halves_clean[skey] = h

                    combo_rows.append({
                        "combo_id": c["combo_id"],
                        "A": c["A"],
                        "C": c["C"],
                        "P": c["P"],
                        "B": c["B"],
                        "mean_active_cands_life": round(float(np.mean([halves_clean[k]["compute_cost"]["mean_active_cands_life"] for k in ("AA", "AC", "CA", "CC")])), 4),
                        "mean_active_cands_p02": round(float(np.mean([halves_clean[k]["compute_cost"]["mean_active_cands_p02"] for k in ("AA", "AC", "CA", "CC")])), 4),
                        "max_active_cands": max(halves_clean[k]["compute_cost"]["max_active_cands"] for k in ("AA", "AC", "CA", "CC")),
                        "windows": combo_wins,
                        "halves": halves_clean,
                    })

                summary = summarize_combos(combo_rows)
                report["results"][dom_name][b_key][cfg.name] = {
                    "summary": summary,
                    "per_combo": combo_rows,
                }
                p02 = summary["windows"]["primary_0_2s"]
                print(
                    f"[{dom_name} {b_key} {cfg.name}] L1_pass={summary['layer1_pass']} L2={summary['layer2_status']}(opp={summary['layer2_opportunity_count']}) "
                    f"| base={p02['mse_base_seen']:.5f} all={p02['mse_all_seen']:.5f} lat={p02['mse_lat_seen']:.5f} m10={p02['mse_m10_seen']:.5f} "
                    f"| Gs={p02['G_seen_mean']:+.5f}({p02['G_seen_wtl']}) Gu={p02['G_unseen_mean']:+.5f} DiD={p02['DiD_mean']:+.5f}({p02['DiD_wtl']}) mdrop={p02['mask_drop_mean']:+.5f}",
                    flush=True,
                )

                if b_key == "B15s" and cfg.name == "W10_M5_R85":
                    bc: dict[str, int] = {}
                    n_un = 0
                    for ra in route_a_rows:
                        bc[ra["bucket"]] = bc.get(ra["bucket"], 0) + 1
                        if ra["unarchived_useful_state"]:
                            n_un += 1
                    route_a_new[f"{dom_name}_B15s_seen_halves"] = {
                        "n_streams": len(route_a_rows),
                        "bucket_counts": dict(sorted(bc.items())),
                        "unarchived_useful_state_count": n_un,
                        "per_stream": route_a_rows,
                    }

    # Step 3: Route A archive accounting on old dev streams (kept strictly separate from new replication!)
    print("\n[ROUTE A] Running read-only archive accounting on old dev streams (B=15s, W10)...", flush=True)
    route_a_old = run_route_a_on_old_dev(chain, PRELOCKED_CONFIGS[0])
    route_a_report = {
        "audit_version": "s71_3_route_a_archive_accounting_v1",
        "config": PRELOCKED_CONFIGS[0].__dict__,
        "b_dur_sec": B_LONG_SEC,
        "old_dev_separate": route_a_old,
        "new_replication_separate": route_a_new,
    }

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    AUDIT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    ROUTE_A_OUT.write_text(json.dumps(route_a_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL DONE in {report['elapsed_sec']}s! Wrote {AUDIT_OUT} and {ROUTE_A_OUT}", flush=True)


if __name__ == "__main__":
    main()
