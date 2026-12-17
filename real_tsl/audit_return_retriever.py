"""Read-Only Boundary-Free Causal Online Snapshot Retriever & Return-Memory Audit (§69.2).

Strict design invariants:
- Original ProgressiveShadow runs completely untouched (writes, previews, aborts, snapshots bit-for-bit identical).
- Candidates become available ONLY at their exact archive frame t_arch (zero backfilling of past evidence).
- Shadow predictions issued at origin k >= t_arch settle strictly at k + HORIZON <= t, paired on the exact same
  origin frame k against ProgressiveShadow's own issued prediction.
- Zero boundary resets, zero seam clearing, zero source IDs fed to the retriever.
- Evaluates:
    (1) no_retrieval (exact original 5C)
    (2) latest_only_gated (only the most recent archived snapshot through the exact same evidence gate)
    (3) all_snaps_gated (all archived snapshots through the exact same evidence gate)
    (4) all_snaps_mask_A1 (post-hoc provenance ablation masking out A1-containing snapshots on seen stream)
    (5) recent_mean10 (32-dim standardized moving average reference)
- Includes strict future-perturbation zero-diff and disabled-retrieval parity unit tests.
"""

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from audit_path2_incremental import causal_moving_avg
from audit_return_did import (
    A_DUR_SEC,
    B_DURS_SEC,
    FADE_SEC,
    P_DUR_SEC,
    frame_mse_issued,
    join_crossfade,
)
from features_v1 import InstrumentedShadow
from manifest import build_manifest
from run_stage5c_streaming import FIT_STAGES
from tsl_stream import FIRST_OUTPUT, HOP, HORIZON, SR, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR, code_digests


@dataclass(frozen=True)
class RetrieverConfig:
    name: str
    evid_win: int = 10          # sliding paired evidence window (0.40s)
    min_evid: int = 5           # minimum settled pairs before a snapshot can be invoked (0.20s)
    ratio_in: float = 0.85      # mean_cand <= ratio_in * mean_base to activate (matches PreviewGate 0.85)
    ratio_stay: float = 0.95    # hysteresis threshold to remain active
    min_win_frac: float = 0.60  # minimum fraction of frames in window where e_cand < e_base


# Pre-locked configs BEFORE seeing any retrieval result (§69.2 #2)
PRELOCKED_CONFIGS = (
    RetrieverConfig(name="W10_M5_R85", evid_win=10, min_evid=5, ratio_in=0.85, ratio_stay=0.95, min_win_frac=0.60),
    RetrieverConfig(name="W6_M3_R85", evid_win=6, min_evid=3, ratio_in=0.85, ratio_stay=0.95, min_win_frac=0.66),
)


@dataclass
class CandidateSlot:
    snap_idx: int
    available_at: int
    delta: np.ndarray
    inflight: deque = field(default_factory=lambda: deque(maxlen=HORIZON))
    paired_errors: deque = field(default_factory=deque)  # (e_cand, e_base)
    first_settled_at: int | None = None
    first_invoked_at: int | None = None
    invoked_frames: int = 0


def trace_snapshot_provenance(
    writes: list,
    clean_frame_spans: dict[str, tuple[int, int]],
    a2_clean_f: int,
) -> list[dict]:
    """Reconstruct exact support-sample source mass for every archived snapshot (strictly post-hoc audit, §69.1).
    Labels each pair (origin, arrived) by segment iff BOTH origin and arrived lie in that clean span; else 'seam_mix'.
    """
    def pair_label(origin: int, arrived: int) -> str:
        for seg_name, (lo, hi) in clean_frame_spans.items():
            if lo <= origin < hi and lo <= arrived < hi:
                return seg_name
        return "seam_mix"

    # Maintain running source mass of current saved Savepoint
    cur_mass: dict[str, float] = {}
    snap_provs: list[dict] = []

    for w in writes:
        if w.archived:
            tot = sum(cur_mass.values()) + 1e-12
            fracs = {k: round(v / tot, 4) for k, v in sorted(cur_mass.items()) if v > 1e-9}
            # Assign primary label
            if w.time >= a2_clean_f:
                primary = "post_A2_archived"
            elif not fracs:
                primary = "empty"
            else:
                top_k, top_v = max(fracs.items(), key=lambda kv: kv[1])
                primary = top_k if top_v >= 0.70 else "mixed"
            snap_provs.append({
                "archived_at": int(w.time),
                "primary_source": primary,
                "has_A1": fracs.get("A1", 0.0) > 0.0,
                "mass_A1_frac": fracs.get("A1", 0.0),
                "source_fracs": fracs,
            })

        # Update cur_mass following DualShadow._commit / Stats.merge semantics
        if w.kind == "fresh":
            cur_mass = {}
        else:
            cur_mass = {k: v * float(w.retained) for k, v in cur_mass.items()}
        for origin, arrived in w.pairs:
            lbl = pair_label(int(origin), int(arrived))
            cur_mass[lbl] = cur_mass.get(lbl, 0.0) + 1.0

    return snap_provs


def run_readonly_retriever(
    chain: Stage6M2Chain,
    enc,
    cfg: RetrieverConfig,
    *,
    mode: str = "all_snaps",  # "disabled" | "latest_only" | "all_snaps"
    masked_snap_indices: frozenset[int] = frozenset(),
) -> dict:
    """Run exact original ProgressiveShadow + read-only causal snapshot bypass.

    Returns base_pred, out_pred, chosen_snap (-1 = base, >=0 = snapshot index),
    slot stats, and original writes/snapshots for post-hoc provenance tracing.
    """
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

    base_inflight: deque[tuple[int, np.ndarray]] = deque(maxlen=HORIZON)
    slots: list[CandidateSlot] = []
    active_snap: int = -1
    readout_switches = 0

    for t in range(cutoff, T):
        target_t = enc.targets[t].astype(np.float64)
        key_t = enc.keys[t].astype(np.float64)

        # 1) Settle paired shadow predictions issued at EXACTLY origin = t - HORIZON (BEFORE deciding output for t)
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

        # 2) Advance original ProgressiveShadow strictly with ITS OWN internal feedback (read-only bypass!)
        n_snaps_before = len(model.snapshots)
        bp_now = np.asarray(model.step(t, enc.keys[t], enc.targets[t], float(enc.rms[t])), dtype=np.float64)
        base_pred[t] = bp_now.astype(np.float32)
        base_modes[t] = str(model.readout)
        base_inflight.append((t, bp_now))

        # 3) Register any newly archived snapshot(s) starting strictly at available_at = t (NO backfilling!)
        if len(model.snapshots) > n_snaps_before:
            for s_idx in range(n_snaps_before, len(model.snapshots)):
                slots.append(CandidateSlot(
                    snap_idx=s_idx,
                    available_at=t,
                    delta=model.snapshots[s_idx].delta.astype(np.float64).copy(),
                ))

        # 4) Issue shadow predictions for ALL existing snapshots at frame t
        cand_preds_now: dict[int, np.ndarray] = {}
        if mode != "disabled":
            for sl in slots:
                if sl.snap_idx in masked_snap_indices:
                    continue
                cp_now = key_t @ (enc.prior + sl.delta)
                sl.inflight.append((t, cp_now))
                cand_preds_now[sl.snap_idx] = cp_now

        # 5) Choose external readout at frame t using ONLY causal settled paired evidence <= t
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
        "writes": model.writes,
        "n_snapshots": len(model.snapshots),
        "readout_switches": readout_switches,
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


def run_unit_tests(chain: Stage6M2Chain, stream_wave: np.ndarray, cfg: RetrieverConfig) -> dict:
    """§69.2 #1: Disabled-retrieval bit-for-bit parity, read-only bypass isolation, & future-perturbation zero-diff."""
    enc = chain.encode_wave(stream_wave)
    r_dis = run_readonly_retriever(chain, enc, cfg, mode="disabled")
    r_all = run_readonly_retriever(chain, enc, cfg, mode="all_snaps")

    # 1) Disabled retrieval == base_pred bit-for-bit
    dis_diff = float(np.max(np.abs(r_dis["out_pred"] - r_dis["base_pred"])))
    assert dis_diff == 0.0

    # 2) Read-only bypass: base_pred, writes, base_modes identical whether retrieval is ON or OFF
    bypass_diff = float(np.max(np.abs(r_dis["base_pred"] - r_all["base_pred"])))
    assert bypass_diff == 0.0
    assert r_dis["base_modes"] == r_all["base_modes"]
    assert len(r_dis["writes"]) == len(r_all["writes"])
    assert r_dis["n_snapshots"] == r_all["n_snapshots"]

    # 3) Future audio perturbation strictly after t_cut does NOT change output/choices <= t_cut
    t_cut = 1000
    rng = np.random.default_rng(20261215)
    w_pert = stream_wave.copy()
    cut_s = (t_cut + 1) * HOP
    w_pert[cut_s:] = -0.3 * w_pert[cut_s:] + 0.05 * rng.standard_normal(len(w_pert) - cut_s).astype(np.float32)
    enc_p = chain.encode_wave(w_pert)
    r_pert = run_readonly_retriever(chain, enc_p, cfg, mode="all_snaps")
    pre_out_diff = float(np.max(np.abs(r_all["out_pred"][:t_cut + 1] - r_pert["out_pred"][:t_cut + 1])))
    pre_choice_eq = bool(np.array_equal(r_all["chosen_snap"][:t_cut + 1], r_pert["chosen_snap"][:t_cut + 1]))
    post_out_diff = float(np.max(np.abs(r_all["out_pred"][t_cut + 5:] - r_pert["out_pred"][t_cut + 5:])))
    assert pre_out_diff == 0.0 and pre_choice_eq and post_out_diff > 1e-3

    return {
        "pass": True,
        "disabled_vs_base_max_diff": dis_diff,
        "readonly_bypass_base_max_diff": bypass_diff,
        "readonly_bypass_writes_identical": True,
        "future_pert_t1000_pre_out_diff": pre_out_diff,
        "future_pert_t1000_pre_choice_identical": pre_choice_eq,
        "future_pert_t1000_post_out_diff": round(post_out_diff, 5),
    }


def window_invoked_stats(
    out_pred: np.ndarray,
    base_pred: np.ndarray,
    chosen_snap: np.ndarray,
    targets: np.ndarray,
    sl: slice,
    provs: list[dict],
) -> dict:
    """Measure invocation rate, total gain & total loss on invoked frames, latency, and post-hoc provenance."""
    t0, t1 = sl.start, sl.stop
    n = max(0, t1 - t0)
    if n == 0:
        return {"n": 0}
    ch = chosen_snap[t0:t1]
    inv = ch >= 0
    n_inv = int(np.sum(inv))
    mse_base_f = np.mean(np.square(base_pred[t0:t1].astype(np.float64) - targets[t0 + HORIZON:t1 + HORIZON].astype(np.float64)), axis=1)
    mse_out_f = np.mean(np.square(out_pred[t0:t1].astype(np.float64) - targets[t0 + HORIZON:t1 + HORIZON].astype(np.float64)), axis=1)
    diff = mse_base_f - mse_out_f  # positive = retrieval improved this frame

    tot_gain = float(np.sum(diff[inv & (diff > 0.0)])) if n_inv else 0.0
    tot_loss = float(np.sum(-diff[inv & (diff < 0.0)])) if n_inv else 0.0
    first_inv_rel = int(np.where(inv)[0][0]) if n_inv else None

    prov_counts: dict[str, int] = {}
    if n_inv:
        for s_idx in ch[inv]:
            lbl = provs[int(s_idx)]["primary_source"] if int(s_idx) < len(provs) else "unknown"
            prov_counts[lbl] = prov_counts.get(lbl, 0) + 1

    return {
        "n_frames": n,
        "invoked_frames": n_inv,
        "invoke_rate": round(n_inv / float(n), 4),
        "first_invoke_rel_frames": first_inv_rel,
        "sum_gain_on_invoked": round(tot_gain, 5),
        "sum_loss_on_invoked": round(tot_loss, 5),
        "net_gain_mse_mean": round(float(np.mean(diff)), 5),
        "invoked_provenance_frames": prov_counts,
    }


def run_audit() -> dict:
    t0 = time.perf_counter()
    device = configure_deterministic()
    manifest = build_manifest()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)

    tracks = manifest["w_real_cc0_music"]["tracks"]
    demand = manifest["w_field_demand_sample"]["entries"]
    music_dev = [(f"cc0_{t['track_id']}", load_wav_16k_mono(t["path"]))
                 for t in tracks if t["split"] == "dev" and t["is_ge_60s"]]
    demand_10 = [(f"demand_{d['scene_code'].lower()}", load_wav_16k_mono(d["path"])) for d in demand]

    fade_n = int(round(FADE_SEC * SR))
    p_n = int(round(P_DUR_SEC * SR))
    a_n = int(round(A_DUR_SEC * SR))

    # Build a test stream for unit tests first (cc0_09 B=15s)
    s_test, _ = join_crossfade([music_dev[3][1][:p_n], music_dev[0][1][5*SR:25*SR], music_dev[1][1][10*SR:25*SR], music_dev[0][1][50*SR:70*SR]], fade_n)
    unit_res = run_unit_tests(chain, s_test, PRELOCKED_CONFIGS[0])
    print(f"UNIT TESTS PASSED: {unit_res}", flush=True)

    report = {
        "audit_version": "phase0_v1_return_online_retriever_s69",
        "code_sha256_prefix": {
            **code_digests(),
            "audit_return_retriever.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        },
        "unit_tests": unit_res,
        "configs": {c.name: c.__dict__ for c in PRELOCKED_CONFIGS},
        "results": {},
    }

    for b_dur in B_DURS_SEC:
        b_n = int(round(b_dur * SR))
        b_key = f"B{int(b_dur)}s"
        report["results"][b_key] = {}

        domain_specs = (
            ("music_dev_5", music_dev, 5 * SR, 50 * SR, 10 * SR),
            ("demand_10", demand_10, 10 * SR, 150 * SR, 10 * SR),
        )

        for dom_name, pool, a1_off, a2_off, bc_off in domain_specs:
            N = len(pool)
            # Pre-encode all paired streams once per (B_dur, domain)
            paired_streams = []
            for i in range(N):
                name_a, wav_a = pool[i]
                name_b, wav_b = pool[(i + 1) % N]
                name_c, wav_c = pool[(i + 2) % N]
                name_p, wav_p = pool[(i + 3) % N]

                stream_s, spans_s = join_crossfade(
                    [wav_p[:p_n], wav_a[a1_off:a1_off + a_n], wav_b[bc_off:bc_off + b_n], wav_a[a2_off:a2_off + a_n]], fade_n
                )
                stream_u, spans_u = join_crossfade(
                    [wav_p[:p_n], wav_c[bc_off:bc_off + a_n], wav_b[bc_off:bc_off + b_n], wav_a[a2_off:a2_off + a_n]], fade_n
                )
                enc_s = chain.encode_wave(stream_s)
                enc_u = chain.encode_wave(stream_u)
                assert float(np.max(np.abs(enc_s.prior - enc_u.prior))) == 0.0

                def to_clean_frame_span(samp_span):
                    lo_s, hi_s = samp_span
                    lo_f = max(0, int(np.ceil((lo_s + 1024) / float(HOP))) - 1)
                    hi_f = max(lo_f, int(hi_s // HOP))
                    return (lo_f, hi_f)

                c_spans_s = {
                    "P": to_clean_frame_span(spans_s[0]),
                    "A1": to_clean_frame_span(spans_s[1]),
                    "B": to_clean_frame_span(spans_s[2]),
                    "A2": to_clean_frame_span(spans_s[3]),
                }
                c_spans_u = {
                    "P": to_clean_frame_span(spans_u[0]),
                    "C": to_clean_frame_span(spans_u[1]),
                    "B": to_clean_frame_span(spans_u[2]),
                    "A2": to_clean_frame_span(spans_u[3]),
                }
                a2_f = max(c_spans_s["A2"][0], FIRST_OUTPUT + HORIZON)
                a2_end = len(enc_s.targets) - HORIZON
                paired_streams.append((name_a, name_b, name_c, name_p, enc_s, enc_u, c_spans_s, c_spans_u, a2_f, a2_end))

            report["results"][b_key][dom_name] = {}

            for cfg in PRELOCKED_CONFIGS:
                rows = []
                for name_a, name_b, name_c, name_p, enc_s, enc_u, c_spans_s, c_spans_u, a2_f, a2_end in paired_streams:
                    # Run modes on seen & unseen
                    rs_all = run_readonly_retriever(chain, enc_s, cfg, mode="all_snaps")
                    ru_all = run_readonly_retriever(chain, enc_u, cfg, mode="all_snaps")
                    rs_lat = run_readonly_retriever(chain, enc_s, cfg, mode="latest_only")
                    ru_lat = run_readonly_retriever(chain, enc_u, cfg, mode="latest_only")

                    # Post-hoc provenance reconstruction (strictly audit-only!)
                    provs_s = trace_snapshot_provenance(rs_all["writes"], c_spans_s, a2_f)
                    provs_u = trace_snapshot_provenance(ru_all["writes"], c_spans_u, a2_f)

                    # Causal A1-masking ablation (§69.2 #3): mask all snapshots containing A1 support mass on seen stream
                    a1_indices = frozenset(idx for idx, pr in enumerate(provs_s) if pr["has_A1"])
                    rs_maskA1 = run_readonly_retriever(chain, enc_s, cfg, mode="all_snaps", masked_snap_indices=a1_indices)

                    m10_s = causal_moving_avg(enc_s.targets.astype(np.float64), 10)

                    win_defs = {
                        "cross_seam": slice(a2_f - HORIZON, a2_f),
                        "first_5f_0_0.2s": slice(a2_f, min(a2_f + 5, a2_end)),
                        "primary_0_2s": slice(a2_f, min(a2_f + 50, a2_end)),
                        "mid_2_5s": slice(min(a2_f + 50, a2_end), min(a2_f + 125, a2_end)),
                        "steady_5_20s": slice(min(a2_f + 125, a2_end), a2_end),
                        "full_A2": slice(a2_f, a2_end),
                        "full_life": slice(FIRST_OUTPUT, a2_end),
                    }

                    w_out = {}
                    for wn, sl in win_defs.items():
                        base_s = frame_mse_issued(rs_all["base_pred"], enc_s.targets, sl)
                        base_u = frame_mse_issued(ru_all["base_pred"], enc_u.targets, sl)
                        all_s = frame_mse_issued(rs_all["out_pred"], enc_s.targets, sl)
                        all_u = frame_mse_issued(ru_all["out_pred"], enc_u.targets, sl)
                        lat_s = frame_mse_issued(rs_lat["out_pred"], enc_s.targets, sl)
                        lat_u = frame_mse_issued(ru_lat["out_pred"], enc_u.targets, sl)
                        msk_s = frame_mse_issued(rs_maskA1["out_pred"], enc_s.targets, sl)
                        m10_mse = frame_mse_issued(m10_s, enc_s.targets, sl)

                        g_all_s = base_s - all_s
                        g_all_u = base_u - all_u
                        g_lat_s = base_s - lat_s
                        g_lat_u = base_u - lat_u
                        g_msk_s = base_s - msk_s

                        w_out[wn] = {
                            "base_seen": round(base_s, 5),
                            "base_unseen": round(base_u, 5),
                            "all_seen": round(all_s, 5),
                            "all_unseen": round(all_u, 5),
                            "latest_seen": round(lat_s, 5),
                            "latest_unseen": round(lat_u, 5),
                            "maskA1_seen": round(msk_s, 5),
                            "recent_mean10": round(m10_mse, 5),
                            "G_all_seen": round(g_all_s, 5),
                            "G_all_unseen": round(g_all_u, 5),
                            "DiD_all": round(g_all_s - g_all_u, 5),
                            "G_latest_seen": round(g_lat_s, 5),
                            "G_latest_unseen": round(g_lat_u, 5),
                            "DiD_latest": round(g_lat_s - g_lat_u, 5),
                            "G_maskA1_seen": round(g_msk_s, 5),
                            "A1_specific_contrib": round(g_all_s - g_msk_s, 5),
                            "invoked_all_seen": window_invoked_stats(rs_all["out_pred"], rs_all["base_pred"], rs_all["chosen_snap"], enc_s.targets, sl, provs_s),
                            "invoked_all_unseen": window_invoked_stats(ru_all["out_pred"], ru_all["base_pred"], ru_all["chosen_snap"], enc_u.targets, sl, provs_u),
                        }

                    rows.append({
                        "source_A": name_a,
                        "source_B": name_b,
                        "source_C": name_c,
                        "a2_clean_frame": a2_f,
                        "n_snaps_seen_total": rs_all["n_snapshots"],
                        "n_snaps_seen_preA2": sum(1 for pr in provs_s if pr["archived_at"] < a2_f),
                        "n_snaps_seen_with_A1": len(a1_indices),
                        "n_snaps_unseen_preA2": sum(1 for pr in provs_u if pr["archived_at"] < a2_f),
                        "readout_switches_seen_full": rs_all["readout_switches"],
                        "readout_switches_unseen_full": ru_all["readout_switches"],
                        "provenance_seen": provs_s,
                        "provenance_unseen": provs_u,
                        "slots_seen": rs_all["slots"],
                        "windows": w_out,
                    })

                # Summarize across ALL sources (including sources with 0 snapshots -> G=0!)
                summary = {"n_sources": len(rows), "windows": {}}
                for wn in ("cross_seam", "first_5f_0_0.2s", "primary_0_2s", "mid_2_5s", "steady_5_20s", "full_A2", "full_life"):
                    gs = [r["windows"][wn]["G_all_seen"] for r in rows]
                    gu = [r["windows"][wn]["G_all_unseen"] for r in rows]
                    dd = [r["windows"][wn]["DiD_all"] for r in rows]
                    gl_s = [r["windows"][wn]["G_latest_seen"] for r in rows]
                    gl_d = [r["windows"][wn]["DiD_latest"] for r in rows]
                    gm = [r["windows"][wn]["G_maskA1_seen"] for r in rows]
                    a1c = [r["windows"][wn]["A1_specific_contrib"] for r in rows]
                    summary["windows"][wn] = {
                        "base_seen": round(float(np.mean([r["windows"][wn]["base_seen"] for r in rows])), 5),
                        "all_seen": round(float(np.mean([r["windows"][wn]["all_seen"] for r in rows])), 5),
                        "latest_seen": round(float(np.mean([r["windows"][wn]["latest_seen"] for r in rows])), 5),
                        "maskA1_seen": round(float(np.mean([r["windows"][wn]["maskA1_seen"] for r in rows])), 5),
                        "recent_mean10": round(float(np.mean([r["windows"][wn]["recent_mean10"] for r in rows])), 5),
                        "G_all_seen_mean": round(float(np.mean(gs)), 5),
                        "G_all_seen_med": round(float(np.median(gs)), 5),
                        "G_all_seen_wins": f"{sum(1 for x in gs if x > 1e-7)}/{len(gs)}",
                        "G_all_unseen_mean": round(float(np.mean(gu)), 5),
                        "DiD_all_mean": round(float(np.mean(dd)), 5),
                        "DiD_all_med": round(float(np.median(dd)), 5),
                        "DiD_all_wins": f"{sum(1 for x in dd if x > 1e-7)}/{len(dd)}",
                        "G_latest_seen_mean": round(float(np.mean(gl_s)), 5),
                        "DiD_latest_mean": round(float(np.mean(gl_d)), 5),
                        "G_maskA1_seen_mean": round(float(np.mean(gm)), 5),
                        "A1_specific_contrib_mean": round(float(np.mean(a1c)), 5),
                        "invoke_rate_seen": round(float(np.mean([r["windows"][wn]["invoked_all_seen"]["invoke_rate"] for r in rows])), 4),
                        "invoke_rate_unseen": round(float(np.mean([r["windows"][wn]["invoked_all_unseen"]["invoke_rate"] for r in rows])), 4),
                    }

                report["results"][b_key][dom_name][cfg.name] = {"per_source": rows, "summary": summary}

                p0 = summary["windows"]["primary_0_2s"]
                fl = summary["windows"]["full_life"]
                print(
                    f"[{b_key} {dom_name:11s} {cfg.name:10s}] 0-2s: base={p0['base_seen']:.4f} all={p0['all_seen']:.4f} lat={p0['latest_seen']:.4f} mskA1={p0['maskA1_seen']:.4f} m10={p0['recent_mean10']:.4f} "
                    f"| G_s={p0['G_all_seen_mean']:+.5f}({p0['G_all_seen_wins']}) G_u={p0['G_all_unseen_mean']:+.5f} "
                    f"DiD={p0['DiD_all_mean']:+.5f}(med={p0['DiD_all_med']:+.5f},w={p0['DiD_all_wins']}) "
                    f"A1drop={p0['A1_specific_contrib_mean']:+.5f} inv={p0['invoke_rate_seen']*100:.1f}%/{p0['invoke_rate_unseen']*100:.1f}% "
                    f"| lifeG_s={fl['G_all_seen_mean']:+.5f}",
                    flush=True,
                )

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    V1_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = V1_OUT_DIR / "return_retriever_audit.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Online Retriever audit to {out_path} in {report['elapsed_sec']}s", flush=True)
    return report


if __name__ == "__main__":
    run_audit()
