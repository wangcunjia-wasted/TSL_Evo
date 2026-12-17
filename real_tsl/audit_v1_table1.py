"""Phase 0 World v1 Table 1: 4-column decomposition ladder (v0 -> v1a EMA -> v1b quiet -> v1c priced),
0.5x vs 1.0x unclipped gain sensitivity, common-60s & full-length endurance simple baselines + approx_dp_ref (§59-§61).
"""

from dataclasses import asdict, replace
import json
from pathlib import Path
import time
import numpy as np

from manifest import build_manifest
from tsl_stream import HOP, SR
from wiring_v1 import V1_OUT_DIR, code_digests
from world_v1 import (
    WorldConfigV1,
    breakeven_active_frames,
    calibrate_c_run_from_train_sources,
    compute_causal_supply_v1,
    simulate_policy_v1,
    solve_approx_dp_ref,
    verify_approx_dp_accuracy,
)
from tsl_stream import load_wav_16k_mono


COMMON_60S_SAMPLES = 60 * SR
DEMAND_60S_STARTS_SEC = (0, 120, 240)  # §60.1 & §61.1: 3 non-overlapping predetermined 60s windows
WARMUP_LIST = (20, 10, 30)             # Primary W20; sensitivity W10, W30


def frame_ms_from_wave(wave: np.ndarray) -> np.ndarray:
    n_frames = len(wave) // HOP
    usable = wave[:n_frames * HOP].reshape(n_frames, HOP).astype(np.float64)
    return np.mean(usable * usable, axis=1)


def slice_wave_60s(wave: np.ndarray, start_sec: int) -> np.ndarray:
    s0 = start_sec * SR
    s1 = s0 + COMMON_60S_SAMPLES
    if s1 > len(wave):
        raise ValueError(f"Wave too short ({len(wave)/SR:.2f}s) for [{start_sec}, {start_sec+60}]s")
    return wave[s0:s1].copy()


def fast_live_net_hysteresis(sup: np.ndarray, lms: np.ndarray, ts: float, tp: float, cfg: WorldConfigV1) -> float:
    """Exact replica of simulate_policy_v1 live net_energy for fast threshold grid search (zero behavior change)."""
    W = cfg.warmup_frames
    r_cap, r_keep, h_rate = cfg.r_cap, 1.0 - cfg.r_leak, cfg.harvest_rate
    c_base, c_start, c_warm, c_run = cfg.c_base, cfg.c_start, cfg.c_warm, cfg.c_run
    sf = cfg.start_frame
    mode = 0
    r_val = 0.0
    energy = cfg.e_init
    T = len(sup)
    for t in range(T):
        r_avail = r_val * r_keep + float(sup[t])
        if r_avail > r_cap:
            r_avail = r_cap
        if t < sf:
            r_val = r_avail
            continue
        cmd = 1 if (lms[t] >= ts if mode == 0 else lms[t] >= tp) else 0
        if mode == 0:
            if cmd:
                energy -= c_start + c_warm
                mode = W if W == 1 else (W - 1)
            else:
                energy -= c_base
        elif mode < W:
            if cmd:
                energy -= c_warm
                mode = W if mode == 1 else (mode - 1)
            else:
                energy -= c_base
                mode = 0
        else:
            if cmd:
                h = r_avail if r_avail < h_rate else h_rate
                r_avail -= h
                energy += h - c_run
            else:
                energy -= c_base
                mode = 0
        r_val = r_avail
        if energy <= 0.0:
            return float(energy - cfg.e_init)
    return float(energy - cfg.e_init)


def fit_raw_loudness_quantiles(train_source_segs: list[list[tuple[np.ndarray, np.ndarray]]], cfg: WorldConfigV1) -> dict:
    """§61.1: Fit raw per-frame log_ms threshold (with hysteresis noted) on train recordings ONLY."""
    pre = [
        [(np.log(np.maximum(ms, 0.0) + 1e-12), sup) for ms, sup in segs]
        for segs in train_source_segs
    ]
    all_log_ms = np.concatenate([lms[cfg.start_frame:] for segs in pre for lms, _ in segs])
    q_starts = (0.55, 0.70, 0.80, 0.88, 0.94)
    q_stops = (0.35, 0.55, 0.70, 0.82)
    vals_start = [(q, float(np.quantile(all_log_ms, q))) for q in q_starts]
    vals_stop = [(q, float(np.quantile(all_log_ms, q))) for q in q_stops]

    best_score = -1e18
    best = {"q_start": 0.80, "q_stop": 0.55, "th_start": vals_start[2][1], "th_stop": vals_stop[1][1]}
    for qs, ts in vals_start:
        for qp, tp in vals_stop:
            if qp > qs:
                continue
            src_means = [
                float(np.mean([fast_live_net_hysteresis(sup, lms, ts, tp, cfg) for lms, sup in segs]))
                for segs in pre
            ]
            sc = float(np.mean(src_means))
            if sc > best_score:
                best_score = sc
                best = {"q_start": qs, "q_stop": qp, "th_start": round(ts, 5), "th_stop": round(tp, 5)}
    return best


def eval_simple_segment(ms: np.ndarray, cfg: WorldConfigV1, loud_cfg: dict) -> dict:
    st = compute_causal_supply_v1(ms, cfg)
    lms = np.log(np.maximum(ms, 0.0) + 1e-12)
    ts, tp = loud_cfg["th_start"], loud_cfg["th_stop"]

    r_rest = simulate_policy_v1(st.supply, cfg, lambda t, m, r: 0)
    r_on = simulate_policy_v1(st.supply, cfg, lambda t, m, r: 1)
    r_loud = simulate_policy_v1(
        st.supply, cfg,
        lambda t, m, r: 1 if (lms[t] >= ts if m == 0 else lms[t] >= tp) else 0,
    )
    dp = solve_approx_dp_ref(st.supply, cfg, n_r=26)
    r_dp = simulate_policy_v1(st.supply, cfg, dp.policy)

    sf = cfg.start_frame
    return {
        "frames": len(ms),
        "mean_supply": round(float(np.mean(st.supply[sf:])), 4),
        "floor_trigger_rate": round(float(np.mean(st.floor_triggered[sf:])), 4),
        "quiet_le_thresh_rate": round(float(np.mean(st.quiet_le_thresh[sf:])), 4),
        "mean_gate_quiet": round(float(np.mean(st.gate_quiet[sf:])), 4),
        "always_rest": {
            "net": round(r_rest.net_energy, 3),
            "full_unclipped_net": round(r_rest.full_run_unclipped_net, 3),
            "alive": int(r_rest.alive),
            "alive_sec": r_rest.alive_sec,
            "surv_frac": round(r_rest.survival_frac, 4),
        },
        "always_on": {
            "net": round(r_on.net_energy, 3),
            "full_unclipped_net": round(r_on.full_run_unclipped_net, 3),
            "mean_active_harvest": round(r_on.full_run_mean_active_harvest, 4),
            "alive": int(r_on.alive),
            "alive_sec": r_on.alive_sec,
            "surv_frac": round(r_on.survival_frac, 4),
        },
        "current_loudness_raw": {
            "net": round(r_loud.net_energy, 3),
            "full_unclipped_net": round(r_loud.full_run_unclipped_net, 3),
            "alive": int(r_loud.alive),
            "alive_sec": r_loud.alive_sec,
            "surv_frac": round(r_loud.survival_frac, 4),
            "startups": r_loud.startups,
            "false_starts": r_loud.false_starts,
        },
        "approx_dp_ref": {
            "net": round(r_dp.net_energy, 3),
            "full_unclipped_net": round(r_dp.full_run_unclipped_net, 3),
            "alive": int(r_dp.alive),
            "alive_sec": r_dp.alive_sec,
            "surv_frac": round(r_dp.survival_frac, 4),
            "startups": r_dp.startups,
            "active_frac": round(r_dp.active_frac, 4),
        },
    }


def avg_simple(rows: list[dict]) -> dict:
    out = {
        "mean_supply": round(float(np.mean([r["mean_supply"] for r in rows])), 4),
        "floor_trigger_rate": round(float(np.mean([r["floor_trigger_rate"] for r in rows])), 4),
        "quiet_le_thresh_rate": round(float(np.mean([r["quiet_le_thresh_rate"] for r in rows])), 4),
        "mean_gate_quiet": round(float(np.mean([r["mean_gate_quiet"] for r in rows])), 4),
    }
    for pol in ("always_rest", "always_on", "current_loudness_raw", "approx_dp_ref"):
        keys = rows[0][pol].keys()
        out[pol] = {k: round(float(np.mean([r[pol][k] for r in rows])), 3) for k in keys}
    return out


def gain_sensitivity_check(named_waves_60s: list[tuple[str, np.ndarray]]) -> list[dict]:
    """§59.1 #3: Unclipped 0.5x vs 1.0x gain comparison under v0_orig vs v1b_ema_quiet."""
    c_v0 = WorldConfigV1(version="v0_orig", ref_mode="prefix", ms_floor=1e-5, ms_quiet=0.0)
    c_v1 = WorldConfigV1(version="v1b_ema_quiet", ref_mode="ema15s", ms_floor=1e-9, ms_quiet=1e-7)
    rows = []
    for name, w in named_waves_60s:
        ms1 = frame_ms_from_wave(w)
        ms05 = frame_ms_from_wave(w * 0.5)  # strictly unclipped 0.5x gain
        sf = 15
        row = {"source": name}
        for tag, cfg in (("v0_orig", c_v0), ("v1b_ema_quiet", c_v1)):
            s1 = compute_causal_supply_v1(ms1, cfg)
            s05 = compute_causal_supply_v1(ms05, cfg)
            m1 = float(np.mean(s1.supply[sf:]))
            m05 = float(np.mean(s05.supply[sf:]))
            row[tag] = {
                "mean_sup_1x": round(m1, 4),
                "mean_sup_0.5x": round(m05, 4),
                "sup_diff_0.5x_minus_1x": round(m05 - m1, 4),
                "floor_rate_1x": round(float(np.mean(s1.floor_triggered[sf:])), 4),
                "floor_rate_0.5x": round(float(np.mean(s05.floor_triggered[sf:])), 4),
                "quiet_le_1e-7_1x": round(float(np.mean(s1.quiet_le_thresh[sf:])), 4),
                "quiet_le_1e-7_0.5x": round(float(np.mean(s05.quiet_le_thresh[sf:])), 4),
                "mean_gate_quiet_1x": round(float(np.mean(s1.gate_quiet[sf:])), 4),
                "mean_gate_quiet_0.5x": round(float(np.mean(s05.gate_quiet[sf:])), 4),
            }
        rows.append(row)
    return rows


def run_table1() -> dict:
    t0 = time.perf_counter()
    manifest = build_manifest()
    V1_OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Save v1 manifest copy (with all 10 DEMAND sources verified, test WAVs header-only)
    (V1_OUT_DIR / "source_manifest_v1.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    tracks = manifest["w_real_cc0_music"]["tracks"]
    demand = manifest["w_field_demand_sample"]["entries"]
    if len(demand) != 10:
        raise RuntimeError(f"Expected 10 DEMAND field sources, got {len(demand)}")

    # Load waveforms (test tracks strictly untouched!)
    m_train_full = [(f"cc0_{t['track_id']}", load_wav_16k_mono(t["path"])) for t in tracks if t["split"] == "train" and t["is_ge_60s"]]
    m_dev_full = [(f"cc0_{t['track_id']}", load_wav_16k_mono(t["path"])) for t in tracks if t["split"] == "dev" and t["is_ge_60s"]]
    m_dev_lt60 = [(f"cc0_{t['track_id']}", load_wav_16k_mono(t["path"])) for t in tracks if t["split"] == "dev" and not t["is_ge_60s"]]
    d_full = [(f"demand_{d['scene_code'].lower()}", load_wav_16k_mono(d["path"])) for d in demand]

    # Slice common 60s segments FIRST (independent birth)
    m_train_60 = [(k, [frame_ms_from_wave(slice_wave_60s(w, 0))]) for k, w in m_train_full]
    m_dev_60 = [(k, [frame_ms_from_wave(slice_wave_60s(w, 0))]) for k, w in m_dev_full]
    d_60 = [(k, [frame_ms_from_wave(slice_wave_60s(w, s)) for s in DEMAND_60S_STARTS_SEC]) for k, w in d_full]

    # Cross-script consistency check with wiring_v1_audit.json (§59.3)
    wiring_path = V1_OUT_DIR / "wiring_v1_audit.json"
    consistency_check = {"wiring_file_found": wiring_path.is_file()}
    if wiring_path.is_file():
        wjson = json.loads(wiring_path.read_text(encoding="utf-8"))
        c_chk = WorldConfigV1(**wjson["world_config_checked"])
        ms09 = dict(m_dev_60)["cc0_09"][0]
        sup09 = compute_causal_supply_v1(ms09, c_chk).supply
        rr = simulate_policy_v1(sup09, c_chk, lambda t, m, r: 0)
        ro = simulate_policy_v1(sup09, c_chk, lambda t, m, r: 1)
        rdp = simulate_policy_v1(sup09, c_chk, solve_approx_dp_ref(sup09, c_chk).policy)
        w1 = wjson["tests"]["world_v1_invariants_and_dp_check"]
        d_rest = abs(round(rr.net_energy, 6) - w1["always_rest_60s_net"])
        d_on = abs(round(ro.net_energy, 4) - w1["always_on_60s_net"])
        d_dp = abs(round(rdp.net_energy, 4) - w1["approx_dp_60s_net"])
        assert d_rest < 1e-5 and d_on < 1e-3 and d_dp < 1e-3, f"Cross-script mismatch: {d_rest}, {d_on}, {d_dp}"
        consistency_check.update({"pass": True, "max_diff_cc0_09_refs": max(d_rest, d_on, d_dp)})

    # Gain 0.5x vs 1.0x sensitivity on all 5 dev music 60s + 10 DEMAND 0-60s
    gain_inputs = [(k, slice_wave_60s(w, 0)) for k, w in m_dev_full] + [(k, slice_wave_60s(w, 0)) for k, w in d_full]
    gain_table = gain_sensitivity_check(gain_inputs)

    # 4-Column World Decomposition Ladder (§59.2)
    ladder_report = {}
    for W in WARMUP_LIST:
        base_cols = [
            WorldConfigV1(version="v0_orig", warmup_frames=W, ref_mode="prefix", ms_floor=1e-5, ms_quiet=0.0, c_run=1.08),
            WorldConfigV1(version="v1a_ema_only", warmup_frames=W, ref_mode="ema15s", ms_floor=1e-5, ms_quiet=0.0, c_run=1.08),
            WorldConfigV1(version="v1b_ema_quiet", warmup_frames=W, ref_mode="ema15s", ms_floor=1e-9, ms_quiet=1e-7, c_run=1.08),
        ]
        # Compute music train-only c_run for v1c_final_price (unclipped always-on median active harvest across 13 train tracks)
        v1b = base_cols[2]
        m_train_sups = [[compute_causal_supply_v1(ms, v1b).supply for ms in segs] for _, segs in m_train_60]
        c_run_music = round(calibrate_c_run_from_train_sources(m_train_sups, v1b), 4)
        v1c_music = replace(v1b, version="v1c_final_price", c_run=c_run_music)

        col_out = {}
        for cfg_m in (*base_cols, v1c_music):
            # Fit raw loudness thresholds on music train 13 ONLY
            tr_pairs = [[(ms, compute_causal_supply_v1(ms, cfg_m).supply) for ms in segs] for _, segs in m_train_60]
            loud_m = fit_raw_loudness_quantiles(tr_pairs, cfg_m)

            # Evaluate Music common 60s (train 13, dev 5, dev excl 12) + full-length endurance (dev 5 + dev <60s)
            m_tr_rows = [{"source": k, **eval_simple_segment(segs[0], cfg_m, loud_m)} for k, segs in m_train_60]
            m_dv_rows = [{"source": k, **eval_simple_segment(segs[0], cfg_m, loud_m)} for k, segs in m_dev_60]
            m_dv_full_rows = [{"source": k, **eval_simple_segment(frame_ms_from_wave(w), cfg_m, loud_m)} for k, w in m_dev_full]
            m_dv_lt60_rows = [{"source": k, **eval_simple_segment(frame_ms_from_wave(w), cfg_m, loud_m)} for k, w in m_dev_lt60]

            # Evaluate DEMAND 10 sources (for v1c_final_price: strict per-fold LOO pricing & loudness threshold!)
            d_60_rows = []
            d_full_rows = []
            d_fold_prices = {}
            base_cfg_for_d = v1b if cfg_m.version == "v1c_final_price" else cfg_m
            d_cached_60 = [
                [(ms, compute_causal_supply_v1(ms, base_cfg_for_d).supply) for ms in segs]
                for _, segs in d_60
            ]
            d_on_harv_per_src = None
            if cfg_m.version == "v1c_final_price":
                d_on_harv_per_src = [
                    float(np.mean([simulate_policy_v1(sup, v1b, lambda t, m, r: 1).full_run_mean_active_harvest for _, sup in segs]))
                    for segs in d_cached_60
                ]
            for k_idx, (k_name, segs_k) in enumerate(d_60):
                other_pairs = [d_cached_60[j] for j in range(len(d_60)) if j != k_idx]
                if cfg_m.version == "v1c_final_price":
                    c_run_k = round(float(np.median([d_on_harv_per_src[j] for j in range(len(d_60)) if j != k_idx])), 4)
                    cfg_d = replace(v1b, version="v1c_final_price", c_run=c_run_k)
                else:
                    cfg_d = cfg_m
                    c_run_k = cfg_d.c_run
                d_fold_prices[k_name] = {"c_run": c_run_k, "breakeven_active_frames": breakeven_active_frames(cfg_d)}

                loud_d = fit_raw_loudness_quantiles(other_pairs, cfg_d)

                # Average across the 3 predetermined 60s segments WITHIN source k first!
                seg_evals = [eval_simple_segment(ms, cfg_d, loud_d) for ms in segs_k]
                d_60_rows.append({"source": k_name, "c_run_used": c_run_k, **avg_simple(seg_evals)})
                # Full 300s endurance (born ONCE)
                ms_full = frame_ms_from_wave(d_full[k_idx][1])
                d_full_rows.append({"source": k_name, "c_run_used": c_run_k, **eval_simple_segment(ms_full, cfg_d, loud_d)})

            col_out[cfg_m.version] = {
                "music_config": asdict(cfg_m),
                "music_breakeven_active_frames": breakeven_active_frames(cfg_m),
                "music_train_loudness_raw": loud_m,
                "music_train_60s_mean": avg_simple(m_tr_rows),
                "music_dev_60s_mean": avg_simple(m_dv_rows),
                "music_dev_60s_excl12_mean": avg_simple([r for r in m_dv_rows if r["source"] != "cc0_12"]),
                "music_dev_60s_per_source": m_dv_rows,
                "music_dev_full_endurance_per_source": m_dv_full_rows,
                "music_dev_lt60_per_source": m_dv_lt60_rows,
                "demand_loo_fold_prices": d_fold_prices,
                "demand_10src_60s_mean": avg_simple(d_60_rows),
                "demand_10src_60s_per_source": d_60_rows,
                "demand_10src_300s_endurance_mean": avg_simple(d_full_rows),
                "demand_10src_300s_endurance_per_source": d_full_rows,
            }

            if W == 20:
                dm = col_out[cfg_m.version]["music_dev_60s_mean"]
                df = col_out[cfg_m.version]["demand_10src_60s_mean"]
                print(
                    f"[W20 {cfg_m.version:15s}] Music(c={cfg_m.c_run:.3f},bk={breakeven_active_frames(cfg_m):2d}) dev60: "
                    f"rest={dm['always_rest']['net']:+6.2f} on={dm['always_on']['net']:+6.2f} "
                    f"loud={dm['current_loudness_raw']['net']:+6.2f} dp={dm['approx_dp_ref']['net']:+6.2f} | "
                    f"DEMAND10 60s: rest={df['always_rest']['net']:+6.2f} on={df['always_on']['net']:+6.2f} "
                    f"loud={df['current_loudness_raw']['net']:+6.2f} dp={df['approx_dp_ref']['net']:+6.2f} "
                    f"(flr={df['floor_trigger_rate']:.3f}, q={df['quiet_le_thresh_rate']:.3f})",
                    flush=True,
                )

        ladder_report[f"W{W}"] = col_out

    # Nontrivial active-harvesting approx_dp_ref brute-force + 26-vs-101 grid check on demand_straffic under v1c price
    v1b_20 = WorldConfigV1(version="v1b_ema_quiet", warmup_frames=20, ref_mode="ema15s", ms_floor=1e-9, ms_quiet=1e-7)
    st_ref = compute_causal_supply_v1(dict(d_60)["demand_straffic"][0], v1b_20).supply
    c_run_d_ref = round(calibrate_c_run_from_train_sources(
        [[compute_causal_supply_v1(ms, v1b_20).supply for ms in segs] for k, segs in d_60 if k != "demand_straffic"], v1b_20
    ), 4)
    # Pick a 14-frame high-supply slice where harvesting strictly beats resting for brute-force verification
    hi_start = int(np.argmax(np.convolve(st_ref, np.ones(14), mode="valid")))
    dp_nontrivial = verify_approx_dp_accuracy(
        np.concatenate([st_ref[:100], st_ref[hi_start:hi_start + 14], st_ref[114:]]),
        replace(v1b_20, version="v1c_final_price", c_run=c_run_d_ref),
    )
    print(f"Nontrivial active-harvesting DP verification (straffic, c_run={c_run_d_ref}): {dp_nontrivial}", flush=True)

    report = {
        "audit_version": "phase0_v1_table1",
        "code_sha256_prefix": code_digests(),
        "consistency_with_wiring_v1": consistency_check,
        "nontrivial_dp_verification": {"source": "demand_straffic_0_60s", "c_run": c_run_d_ref, **dp_nontrivial},
        "gain_sensitivity_0.5x_vs_1.0x": gain_table,
        "ladder_by_warmup": ladder_report,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = V1_OUT_DIR / "table1_world_audit.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Table 1 audit to {out_path} in {report['elapsed_sec']}s", flush=True)
    return report


if __name__ == "__main__":
    run_table1()
