"""Strict causal wiring unit tests, plasticity sensitivity checks, and single-life cost/cache benchmarks (§57.3-57.4)."""

import json
from pathlib import Path
import time
import tracemalloc
import numpy as np

from harvest_world import (
    WorldConfig,
    compute_causal_supply,
    counterfactual_decision_value,
    simulate_policy,
    solve_oracle_dp,
    step_world_state,
)
from manifest import OUT_DIR, build_manifest
from tsl_stream import FIRST_OUTPUT, HOP, HORIZON, PlasticityParams, Stage6M2Chain, load_wav_16k_mono


def simple_action_score(enc, trace, t: int, w_key: np.ndarray, w_pred: np.ndarray, w_err: np.ndarray) -> float:
    """Deterministic linear readout over [m2_hidden, issued_pred, delivered_err] for causal sensitivity checks."""
    return float(
        np.dot(enc.m2_hidden[t], w_key)
        + np.dot(trace.issued_pred[t], w_pred)
        + np.dot(trace.delivered_err[t], w_err)
    )


def make_crossfade_aba(wave_a: np.ndarray, wave_b: np.ndarray, seg_sec: float = 20.0, fade_sec: float = 0.5, sr: int = 16000) -> np.ndarray:
    """Explicitly labeled synthetic A -> B -> A_new switch test (disjoint A segments, smooth crossfade, no host reset)."""
    n = int(seg_sec * sr)
    f = int(fade_sec * sr)
    a1 = wave_a[:n].copy()
    a2 = wave_a[n:2 * n].copy()  # disjoint continuation from same recording A
    b = wave_b[:n].copy()
    ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)

    def join(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        mid = x[-f:] * (1.0 - ramp) + y[:f] * ramp
        return np.concatenate([x[:-f], mid, y[f:]])

    return join(join(a1, b), a2)


def run_all_tests() -> dict:
    manifest = build_manifest()
    dev_tracks = {
        t["track_id"]: t for t in manifest["w_real_cc0_music"]["tracks"] if t["split"] == "dev" and t["is_ge_60s"]
    }
    demand_entries = manifest["w_field_demand_sample"]["entries"]

    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2")
    rng = np.random.default_rng(20261214)
    w_key = rng.standard_normal(24).astype(np.float32) * 0.1
    w_pred = rng.standard_normal(32).astype(np.float32) * 0.1
    w_err = rng.standard_normal(32).astype(np.float32) * 0.1

    report: dict = {"tests": {}, "plasticity_sensitivity": {}, "cost_and_cache": {}}

    # Load primary dev recording (track 09, 90s)
    wave_09 = load_wav_16k_mono(dev_tracks["09"]["path"])
    wave_15 = load_wav_16k_mono(dev_tracks["15"]["path"])
    enc_09 = chain.encode_wave(wave_09)
    trace_on = chain.rollout_causal(enc_09, PlasticityParams(online=True))
    trace_off = chain.rollout_causal(enc_09, PlasticityParams(online=False))

    # ------------------------------------------------------------------
    # TEST 1: World supply, action->resource feedback, and DP vs forward counterfactual
    # ------------------------------------------------------------------
    cfg = WorldConfig(warmup_frames=20)
    s_raw, supply = compute_causal_supply(enc_09.frame_ms, cfg)
    t_cut = 800
    ms_pert = enc_09.frame_ms.copy()
    ms_pert[t_cut + 1:] = ms_pert[t_cut + 1:] * 0.05 + 0.01
    s_raw_p, supply_p = compute_causal_supply(ms_pert, cfg)
    supply_pre_diff = float(np.max(np.abs(supply[:t_cut + 1] - supply_p[:t_cut + 1])))
    assert supply_pre_diff == 0.0, f"Supply causality leak: {supply_pre_diff}"

    # Verify action alters remaining reservoir R[t+1]
    _, r_act, h_act, _, _, _, _ = step_world_state(cfg.warmup_frames, 1.5, 0.8, 1, cfg)
    _, r_idle, h_idle, _, _, _, _ = step_world_state(cfg.warmup_frames, 1.5, 0.8, 0, cfg)
    assert h_act > 0.0 and h_idle == 0.0 and abs((r_idle - r_act) - h_act) < 1e-12

    # Verify OracleDP vs continuous forward counterfactual
    dp = solve_oracle_dp(supply, cfg)
    res_dp = simulate_policy(supply, cfg, dp.policy)
    res_rest = simulate_policy(supply, cfg, lambda t, m, r: 0)
    res_on = simulate_policy(supply, cfg, lambda t, m, r: 1)
    assert res_dp.unclipped_net >= res_rest.unclipped_net - 1e-6
    assert res_dp.unclipped_net >= res_on.unclipped_net - 1e-6

    cf_errs = []
    for t_check in (200, 500, 900, 1400):
        m0 = int(res_dp.modes_pre[t_check])
        r0 = float(res_dp.r_pre[t_check])
        _, _, adv_fwd = counterfactual_decision_value(
            supply, t_check, m0, r0, cfg, dp.policy, horizon=len(supply) - t_check
        )
        adv_dp = dp.advantage(t_check, m0, r0)
        cf_errs.append(abs(adv_fwd - adv_dp))
    max_dp_cf_err = float(max(cf_errs))
    assert max_dp_cf_err < 0.08, f"DP vs forward counterfactual mismatch: {max_dp_cf_err}"

    report["tests"]["world_causality_and_dp"] = {
        "pass": True,
        "supply_pre_cut_max_diff": supply_pre_diff,
        "action_reduces_remaining_r_by_harvest": True,
        "max_dp_vs_forward_counterfactual_err": round(max_dp_cf_err, 6),
        "track09_oracle_unclipped_net": round(res_dp.unclipped_net, 3),
        "track09_rest_unclipped_net": round(res_rest.unclipped_net, 3),
        "track09_always_on_unclipped_net": round(res_on.unclipped_net, 3),
    }

    # ------------------------------------------------------------------
    # TEST 2: Future audio perturbation (strictly after sample (t_cut + 1) * HOP)
    # ------------------------------------------------------------------
    wave_pert = wave_09.copy()
    cut_sample = (t_cut + 1) * HOP
    wave_pert[cut_sample:] = -0.3 * wave_pert[cut_sample:] + 0.05 * rng.standard_normal(len(wave_pert) - cut_sample).astype(np.float32)
    enc_pert = chain.encode_wave(wave_pert)
    trace_pert = chain.rollout_causal(enc_pert, PlasticityParams(online=True))

    pre_key_diff = float(np.max(np.abs(enc_09.keys[:t_cut + 1] - enc_pert.keys[:t_cut + 1])))
    pre_pred_diff = float(np.max(np.abs(trace_on.issued_pred[:t_cut + 1] - trace_pert.issued_pred[:t_cut + 1])))
    pre_deliv_diff = float(np.max(np.abs(trace_on.delivered_pred[:t_cut + 1] - trace_pert.delivered_pred[:t_cut + 1])))
    pre_err_diff = float(np.max(np.abs(trace_on.delivered_err[:t_cut + 1] - trace_pert.delivered_err[:t_cut + 1])))
    pre_modes_equal = trace_on.readout_modes[:t_cut + 1] == trace_pert.readout_modes[:t_cut + 1]
    post_pred_diff = float(np.max(np.abs(trace_on.issued_pred[t_cut + 5:] - trace_pert.issued_pred[t_cut + 5:])))

    # Downstream action & ledger check
    def act_pol(enc, tr):
        return lambda t, m, r: 1 if simple_action_score(enc, tr, t, w_key, w_pred, w_err) > 0.0 else 0

    _, sup_orig = compute_causal_supply(enc_09.frame_ms, cfg)
    _, sup_pert = compute_causal_supply(enc_pert.frame_ms, cfg)
    ep_orig = simulate_policy(sup_orig, cfg, act_pol(enc_09, trace_on))
    ep_pert = simulate_policy(sup_pert, cfg, act_pol(enc_pert, trace_pert))
    pre_cmd_equal = bool(np.array_equal(ep_orig.cmds[:t_cut + 1], ep_pert.cmds[:t_cut + 1]))
    pre_ledger_diff = float(np.max(np.abs(ep_orig.frame_delta_e[:t_cut + 1] - ep_pert.frame_delta_e[:t_cut + 1])))

    assert pre_key_diff == 0.0 and pre_pred_diff == 0.0 and pre_deliv_diff == 0.0 and pre_err_diff == 0.0
    assert pre_modes_equal and pre_cmd_equal and pre_ledger_diff == 0.0 and post_pred_diff > 1e-3

    report["tests"]["future_audio_perturbation_causality"] = {
        "pass": True,
        "t_cut": t_cut,
        "pre_key_max_diff": pre_key_diff,
        "pre_issued_pred_max_diff": pre_pred_diff,
        "pre_delivered_pred_max_diff": pre_deliv_diff,
        "pre_delivered_err_max_diff": pre_err_diff,
        "pre_modes_identical": pre_modes_equal,
        "pre_cmds_identical": pre_cmd_equal,
        "pre_ledger_max_diff": pre_ledger_diff,
        "post_issued_pred_max_diff": round(post_pred_diff, 5),
    }

    # ------------------------------------------------------------------
    # TEST 3: 5-frame delayed delivery NEVER recomputed across writes/previews/revokes
    # ------------------------------------------------------------------
    # Test on BOTH single track 09 AND synthetic A->B->A switch (which triggers previews, revokes, fresh writes, snapshots!)
    aba_wave = make_crossfade_aba(wave_09, wave_15, seg_sec=20.0, fade_sec=0.5)
    enc_aba = chain.encode_wave(aba_wave)
    trace_aba = chain.rollout_causal(enc_aba, PlasticityParams(online=True))

    delivery_checks = {}
    for label, enc_x, tr_x in (("track09", enc_09, trace_on), ("synthetic_ABA_09_15_09", enc_aba, trace_aba)):
        T = len(enc_x.targets)
        assert not np.any(tr_x.err_valid[:FIRST_OUTPUT + HORIZON])
        assert np.all(tr_x.err_valid[FIRST_OUTPUT + HORIZON:])
        sl = slice(FIRST_OUTPUT + HORIZON, T)
        sl_prev = slice(FIRST_OUTPUT, T - HORIZON)
        pred_match_diff = float(np.max(np.abs(tr_x.delivered_pred[sl] - tr_x.issued_pred[sl_prev])))
        err_match_diff = float(np.max(np.abs(tr_x.delivered_err[sl] - (enc_x.targets[sl] - tr_x.issued_pred[sl_prev]))))
        assert pred_match_diff == 0.0 and err_match_diff == 0.0

        # Confirm coverage of write times (where delta actually changed between origin and arrival)
        covered_writes = [wt for wt in tr_x.write_times if wt >= FIRST_OUTPUT + HORIZON]
        delivery_checks[label] = {
            "delivered_pred_exact_match_diff": pred_match_diff,
            "delivered_err_exact_match_diff": err_match_diff,
            "writes_count": tr_x.writes_count,
            "snapshots_count": tr_x.snapshots_count,
            "preview_enables": tr_x.preview_enable_count,
            "preview_revokes": tr_x.preview_revoke_count,
            "preview_frames": tr_x.preview_frames,
            "covered_writes_in_eval": len(covered_writes),
            "mse_online_valid": round(float(np.mean(tr_x.delivered_mse[tr_x.err_valid])), 5),
        }

    report["tests"]["five_frame_delivery_no_recompute"] = {"pass": True, **delivery_checks}

    # ------------------------------------------------------------------
    # TEST 4: Single-write intervention (lambda_scale 1.0 vs 2.0) — zero diff before 1st write/preview, nonzero after
    # ------------------------------------------------------------------
    trace_lam2 = chain.rollout_causal(enc_09, PlasticityParams(online=True, lambda_scale=2.0))
    first_event = min(
        trace_on.write_times[0] if trace_on.write_times else len(enc_09.targets),
        trace_lam2.write_times[0] if trace_lam2.write_times else len(enc_09.targets),
    )
    # Also check first preview frame if any occurred before first write
    first_prev_on = next((i for i, m in enumerate(trace_on.readout_modes) if m == "preview"), len(enc_09.targets))
    first_prev_l2 = next((i for i, m in enumerate(trace_lam2.readout_modes) if m == "preview"), len(enc_09.targets))
    first_div_allowed = min(first_event, first_prev_on, first_prev_l2)

    pre_write_pred_diff = float(np.max(np.abs(trace_on.issued_pred[:first_div_allowed] - trace_lam2.issued_pred[:first_div_allowed])))
    post_write_pred_diff = float(np.max(np.abs(trace_on.issued_pred[first_div_allowed:] - trace_lam2.issued_pred[first_div_allowed:])))
    scores_on = np.array([simple_action_score(enc_09, trace_on, t, w_key, w_pred, w_err) for t in range(len(enc_09.targets))])
    scores_l2 = np.array([simple_action_score(enc_09, trace_lam2, t, w_key, w_pred, w_err) for t in range(len(enc_09.targets))])
    pre_score_diff = float(np.max(np.abs(scores_on[:first_div_allowed] - scores_l2[:first_div_allowed])))
    post_score_diff = float(np.max(np.abs(scores_on[first_div_allowed:] - scores_l2[first_div_allowed:])))
    assert pre_write_pred_diff == 0.0 and pre_score_diff == 0.0
    assert post_write_pred_diff > 1e-4 and post_score_diff > 1e-5

    report["tests"]["single_write_intervention_and_action_effect"] = {
        "pass": True,
        "first_write_or_preview_frame": int(first_div_allowed),
        "pre_event_pred_diff": pre_write_pred_diff,
        "pre_event_action_score_diff": pre_score_diff,
        "post_event_pred_max_diff": round(post_write_pred_diff, 5),
        "post_event_action_score_max_diff": round(post_score_diff, 5),
    }

    # ------------------------------------------------------------------
    # TEST 5: Online-OFF shape, mask, and isolation parity
    # ------------------------------------------------------------------
    assert trace_off.issued_pred.shape == trace_on.issued_pred.shape
    assert trace_off.delivered_err.shape == trace_on.delivered_err.shape
    assert np.array_equal(trace_off.pred_valid, trace_on.pred_valid)
    assert np.array_equal(trace_off.err_valid, trace_on.err_valid)
    assert trace_off.writes_count == 0 and trace_off.snapshots_count == 0 and trace_off.preview_frames == 0
    assert trace_off.delta_l2_final == 0.0
    prior_ref = (enc_09.keys[FIRST_OUTPUT:].astype(np.float64) @ enc_09.prior).astype(np.float32)
    off_prior_diff = float(np.max(np.abs(trace_off.issued_pred[FIRST_OUTPUT:] - prior_ref)))
    assert off_prior_diff <= 1e-6, f"off_prior_diff too large: {off_prior_diff}"
    pre_first_on_off_diff = float(np.max(np.abs(trace_off.issued_pred[:first_div_allowed] - trace_on.issued_pred[:first_div_allowed])))
    assert pre_first_on_off_diff == 0.0, f"online vs offline differed before first write/preview: {pre_first_on_off_diff}"

    report["tests"]["online_off_parity"] = {
        "pass": True,
        "shapes_and_masks_identical": True,
        "off_writes_snapshots_preview": [trace_off.writes_count, trace_off.snapshots_count, trace_off.preview_frames],
        "off_vs_prior_max_diff": off_prior_diff,
        "track09_mse_off": round(float(np.mean(trace_off.delivered_mse[trace_off.err_valid])), 5),
        "track09_mse_on": round(float(np.mean(trace_on.delivered_mse[trace_on.err_valid])), 5),
    }

    # ------------------------------------------------------------------
    # TEST 6: Plasticity gene sensitivity across dev W-Real + DEMAND W-Field + synthetic A->B->A (§57.3 #2)
    # ------------------------------------------------------------------
    sens_streams = []
    for tid in sorted(dev_tracks):
        w = load_wav_16k_mono(dev_tracks[tid]["path"])
        sens_streams.append((f"dev_music_{tid}", chain.encode_wave(w)))
    for d in demand_entries:
        w = load_wav_16k_mono(d["path"])[:90 * 16000]  # first 90s for matched sensitivity check
        sens_streams.append((f"demand_{d['scene_code'].lower()}_90s", chain.encode_wave(w)))
    sens_streams.append(("synthetic_ABA_09_15_09", enc_aba))

    base_pr = float(chain.preview.prior_ratio)
    sens_rows = []
    for name, enc_s in sens_streams:
        t_base = chain.rollout_causal(enc_s, PlasticityParams(online=True, lambda_scale=1.0, preview_prior_ratio=None))
        t_off = chain.rollout_causal(enc_s, PlasticityParams(online=False))
        t_l05 = chain.rollout_causal(enc_s, PlasticityParams(online=True, lambda_scale=0.5))
        t_l20 = chain.rollout_causal(enc_s, PlasticityParams(online=True, lambda_scale=2.0))
        t_p80 = chain.rollout_causal(enc_s, PlasticityParams(online=True, lambda_scale=1.0, preview_prior_ratio=0.80))
        t_p98 = chain.rollout_causal(enc_s, PlasticityParams(online=True, lambda_scale=1.0, preview_prior_ratio=0.98))

        def pred_diff(a, b):
            return float(np.max(np.abs(a.issued_pred - b.issued_pred)))

        mse_off = float(np.mean(t_off.delivered_mse[t_off.err_valid]))
        mse_on = float(np.mean(t_base.delivered_mse[t_base.err_valid]))
        sens_rows.append({
            "stream": name,
            "frames": len(enc_s.targets),
            "mse_off": round(mse_off, 5),
            "mse_on": round(mse_on, 5),
            "mse_gain_pct": round(100.0 * (mse_off - mse_on) / max(mse_off, 1e-12), 2),
            "writes": t_base.writes_count,
            "snapshots": t_base.snapshots_count,
            "aborts": t_base.aborts_count,
            "preview_enables": t_base.preview_enable_count,
            "preview_revokes": t_base.preview_revoke_count,
            "preview_frames": t_base.preview_frames,
            "lambda_0.5_max_pred_diff": round(pred_diff(t_base, t_l05), 5),
            "lambda_2.0_max_pred_diff": round(pred_diff(t_base, t_l20), 5),
            "prior_ratio_0.80_max_pred_diff": round(pred_diff(t_base, t_p80), 5),
            "prior_ratio_0.98_max_pred_diff": round(pred_diff(t_base, t_p98), 5),
        })

    report["plasticity_sensitivity"] = {
        "base_preview_prior_ratio": base_pr,
        "base_preview_saved_ratio": float(chain.preview.saved_ratio),
        "rows": sens_rows,
    }

    # ------------------------------------------------------------------
    # TEST 7: Single-life cost, memory, and read-only deterministic cache reuse (§57.4)
    # ------------------------------------------------------------------
    tracemalloc.start()
    t0 = time.perf_counter()
    enc_bench = chain.encode_wave(wave_09)
    tr_bench = chain.rollout_causal(enc_bench, PlasticityParams(online=True))
    _, sup_bench = compute_causal_supply(enc_bench.frame_ms, cfg)
    t_pol0 = time.perf_counter()
    _ = simulate_policy(sup_bench, cfg, act_pol(enc_bench, tr_bench))
    pol_sec = time.perf_counter() - t_pol0
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Estimate population-of-56 generation cost under 1 / 4 / 8 / 56 unique plasticity parameter sets
    pop_n = 56
    lives_per_gen = 4
    cache_scenarios = {}
    for uniq in (1, 4, 8, 56):
        # Encode cached once per recording (exogenous audio); rollout_5c runs once per unique plasticity combo
        rollout_total = uniq * lives_per_gen * tr_bench.rollout_sec
        policy_total = pop_n * lives_per_gen * pol_sec
        cache_scenarios[f"unique_plasticity_{uniq}_of_{pop_n}"] = {
            "rollout_5c_calls_per_gen": uniq * lives_per_gen,
            "est_gen_sec_single_thread": round(rollout_total + policy_total, 2),
            "est_100gen_min_single_thread": round((rollout_total + policy_total) * 100.0 / 60.0, 2),
        }

    report["cost_and_cache"] = {
        "recording": "cc0_music_09 (90.0s, 2250 frames)",
        "encode_sec_gpu": round(enc_bench.encode_sec, 4),
        "peak_vram_mb": round(enc_bench.peak_vram_mb, 2),
        "rollout_5c_sec_cpu_1thread": round(tr_bench.rollout_sec, 4),
        "policy_and_world_sec_cpu_1thread": round(pol_sec, 4),
        "python_peak_heap_mb": round(peak_py_bytes / (1024.0 * 1024.0), 2),
        "pop56_x_4lives_estimates": cache_scenarios,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "wiring_and_cost_audit.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALL WIRING TESTS PASSED! Saved {out_path}", flush=True)
    return report


if __name__ == "__main__":
    rep = run_all_tests()
    print("\n--- Plasticity Sensitivity Summary ---")
    for r in rep["plasticity_sensitivity"]["rows"]:
        print(
            f"{r['stream']:24s} | MSE {r['mse_off']:.4f}->{r['mse_on']:.4f} ({r['mse_gain_pct']:+6.2f}%) "
            f"| W={r['writes']:3d} S={r['snapshots']:2d} Prev={r['preview_enables']}/{r['preview_revokes']} ({r['preview_frames']}f) "
            f"| dLam={max(r['lambda_0.5_max_pred_diff'], r['lambda_2.0_max_pred_diff']):.4f} "
            f"| dPrevR={max(r['prior_ratio_0.80_max_pred_diff'], r['prior_ratio_0.98_max_pred_diff']):.4f}"
        )
    print("\n--- Single-Life Cost & Cache ---")
    print(json.dumps(rep["cost_and_cache"], indent=2))
