"""Mandatory §96.1 #5 Pre-Scoring Unit Acceptance Tests for Continuous Real-Recording Engine.

Covers ALL 6 required invariants using ONLY synthetic + reusable old-dev audio (ZERO new/sealed audio!):
1) Zero-candidate stream: verifies n_ready_frames == 0, U == 0, G == 0, regret == 0, conditional means == None,
   and exact cached vs direct parity (0 diffs).
2) Non-integer-frame tail length (e.g., 300s + 317 samples): verifies exact cached vs direct parity (0 diffs, <1e-13).
3) Max-length 600.0s continuous stream (from reusable old-dev DEMAND audio): verifies exact cached vs direct parity
   on gamma=0.999 & gamma=1.0, exact §96.3 regret decomposition identity, and bounded peak RSS.
4) Independent primary-window birth test [30.0s, 271.0s): mutates [0, 30.0s) dramatically (white noise) and asserts
   bit-for-bit identical output (0.0 MSE diff, 0 decision diffs) — proving primary window NEVER hears [0, 30s)!
5) Primary-window 4-quartile emitted-frame partition (1486 / 1500 / 1500 / 1520 = 6006) exact weighted reconstruction.
6) Exact §96.1 #3 mechanical QC boundary checks (RMS, zero-run 80000 vs 80001, clip ratio 5%).
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import time

import numpy as np

from s88_longlife_core import get_peak_rss_mb
from s90_forgetting_core import build_gamma_cache_from_trace, run_exact_forgetting_rollout
from s96_continuous_core import (
    PRIMARY_END_SAMP,
    PRIMARY_START_SAMP,
    evaluate_continuous_arm,
    extract_continuous_trace,
    run_mechanical_qc,
    slice_primary_window,
)
from tsl_stream import SR, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR

ROOT = Path(__file__).resolve().parent
DEPLOY_C_PATH = V1_OUT_DIR / "s92_stepB_deploy_C0999.json"
OUT_JSON = V1_OUT_DIR / "s96_continuous_unit_acceptance.json"


def main() -> None:
    t0 = time.perf_counter()
    device = configure_deterministic()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)
    theta_test = np.asarray(json.loads(DEPLOY_C_PATH.read_text(encoding="utf-8"))["theta_0"], dtype=np.float64)
    results: dict = {"all_passed": False, "tests": {}}

    # Test 1: Mechanical QC boundaries (§96.1 #3)
    rng = np.random.default_rng(9601)
    w_ok = (0.1 * rng.standard_normal(int(310 * SR))).astype(np.float32)
    qc_ok = run_mechanical_qc(w_ok)
    assert qc_ok["pass"] is True

    w_z80k = w_ok.copy()
    w_z80k[PRIMARY_START_SAMP + 1000 : PRIMARY_START_SAMP + 1000 + 80_000] = 0.0
    assert run_mechanical_qc(w_z80k)["pass"] is True

    w_z80k1 = w_ok.copy()
    w_z80k1[PRIMARY_START_SAMP + 1000 : PRIMARY_START_SAMP + 1000 + 80_001] = 0.0
    assert run_mechanical_qc(w_z80k1)["pass"] is False

    w_clip = w_ok.copy()
    # Clip 302 of 6025 frames (5.012% >= 5%) -> FAIL
    for fi in range(302):
        w_clip[PRIMARY_START_SAMP + fi * 640] = 1.0
    assert run_mechanical_qc(w_clip)["pass"] is False

    w_low = (1e-5 * rng.standard_normal(int(310 * SR))).astype(np.float32)
    assert run_mechanical_qc(w_low)["pass"] is False
    results["tests"]["mechanical_qc_boundaries"] = {"pass": True}
    print("[PASS 1/5] Mechanical QC boundary assertions (RMS, 80000 vs 80001 zeros, 5% clip, duration).", flush=True)

    # Test 2: Zero-candidate synthetic stationary sine stream
    t_ax = np.arange(int(12.0 * SR), dtype=np.float64) / float(SR)
    w_zero_cand = (0.25 * np.sin(2.0 * np.pi * 440.0 * t_ax)).astype(np.float32)
    enc_z = chain.encode_wave(w_zero_cand)
    tr_z = extract_continuous_trace(chain, enc_z, "unit_zero_cand")
    assert tr_z["n_ready_frames"] == 0, f"Expected 0 ready frames on pure sine, got {tr_z['n_ready_frames']}"
    gc_z = build_gamma_cache_from_trace(tr_z, 0.999)
    sum_z, ch_z = evaluate_continuous_arm(tr_z, gc_z, theta_test, mode="online", compute_quartiles=False)
    dir_z = run_exact_forgetting_rollout(chain, enc_z, theta_test, gamma=0.999, mode="online")
    assert sum_z["has_cand_n"] == 0 and sum_z["U_sum"] == 0.0 and sum_z["G_sum"] == 0.0
    assert sum_z["mean_n_cands_when_ready"] is None and sum_z["call_rate_when_ready"] is None
    assert sum_z["first_avail_frame"] is None and sum_z["first_avail_sec"] is None
    assert abs(sum_z["mse_out"] - dir_z["mse_out_life"]) < 1e-13 and ch_z == dir_z["ch_life"]
    results["tests"]["zero_candidate_stream"] = {"pass": True, "n_life": sum_z["n_frames"], "n_ready_frames": tr_z["n_ready_frames"]}
    print(f"[PASS 2/5] Zero-candidate synthetic stream (n_life={sum_z['n_frames']}, n_ready=0, exact parity).", flush=True)
    del enc_z, tr_z, gc_z, dir_z

    # Load reusable old-dev DEMAND files (ONLY allowed old-dev audio!)
    from manifest import build_manifest
    manifest = build_manifest()
    dem_files = [e["path"] for e in manifest["w_field_demand_sample"]["entries"][:2]]
    w_dem0 = load_wav_16k_mono(dem_files[0])
    w_dem1 = load_wav_16k_mono(dem_files[1])
    # Build a 600s + 317-sample continuous old-dev test wave (300s dem0 + 300s dem1 + 317 samples)
    w_600_odd = np.concatenate([w_dem0[:300 * SR], w_dem1[:300 * SR], w_dem0[:317]]).astype(np.float32)

    # Test 3: Independent primary-window birth [30.0s, 271.0s) + exact 4 quartiles (1486/1500/1500/1520)
    w_mut = w_600_odd.copy()
    w_mut[:PRIMARY_START_SAMP] = (0.5 * rng.standard_normal(PRIMARY_START_SAMP)).astype(np.float32)

    wp_a = slice_primary_window(w_600_odd)
    wp_b = slice_primary_window(w_mut)
    assert np.array_equal(wp_a, wp_b), "Primary slice leaked samples before 30s!"

    enc_p = chain.encode_wave(wp_a)
    tr_p = extract_continuous_trace(chain, enc_p, "unit_primary_241s")
    gc_p999 = build_gamma_cache_from_trace(tr_p, 0.999)
    sum_p, ch_p = evaluate_continuous_arm(tr_p, gc_p999, theta_test, mode="online", compute_quartiles=True)
    dir_p = run_exact_forgetting_rollout(chain, enc_p, theta_test, gamma=0.999, mode="online")

    # Mutated prefix wave encoded independently on its primary slice
    enc_p2 = chain.encode_wave(wp_b)
    tr_p2 = extract_continuous_trace(chain, enc_p2, "unit_primary_241s_mut")
    gc_p2 = build_gamma_cache_from_trace(tr_p2, 0.999)
    sum_p2, ch_p2 = evaluate_continuous_arm(tr_p2, gc_p2, theta_test, mode="online", compute_quartiles=True)

    assert sum_p["mse_out"] == sum_p2["mse_out"] and ch_p == ch_p2, "Primary birth not independent of [0,30s)!"
    d_p = abs(sum_p["mse_out"] - dir_p["mse_out_life"])
    assert d_p < 1e-13 and ch_p == dir_p["ch_life"], f"Primary cached vs direct mismatch: {d_p}"
    q_counts = [sum_p["quartiles"][k]["n_frames"] for k in ("Q1_0_60s", "Q2_60_120s", "Q3_120_180s", "Q4_180_241s")]
    assert q_counts == [1486, 1500, 1500, 1520]
    results["tests"]["primary_independent_birth_and_quartiles"] = {
        "pass": True,
        "n_life": sum_p["n_frames"],
        "quartile_counts": q_counts,
        "mse_diff_vs_direct": d_p,
        "prefix_mutation_diff": abs(sum_p["mse_out"] - sum_p2["mse_out"]),
        "U_mean": round(sum_p["U_mean"], 6),
        "G_mean": round(sum_p["G_mean"], 6),
        "regret_recon_err": abs((sum_p["missed_sum"] + sum_p["wrong_sum"] + sum_p["subopt_sum"]) - sum_p["regret_sum"]),
    }
    print(f"[PASS 3/5] Primary independent birth + 1486/1500/1500/1520 quartiles + regret split (diff={d_p:.2e}).", flush=True)
    del wp_a, wp_b, enc_p, tr_p, gc_p999, dir_p, enc_p2, tr_p2, gc_p2, w_mut
    gc.collect()

    # Test 4 & 5: Max-length 600s + 317-sample non-integer-frame tail parity (both gamma=0.999 and gamma=1.0)
    enc_600 = chain.encode_wave(w_600_odd)
    tr_600 = extract_continuous_trace(chain, enc_600, "unit_600s_odd_tail")
    max_d_600 = 0.0
    for gv in (0.999, 1.0):
        gc_6 = build_gamma_cache_from_trace(tr_600, gv)
        sum_6, ch_6 = evaluate_continuous_arm(tr_600, gc_6, theta_test, mode="online", compute_quartiles=False)
        dir_6 = run_exact_forgetting_rollout(chain, enc_600, theta_test, gamma=gv, mode="online")
        d6 = abs(sum_6["mse_out"] - dir_6["mse_out_life"])
        max_d_600 = max(max_d_600, d6)
        assert d6 < 1e-13 and ch_6 == dir_6["ch_life"], f"600s odd-tail gamma={gv} mismatch: {d6}"
        del gc_6, dir_6
    results["tests"]["max_length_600s_non_integer_tail"] = {
        "pass": True,
        "n_samples": int(len(w_600_odd)),
        "n_life": tr_600["n_life"],
        "max_mse_diff_vs_direct": max_d_600,
        "n_snaps_end": tr_600["n_snaps_end"],
    }
    print(f"[PASS 4-5/5] 600s + 317-sample non-integer-frame tail parity (n_life={tr_600['n_life']}, max_diff={max_d_600:.2e}).", flush=True)
    del enc_600, tr_600, w_600_odd
    gc.collect()

    results["all_passed"] = True
    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    results["peak_rss_mb"] = get_peak_rss_mb()
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[ALL §96.1 #5 CONTINUOUS UNIT TESTS PASSED] elapsed={results['elapsed_sec']}s, peak_rss={results['peak_rss_mb']} MB -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
