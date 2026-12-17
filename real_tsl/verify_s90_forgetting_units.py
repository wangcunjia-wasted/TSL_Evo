"""Section 90 Unit Verification Suite (All 6 Mandatory §90.2 #4 Tests):
1. Synthetic multi-candidate 5-frame delay + 60-frame empty gap: recursion vs explicit weighted batch ridge solve
   across ALL 6 fixed gamma levels (1.0, 0.9997, 0.999, 0.998, 0.995, 0.99) -> max theta diff < 1e-13!
2. Long empty gap relaxation back to birth prior theta_0 -> max diff < 1e-8!
3. Multi-candidate same-frame single decay (gamma^1, NOT gamma^M) -> diff < 1e-15!
4. Causal no-future-leakage test: perturbing audio after frame t_cut + HORIZON + 1 produces 0.0 diff on t <= t_cut!
5. Exact gamma=1.0 reproduction of §88 `run_exact_longlife_rollout` (0.0 MSE diff & 0 decision diffs)!
6. Non-1 gamma cached vs direct exact rollout parity on music_dev_T1 & demand_T1 (ST, TS, SS) for
   gamma in (0.9997, 0.995, 0.99) -> EXACT 0 decision diffs & max MSE diff < 1e-13!
"""
from __future__ import annotations

import json
import time
import numpy as np

from audit_s77_online_rls import L2_REG, RLS_DIM
from manifest import build_manifest
from s88_longlife_core import (
    allocate_source_slices,
    build_longlife_stream,
    get_peak_rss_mb,
    run_exact_longlife_rollout,
)
from s90_forgetting_core import (
    GAMMA_GRID,
    AnchoredForgettingRLSState,
    build_gamma_cache_from_trace,
    extract_gamma_agnostic_trace,
    replay_with_gamma_cache,
    run_exact_forgetting_rollout,
)
from tsl_stream import FIRST_OUTPUT, HOP, HORIZON, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR

DEPLOY_S85 = V1_OUT_DIR / "s84_deploy_theta0.json"
OUT_JSON = V1_OUT_DIR / "s90_forgetting_unit_tests.json"


def test_synthetic_all_gammas() -> dict:
    rng = np.random.default_rng(9001)
    th0 = rng.normal(0.0, 1.5, size=RLS_DIM)
    T = 220
    # 5-frame delay batches with a 60-frame empty gap at frames [80..140)
    batches: dict[int, tuple[list[np.ndarray], list[float]]] = {}
    for t in range(T):
        if 80 <= t < 140:
            batches[t] = ([], [])
        else:
            m = int(rng.integers(1, 5))
            batches[t] = ([rng.normal(0.0, 1.0, size=RLS_DIM) for _ in range(m)], [float(rng.normal(0.0, 0.8)) for _ in range(m)])

    max_diffs = {}
    for g in GAMMA_GRID:
        rls = AnchoredForgettingRLSState(th0, gamma=g, l2_reg=L2_REG)
        max_d = 0.0
        for t in range(T):
            phis, ys = batches[t]
            rls.step_frame(phis, ys)
            # Explicit closed-form weighted batch solve at time t
            S_exp = np.zeros((RLS_DIM, RLS_DIM), dtype=np.float64)
            q_exp = np.zeros((RLS_DIM,), dtype=np.float64)
            for k in range(t + 1):
                pk, yk = batches[k]
                if pk:
                    w = (g ** (t - k)) / float(len(pk))
                    for p, y in zip(pk, yk):
                        S_exp += w * np.outer(p, p)
                        q_exp += w * y * p
            th_exp = np.linalg.solve(np.eye(RLS_DIM) * L2_REG + S_exp, L2_REG * th0 + q_exp)
            max_d = max(max_d, float(np.max(np.abs(rls.theta - th_exp))))
        assert max_d < 1e-13, f"Synthetic mismatch at gamma={g}: {max_d}"
        max_diffs[str(g)] = float(f"{max_d:.3e}")

    # Test 2: Long empty gap relaxation back to theta_0
    rls_gap = AnchoredForgettingRLSState(th0, gamma=0.99, l2_reg=L2_REG)
    for t in range(50):
        rls_gap.step_frame(*batches[t])
    assert float(np.max(np.abs(rls_gap.theta - th0))) > 1e-2
    for _ in range(2500):
        rls_gap.step_frame([], [])
    gap_diff = float(np.max(np.abs(rls_gap.theta - th0)))
    assert gap_diff < 1e-8, f"Did not relax to theta_0: {gap_diff}"

    # Test 3: Multi-candidate single decay per frame (M=4 -> gamma^1, NOT gamma^4)
    rls_m = AnchoredForgettingRLSState(th0, gamma=0.9, l2_reg=L2_REG)
    p0 = rng.normal(size=RLS_DIM)
    rls_m.step_frame([p0], [1.0])
    S_before = rls_m.S.copy()
    p_batch = [rng.normal(size=RLS_DIM) for _ in range(4)]
    y_batch = [0.2, -0.1, 0.5, 0.3]
    rls_m.step_frame(p_batch, y_batch)
    S_expected = 0.9 * S_before + 0.25 * sum(np.outer(p, p) for p in p_batch)
    single_decay_diff = float(np.max(np.abs(rls_m.S - S_expected)))
    assert single_decay_diff < 1e-15, f"Multi-cand decay error: {single_decay_diff}"

    return {
        "synthetic_batch_max_theta_diff": max_diffs,
        "long_gap_relax_to_theta0_diff": float(f"{gap_diff:.3e}"),
        "multi_cand_single_decay_diff": float(f"{single_decay_diff:.3e}"),
    }


def main() -> None:
    t0 = time.perf_counter()
    syn = test_synthetic_all_gammas()
    print(f"[PASS Synthetic Tests 1-3] {syn}", flush=True)

    device = configure_deterministic()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)
    manifest = build_manifest()
    music_dev = [load_wav_16k_mono(t["path"]) for t in manifest["w_real_cc0_music"]["tracks"] if t["split"] == "dev" and t["is_ge_60s"]]
    demand_10 = [load_wav_16k_mono(d["path"]) for d in manifest["w_field_demand_sample"]["entries"]]
    theta_test = np.asarray(json.loads(DEPLOY_S85.read_text(encoding="utf-8"))["theta_0"], dtype=np.float64)

    tuples = [
        ("music_dev_T1", 0, {"A": music_dev[0], "B": music_dev[1], "C": music_dev[2], "D": music_dev[3]}),
        ("demand_T1", 0, {"A": demand_10[0], "B": demand_10[1], "C": demand_10[2], "D": demand_10[3]}),
    ]

    # Test 4: Causal future-perturbation zero-diff on music_dev_T1_ST (gamma=0.995)
    alloc0 = allocate_source_slices(tuples[0][2], tuple_idx=0)
    b0 = build_longlife_stream(tuples[0][2], alloc0, "ST")
    w_orig = b0["wave"].copy()
    w_pert = b0["wave"].copy()
    t_cut = 1200  # 48.0s
    # Perturb strictly AFTER frame t_cut's 1024-sample analysis window!
    pert_start_samp = t_cut * HOP + 1024 + 16
    w_pert[pert_start_samp:] = -w_pert[pert_start_samp:]
    r_orig = run_exact_forgetting_rollout(chain, chain.encode_wave(w_orig), theta_test, gamma=0.995, mode="online")
    r_pert = run_exact_forgetting_rollout(chain, chain.encode_wave(w_pert), theta_test, gamma=0.995, mode="online")
    cut_rel = t_cut - FIRST_OUTPUT + 1
    causal_dec_diffs = sum(1 for a, b in zip(r_orig["ch_life"][:cut_rel], r_pert["ch_life"][:cut_rel]) if a != b)
    assert causal_dec_diffs == 0, f"Future leakage detected: {causal_dec_diffs}!"
    print(f"[PASS Causal Test 4] t_cut={t_cut} -> 0 decision diffs before perturbation!", flush=True)

    # Test 5 & 6: gamma=1.0 reproduces §88 exactly + non-1 gamma (0.9997, 0.995, 0.99) cached vs direct exact parity!
    parity_checks = {}
    for tid, tidx, smap in tuples:
        alloc = allocate_source_slices(smap, tuple_idx=tidx)
        for sk in ("ST", "TS", "SS"):
            built = build_longlife_stream(smap, alloc, sk)
            enc = chain.encode_wave(built["wave"])
            trace = extract_gamma_agnostic_trace(chain, enc, f"{tid}_{sk}", built["seg_meta"])

            # Test 5: gamma=1.0 matches §88 direct rollout bit-for-bit!
            r88 = run_exact_longlife_rollout(chain, enc, theta_test, mode="online")
            r90_1 = run_exact_forgetting_rollout(chain, enc, theta_test, gamma=1.0, mode="online")
            d88 = abs(r88["mse_out_life"] - r90_1["mse_out_life"])
            c88 = sum(1 for a, b in zip(r88["ch_life"], r90_1["ch_life"]) if a != b)
            assert d88 == 0.0 and c88 == 0, f"gamma=1.0 vs s88 mismatch: d={d88}, c={c88}"

            # Test 6: Cached vs direct across gamma in (1.0, 0.9997, 0.995, 0.99)
            g_checks = {}
            for g in (1.0, 0.9997, 0.995, 0.99):
                gc = build_gamma_cache_from_trace(trace, g)
                modes_to_check = ("online", "zero_q") if sk == "ST" else ("online",)
                for md in modes_to_check:
                    cmse, cf, cch = replay_with_gamma_cache(trace, gc, theta_test, mode=md, need_details=True)
                    dres = r90_1 if (g == 1.0 and md == "online") else run_exact_forgetting_rollout(chain, enc, theta_test, gamma=g, mode=md)
                    mdiff = abs(cmse - dres["mse_out_life"])
                    fdiff = float(np.max(np.abs(cf - dres["mse_out_f"])))
                    ddiffs = sum(1 for a, b in zip(cch, dres["ch_life"]) if a != b)
                    assert ddiffs == 0, f"{tid}_{sk} g={g} {md}: dec_diffs={ddiffs}"
                    assert mdiff < 1e-13 and fdiff < 1e-12, f"{tid}_{sk} g={g} {md}: mdiff={mdiff}, fdiff={fdiff}"
                    g_checks[f"g{g}_{md}"] = {"mse_diff": float(f"{mdiff:.3e}"), "dec_diffs": ddiffs}
            parity_checks[f"{tid}_{sk}"] = {"s88_g1_diff": d88, "s88_g1_dec_diffs": c88, "checks": g_checks}
            print(f"  [PASS {tid}_{sk}] s88_g1_diff=0.0, all cached-vs-direct (g=1,0.9997,0.995,0.99 x online/zero_q) dec_diffs=0!", flush=True)

    out = {
        "all_passed": True,
        "synthetic_tests_1_to_3": syn,
        "causal_test_4_dec_diffs": causal_dec_diffs,
        "parity_tests_5_and_6": parity_checks,
        "peak_rss_mb": get_peak_rss_mb(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ALL 6 SECTION 90 UNIT TESTS PASSED] elapsed={out['elapsed_sec']}s peak_rss={out['peak_rss_mb']} MB. Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
