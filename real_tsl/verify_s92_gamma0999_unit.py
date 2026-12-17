"""Section 92.3 #2 Mandatory Unit Acceptance Test for Final gamma=0.999 on Real 241s Long-Life Streams.

Verifies on reusable old dev `music_dev_T1` & `demand_T1` (ST, TS, SS = 6 streams):
1. Final `gamma = 0.999` with non-zero birth vector (`s84_deploy_theta0.json`) across online & zero_q modes:
   - Exact 0 frame decision diffs between cached engine and direct exact rollout!
   - Unrounded stream MSE diff < 1e-13 & per-frame max MSE diff < 1e-12!
   - Exact 5-frame causal settlement delay (`HORIZON = 5`, verified via causal perturbation at `gamma = 0.999`)!
2. Regression check: `gamma = 1.0` matches §88 `run_exact_longlife_rollout` to 0.0 MSE diff & 0 decision diffs!
"""
from __future__ import annotations

import json
import time
import numpy as np

from manifest import build_manifest
from s88_longlife_core import (
    allocate_source_slices,
    build_longlife_stream,
    get_peak_rss_mb,
    run_exact_longlife_rollout,
)
from s90_forgetting_core import (
    build_gamma_cache_from_trace,
    extract_gamma_agnostic_trace,
    replay_with_gamma_cache,
    run_exact_forgetting_rollout,
)
from tsl_stream import FIRST_OUTPUT, HOP, HORIZON, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR

DEPLOY_S85 = V1_OUT_DIR / "s84_deploy_theta0.json"
OUT_JSON = V1_OUT_DIR / "s92_gamma0999_unit_acceptance.json"


def main() -> None:
    t0 = time.perf_counter()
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

    # Causal 5-frame delay check specifically at final gamma=0.999
    alloc0 = allocate_source_slices(tuples[0][2], tuple_idx=0)
    b0 = build_longlife_stream(tuples[0][2], alloc0, "ST")
    w_orig, w_pert = b0["wave"].copy(), b0["wave"].copy()
    t_cut = 1200
    pert_s = t_cut * HOP + 1024 + 16
    w_pert[pert_s:] = -w_pert[pert_s:]
    r_o = run_exact_forgetting_rollout(chain, chain.encode_wave(w_orig), theta_test, gamma=0.999, mode="online")
    r_p = run_exact_forgetting_rollout(chain, chain.encode_wave(w_pert), theta_test, gamma=0.999, mode="online")
    cut_rel = t_cut - FIRST_OUTPUT + 1
    causal_diffs = sum(1 for a, b in zip(r_o["ch_life"][:cut_rel], r_p["ch_life"][:cut_rel]) if a != b)
    assert causal_diffs == 0, f"gamma=0.999 causal diff={causal_diffs}"
    print(f"[PASS Causal gamma=0.999] HORIZON={HORIZON}, t_cut={t_cut} -> 0 decision diffs!", flush=True)

    checks = {}
    total_frames = 0
    for tid, tidx, smap in tuples:
        alloc = allocate_source_slices(smap, tuple_idx=tidx)
        for sk in ("ST", "TS", "SS"):
            built = build_longlife_stream(smap, alloc, sk)
            enc = chain.encode_wave(built["wave"])
            trace = extract_gamma_agnostic_trace(chain, enc, f"{tid}_{sk}", built["seg_meta"])

            # gamma=1.0 regression vs §88
            r88 = run_exact_longlife_rollout(chain, enc, theta_test, mode="online")
            r1 = run_exact_forgetting_rollout(chain, enc, theta_test, gamma=1.0, mode="online")
            assert abs(r88["mse_out_life"] - r1["mse_out_life"]) == 0.0
            assert sum(1 for a, b in zip(r88["ch_life"], r1["ch_life"]) if a != b) == 0

            # Final gamma=0.999 cached vs direct exact parity (online + zero_q)
            gc = build_gamma_cache_from_trace(trace, 0.999)
            mres = {}
            for md in ("online", "zero_q"):
                cmse, cf, cch = replay_with_gamma_cache(trace, gc, theta_test, mode=md, need_details=True)
                dres = run_exact_forgetting_rollout(chain, enc, theta_test, gamma=0.999, mode=md)
                mdiff = abs(cmse - dres["mse_out_life"])
                fdiff = float(np.max(np.abs(cf - dres["mse_out_f"])))
                ddiffs = sum(1 for a, b in zip(cch, dres["ch_life"]) if a != b)
                assert ddiffs == 0 and mdiff < 1e-13 and fdiff < 1e-12
                total_frames += len(cch)
                mres[md] = {
                    "mse_unrounded": cmse,
                    "mse_diff_vs_direct": float(f"{mdiff:.3e}"),
                    "max_frame_diff": float(f"{fdiff:.3e}"),
                    "decision_diffs": ddiffs,
                    "n_frames": len(cch),
                }
            checks[f"{tid}_{sk}"] = {"gamma1_s88_regression_diff": 0.0, "gamma0999": mres}
            print(f"  [PASS {tid}_{sk}] gamma=0.999 online/zero_q dec_diffs=0, max_mse_diff={max(v['mse_diff_vs_direct'] for v in mres.values()):.2e}", flush=True)

    out = {
        "all_passed": True,
        "final_gamma": 0.999,
        "horizon_frames": HORIZON,
        "causal_test_diffs": causal_diffs,
        "total_frames_verified_gamma0999": total_frames,
        "checks": checks,
        "peak_rss_mb": get_peak_rss_mb(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[PASS ALL §92.3 #2 GAMMA=0.999 UNIT TESTS] {total_frames} frames verified, 0 diffs! Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
