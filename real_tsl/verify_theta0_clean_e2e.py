"""Clean-process end-to-end WAV verification of an exported theta_0 JSON artifact (§81.2 #4 & §82.3 #4).

Loads ONLY the exported JSON (theta_0, feature order, config) and raw WAV files from scratch in a fresh Python process,
runs full Stage6M2Chain + ProgressiveShadow + OnlineRLS(A_0=10I, b_0=10*theta_0) end-to-end on all 30 old dev streams,
measures wall-clock inference latency, and asserts exact parity with the cached engine!
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

from audit_return_did import A_DUR_SEC, FADE_SEC, P_DUR_SEC, join_crossfade
from audit_return_replication import B_LONG_SEC
from audit_s77_online_rls import RLS_FEAT_NAMES
from audit_s82_evo_dryrun import run_exact_online_prior_rollout
from manifest import build_manifest
from tsl_stream import SR, Stage6M2Chain, configure_deterministic, load_wav_16k_mono


def main() -> None:
    export_path = Path(sys.argv[1])
    payload = json.loads(export_path.read_text(encoding="utf-8"))
    assert tuple(payload["feature_names"]) == RLS_FEAT_NAMES, "Feature order mismatch!"
    theta_0 = np.asarray(payload["theta_0"], dtype=np.float64)

    t0 = time.perf_counter()
    device = configure_deterministic()
    manifest = build_manifest()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)

    tracks = manifest["w_real_cc0_music"]["tracks"]
    demand = manifest["w_field_demand_sample"]["entries"]
    music_dev = [load_wav_16k_mono(t["path"]) for t in tracks if t["split"] == "dev" and t["is_ge_60s"]]
    demand_10 = [load_wav_16k_mono(d["path"]) for d in demand]

    fade_n = int(round(FADE_SEC * SR))
    p_n = int(round(P_DUR_SEC * SR))
    a_n = int(round(A_DUR_SEC * SR))
    b_n = int(round(B_LONG_SEC * SR))

    dom_mses = {}
    t_inf_total = 0.0
    n_streams = 0
    for dom_name, pool, a1_off, a2_off, bc_off in (
        ("music_dev_5", music_dev, 5 * SR, 50 * SR, 10 * SR),
        ("demand_10", demand_10, 10 * SR, 150 * SR, 10 * SR),
    ):
        N = len(pool)
        pair_mses = []
        for i in range(N):
            wav_a, wav_b, wav_c, wav_p = pool[i], pool[(i + 1) % N], pool[(i + 2) % N], pool[(i + 3) % N]
            ws, _ = join_crossfade([wav_p[:p_n], wav_a[a1_off:a1_off + a_n], wav_b[bc_off:bc_off + b_n], wav_a[a2_off:a2_off + a_n]], fade_n)
            wu, _ = join_crossfade([wav_p[:p_n], wav_c[bc_off:bc_off + a_n], wav_b[bc_off:bc_off + b_n], wav_a[a2_off:a2_off + a_n]], fade_n)
            ts = time.perf_counter()
            rs = run_exact_online_prior_rollout(chain, chain.encode_wave(ws), theta_0, online_update=True)
            ru = run_exact_online_prior_rollout(chain, chain.encode_wave(wu), theta_0, online_update=True)
            t_inf_total += time.perf_counter() - ts
            n_streams += 2
            pair_mses.append(0.5 * (rs["mse_out_life"] + ru["mse_out_life"]))
        dom_mses[dom_name] = float(np.mean(pair_mses))

    eq_mse = 0.5 * (dom_mses["music_dev_5"] + dom_mses["demand_10"])
    diff_eq = abs(eq_mse - float(payload["expected_cached_equal_domain_mse"]))
    diff_m = abs(dom_mses["music_dev_5"] - float(payload["expected_cached_music_mse"]))
    diff_d = abs(dom_mses["demand_10"] - float(payload["expected_cached_demand_mse"]))
    assert diff_eq < 2e-6 and diff_m < 2e-6 and diff_d < 2e-6, f"E2E mismatch: eq={diff_eq}, m={diff_m}, d={diff_d}"

    out = {
        "pass": True,
        "clean_process_e2e_equal_domain_mse": round(eq_mse, 6),
        "clean_process_e2e_music_mse": round(dom_mses["music_dev_5"], 6),
        "clean_process_e2e_demand_mse": round(dom_mses["demand_10"], 6),
        "max_diff_vs_cached": float(f"{max(diff_eq, diff_m, diff_d):.3e}"),
        "n_streams": n_streams,
        "inference_sec_total_30_streams": round(t_inf_total, 2),
        "inference_sec_per_57s_stream": round(t_inf_total / n_streams, 4),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
