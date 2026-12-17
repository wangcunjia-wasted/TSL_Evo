"""Independent clean-process end-to-end WAV verifier for Section 84 deployment artifact (§84.2 #3).

Loads ONLY `s84_deploy_theta0.json` (which contains ZERO blind answers) + raw blind WAV files from scratch
in a fresh Python process, verifies feature order, FULL `rls_config`, and `code_sha256_prefix`, runs
full `Stage6M2Chain + ProgressiveShadow + OnlineRLS(A_0=10I, b_0=10*theta_0)` on all 40 blind streams
(5 music combos + 5 env combos), and asserts exact unrounded MSE parity (<1e-10) and exact 0 frame
decision diffs against the separate `s84_deploy_e2e_expected.json` verification file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from audit_return_did import A_DUR_SEC, FADE_SEC, P_DUR_SEC, join_crossfade
from audit_return_replication import B_LONG_SEC
from audit_s75_blind_selector import BLIND_OFFSETS, build_disjoint_4tuples
from audit_s77_online_rls import (
    FEAT_CLIP,
    L2_REG,
    MIN_EVID,
    RLS_DIM,
    RLS_FEAT_NAMES,
    SCALE_FLOOR,
    SCALE_WIN,
    TARGET_CLIP,
)
from audit_s82_evo_dryrun import run_exact_online_prior_rollout
from tsl_stream import FIRST_OUTPUT, HORIZON, SR, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import code_digests

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "data" / "s84_formal_source_manifest.json"


def verify_deploy_metadata(deploy: dict) -> None:
    # Ensure deployment file contains ZERO blind answers
    forbidden_keys = [k for k in deploy.keys() if "blind" in k.lower() and k != "frozen_before_blind_utc"]
    assert not forbidden_keys, f"Deployment artifact leaks blind fields: {forbidden_keys}"

    assert tuple(deploy["feature_names"]) == RLS_FEAT_NAMES, "Feature order mismatch!"
    cfg = deploy["rls_config"]
    expected_cfg = {
        "features": list(RLS_FEAT_NAMES),
        "l2_reg": L2_REG,
        "scale_floor": SCALE_FLOOR,
        "scale_win": SCALE_WIN,
        "feat_clip": FEAT_CLIP,
        "target_clip": TARGET_CLIP,
        "min_evid": MIN_EVID,
        "forgetting_factor": 1.0,
        "hysteresis": False,
    }
    assert cfg == expected_cfg, f"rls_config mismatch!\nGot: {cfg}\nExp: {expected_cfg}"

    live_hashes = {
        **code_digests(),
        "audit_s77_online_rls.py": hashlib.sha256((ROOT / "audit_s77_online_rls.py").read_bytes()).hexdigest()[:16],
        "audit_s82_evo_dryrun.py": hashlib.sha256((ROOT / "audit_s82_evo_dryrun.py").read_bytes()).hexdigest()[:16],
        "audit_s84_formal_evo.py": hashlib.sha256((ROOT / "audit_s84_formal_evo.py").read_bytes()).hexdigest()[:16],
        "verify_s84_deploy_clean_e2e.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
    }
    for fname, expected_h in deploy["code_sha256_prefix"].items():
        assert fname in live_hashes, f"Unknown code hash entry: {fname}"
        assert live_hashes[fname] == expected_h, f"Code hash mismatch for {fname}: {live_hashes[fname]} != {expected_h}"

    theta_0 = np.asarray(deploy["theta_0"], dtype=np.float64)
    assert theta_0.shape == (RLS_DIM,), f"Bad theta_0 shape: {theta_0.shape}"
    assert np.all(np.isfinite(theta_0)), "Non-finite theta_0!"


def main() -> None:
    deploy_path = Path(sys.argv[1])
    expected_path = Path(sys.argv[2])
    deploy = json.loads(deploy_path.read_text(encoding="utf-8"))
    expected_streams = json.loads(expected_path.read_text(encoding="utf-8"))["streams"]

    verify_deploy_metadata(deploy)
    theta_0 = np.asarray(deploy["theta_0"], dtype=np.float64)

    t0 = time.perf_counter()
    device = configure_deterministic()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)

    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    fade_n = int(round(FADE_SEC * SR))
    p_n = int(round(P_DUR_SEC * SR))
    a_n = int(round(A_DUR_SEC * SR))
    b_n = int(round(B_LONG_SEC * SR))
    p_s = int(round(BLIND_OFFSETS["p"] * SR))
    x1_s = int(round(BLIND_OFFSETS["x1"] * SR))
    x2_s = int(round(BLIND_OFFSETS["x2"] * SR))
    b_s = int(round(BLIND_OFFSETS["b_long"] * SR))

    max_mse_diff = 0.0
    max_base_diff = 0.0
    total_frames_checked = 0
    decision_hash_mismatches = 0
    n_streams = 0
    t_inf_total = 0.0
    dom_mses: dict[str, float] = {}

    for dom_name, src_key, prefix in (
        ("music", "music_sources", "s84_music_blind"),
        ("env", "env_sources", "s84_env_blind"),
    ):
        blind_src = [e for e in man[src_key] if e["split"] == "evo_blind"]
        assert len(blind_src) == 20
        combos = build_disjoint_4tuples(blind_src, prefix)
        wavs = [load_wav_16k_mono(e["path"]) for e in blind_src]

        combo_mses = []
        for c in combos:
            wp = wavs[c["P_idx"]][p_s : p_s + p_n]
            wa1 = wavs[c["A_idx"]][x1_s : x1_s + a_n]
            wa2 = wavs[c["A_idx"]][x2_s : x2_s + a_n]
            wc1 = wavs[c["C_idx"]][x1_s : x1_s + a_n]
            wc2 = wavs[c["C_idx"]][x2_s : x2_s + a_n]
            wb = wavs[c["B_idx"]][b_s : b_s + b_n]

            st_mses = []
            for skey, s1, s2 in (("AA", wa1, wa2), ("AC", wa1, wc2), ("CA", wc1, wa2), ("CC", wc1, wc2)):
                sid = f"{c['combo_id']}_{skey}"
                exp = expected_streams[sid]
                wave, _ = join_crossfade([wp, s1, wb, s2], fade_n)

                ts = time.perf_counter()
                enc = chain.encode_wave(wave)
                res = run_exact_online_prior_rollout(chain, enc, theta_0, online_update=True)
                t_inf_total += time.perf_counter() - ts

                T = len(enc.targets)
                cutoff = min(FIRST_OUTPUT, T)
                t_end = T - HORIZON
                ch_life = res["chosen_cid"][cutoff:t_end]
                assert len(ch_life) == int(exp["n_life_frames"]), f"{sid}: frame count mismatch"
                total_frames_checked += len(ch_life)

                ch_hash = hashlib.sha256(json.dumps(ch_life).encode("utf-8")).hexdigest()
                if ch_hash != exp["chosen_cid_sha256"]:
                    decision_hash_mismatches += 1

                d_out = abs(res["mse_out_life"] - float(exp["mse_out_life_unrounded"]))
                d_base = abs(res["mse_base_life"] - float(exp["mse_base_life_unrounded"]))
                max_mse_diff = max(max_mse_diff, d_out)
                max_base_diff = max(max_base_diff, d_base)
                assert d_out < 1e-10, f"{sid}: out MSE diff {d_out} >= 1e-10"
                assert d_base < 1e-10, f"{sid}: base MSE diff {d_base} >= 1e-10"

                st_mses.append(res["mse_out_life"])
                n_streams += 1
            combo_mses.append(float(np.mean(st_mses)))
        dom_mses[dom_name] = float(np.mean(combo_mses))

    assert n_streams == len(expected_streams) == 40
    assert decision_hash_mismatches == 0, f"Decision hash mismatches: {decision_hash_mismatches}"

    out = {
        "pass": True,
        "metadata_and_code_sha256_verified": True,
        "n_blind_streams": n_streams,
        "total_life_frames_verified": total_frames_checked,
        "decision_hash_mismatches": decision_hash_mismatches,
        "max_unrounded_stream_mse_diff": float(f"{max_mse_diff:.3e}"),
        "max_unrounded_base_mse_diff": float(f"{max_base_diff:.3e}"),
        "clean_e2e_music_mse": round(dom_mses["music"], 6),
        "clean_e2e_env_mse": round(dom_mses["env"], 6),
        "clean_e2e_equal_domain_mse": round(0.5 * (dom_mses["music"] + dom_mses["env"]), 6),
        "inference_sec_total_40_streams": round(t_inf_total, 2),
        "inference_sec_per_57s_stream": round(t_inf_total / n_streams, 4),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
