"""Independent clean-process end-to-end WAV verifier for Section 92 Step B deployment artifacts (§92.3 #3 & #6).

Loads ONLY `s92_stepB_deploy_C0999.json` and `s92_stepB_deploy_B_ref.json` (which MUST contain ZERO blind
answers!) plus raw `evo_blind` WAV files from scratch in a fresh Python process:
1) Verifies ZERO blind fields, exact `RLS_FEAT_NAMES`, FULL `rls_config` (including `gamma_main=0.999`),
   and exact on-disk `code_sha256_prefix` on BOTH deploy files.
2) Rebuilds all 20 main blind streams (5 music + 5 env disjoint 4-tuples x {ST, TS} = 20 x 241.0s streams,
   120,120 life frames per deploy file = 240,240 frame decisions total) directly from raw WAVs via
   `allocate_source_slices` + `build_longlife_stream`.
3) Runs direct exact `run_exact_forgetting_rollout` for BOTH `Deploy_C0999` (`gamma=0.999, mode="online"`)
   and `Deploy_B_ref` (`gamma=1.0, mode="static"`).
4) Asserts exact unrounded MSE parity (<1e-10) and exact 0 decision hash mismatches against
   `s92_stepB_e2e_expected.json`, and prints a single-line JSON summary to stdout.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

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
from s88_longlife_core import allocate_source_slices, build_longlife_stream, get_peak_rss_mb
from s90_forgetting_core import run_exact_forgetting_rollout
from tsl_stream import Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import code_digests

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "data" / "s92_stepB_source_manifest.json"
GAMMA_MAIN = 0.999
GAMMA_CTRL = 1.0
GAMMA_AREF = 0.995


def verify_deploy_metadata(deploy: dict, expected_mode: str, expected_gamma: float | None) -> None:
    forbidden = [k for k in deploy.keys() if "blind" in k.lower() and k != "frozen_before_blind_utc"]
    assert not forbidden, f"Deployment file leaks blind fields: {forbidden}"

    assert deploy["mode"] == expected_mode, f"Mode mismatch: {deploy['mode']} != {expected_mode}"
    assert deploy["gamma"] == expected_gamma, f"Gamma mismatch: {deploy['gamma']} != {expected_gamma}"
    assert tuple(deploy["feature_names"]) == RLS_FEAT_NAMES, "Feature order mismatch!"

    expected_cfg = {
        "features": list(RLS_FEAT_NAMES),
        "l2_reg": L2_REG,
        "scale_floor": SCALE_FLOOR,
        "scale_win": SCALE_WIN,
        "feat_clip": FEAT_CLIP,
        "target_clip": TARGET_CLIP,
        "min_evid": MIN_EVID,
        "gamma_main": GAMMA_MAIN,
        "gamma_control": GAMMA_CTRL,
        "gamma_A_lowcost_ref": GAMMA_AREF,
        "hysteresis": False,
    }
    assert deploy["rls_config"] == expected_cfg, f"rls_config mismatch!\nGot: {deploy['rls_config']}\nExp: {expected_cfg}"

    live_hashes = {
        **code_digests(),
        "s88_longlife_core.py": hashlib.sha256((ROOT / "s88_longlife_core.py").read_bytes()).hexdigest()[:16],
        "s90_forgetting_core.py": hashlib.sha256((ROOT / "s90_forgetting_core.py").read_bytes()).hexdigest()[:16],
        "verify_s92_gamma0999_unit.py": hashlib.sha256((ROOT / "verify_s92_gamma0999_unit.py").read_bytes()).hexdigest()[:16],
        "audit_s92_stepB_formal.py": hashlib.sha256((ROOT / "audit_s92_stepB_formal.py").read_bytes()).hexdigest()[:16],
        "verify_s92_stepB_clean_e2e.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
    }
    for fname, exp_h in deploy["code_sha256_prefix"].items():
        assert fname in live_hashes, f"Unknown code hash entry: {fname}"
        assert live_hashes[fname] == exp_h, f"Code hash mismatch for {fname}: {live_hashes[fname]} != {exp_h}"

    th = np.asarray(deploy["theta_0"], dtype=np.float64)
    assert th.shape == (RLS_DIM,) and np.all(np.isfinite(th)), "Invalid theta_0!"


def main() -> None:
    depC_path = Path(sys.argv[1])
    depB_path = Path(sys.argv[2])
    exp_path = Path(sys.argv[3])

    depC = json.loads(depC_path.read_text(encoding="utf-8"))
    depB = json.loads(depB_path.read_text(encoding="utf-8"))
    expected = json.loads(exp_path.read_text(encoding="utf-8"))

    verify_deploy_metadata(depC, "online", GAMMA_MAIN)
    verify_deploy_metadata(depB, "static", None)

    depC_th = np.asarray(depC["theta_0"], dtype=np.float64)
    depB_th = np.asarray(depB["theta_0"], dtype=np.float64)

    t0 = time.perf_counter()
    device = configure_deterministic()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)

    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    max_mse_diff_C = 0.0
    max_mse_diff_B = 0.0
    max_base_diff = 0.0
    decision_hash_mismatches = 0
    total_frames_C = 0
    total_frames_B = 0
    n_streams = 0
    t_inf_C_total = 0.0
    dom_C_mses: dict[str, float] = {}
    dom_B_mses: dict[str, float] = {}

    for dom_name, src_key, dom_label in (
        ("music", "music_sources", "s92_music"),
        ("env", "env_sources", "s92_env"),
    ):
        blind_src = [e for e in man[src_key] if e["split"] == "evo_blind"]
        assert len(blind_src) == 20, f"Expected 20 blind sources for {dom_name}, got {len(blind_src)}"
        wavs = [load_wav_16k_mono(e["path"]) for e in blind_src]

        tup_C, tup_B = [], []
        for ti in range(5):
            base = 4 * ti
            smap = {"A": wavs[base], "B": wavs[base + 1], "C": wavs[base + 2], "D": wavs[base + 3]}
            alloc = allocate_source_slices(smap, tuple_idx=ti)
            tid = f"{dom_label}_blind_T{ti+1}"

            st_C, st_B = [], []
            for sk in ("ST", "TS"):
                sid = f"{tid}_{sk}"
                expC = expected["Deploy_C0999"][sid]
                expB = expected["Deploy_B_ref"][sid]
                built = build_longlife_stream(smap, alloc, sk)

                ts = time.perf_counter()
                enc = chain.encode_wave(built["wave"])
                resC = run_exact_forgetting_rollout(chain, enc, depC_th, gamma=GAMMA_MAIN, mode="online")
                t_inf_C_total += time.perf_counter() - ts

                resB = run_exact_forgetting_rollout(chain, enc, depB_th, gamma=GAMMA_CTRL, mode="static")

                # Verify Deploy_C0999
                assert len(resC["ch_life"]) == int(expC["n_life_frames"]) == 6006, f"{sid} C frame mismatch"
                total_frames_C += len(resC["ch_life"])
                hC = hashlib.sha256(json.dumps(resC["ch_life"]).encode("utf-8")).hexdigest()
                if hC != expC["chosen_cid_sha256"]:
                    decision_hash_mismatches += 1
                dC = abs(resC["mse_out_life"] - float(expC["mse_out_life_unrounded"]))
                dBaseC = abs(resC["mse_base_life"] - float(expC["mse_base_life_unrounded"]))
                max_mse_diff_C = max(max_mse_diff_C, dC)
                max_base_diff = max(max_base_diff, dBaseC)
                assert dC < 1e-10, f"{sid} C MSE diff {dC} >= 1e-10"
                assert dBaseC < 1e-10, f"{sid} base MSE diff {dBaseC} >= 1e-10"

                # Verify Deploy_B_ref
                assert len(resB["ch_life"]) == int(expB["n_life_frames"]) == 6006, f"{sid} B frame mismatch"
                total_frames_B += len(resB["ch_life"])
                hB = hashlib.sha256(json.dumps(resB["ch_life"]).encode("utf-8")).hexdigest()
                if hB != expB["chosen_cid_sha256"]:
                    decision_hash_mismatches += 1
                dB = abs(resB["mse_out_life"] - float(expB["mse_out_life_unrounded"]))
                dBaseB = abs(resB["mse_base_life"] - float(expB["mse_base_life_unrounded"]))
                max_mse_diff_B = max(max_mse_diff_B, dB)
                max_base_diff = max(max_base_diff, dBaseB)
                assert dB < 1e-10, f"{sid} B MSE diff {dB} >= 1e-10"
                assert dBaseB < 1e-10, f"{sid} base MSE diff {dBaseB} >= 1e-10"

                st_C.append(resC["mse_out_life"])
                st_B.append(resB["mse_out_life"])
                n_streams += 1
            tup_C.append(float(np.mean(st_C)))
            tup_B.append(float(np.mean(st_B)))
        dom_C_mses[dom_name] = float(np.mean(tup_C))
        dom_B_mses[dom_name] = float(np.mean(tup_B))

    assert n_streams == len(expected["Deploy_C0999"]) == len(expected["Deploy_B_ref"]) == 20
    assert decision_hash_mismatches == 0, f"Decision hash mismatches: {decision_hash_mismatches}"

    total_audio_min = (n_streams * 241.0) / 60.0
    summary = {
        "pass": True,
        "streams_checked": n_streams,
        "frames_checked_C0999": total_frames_C,
        "frames_checked_B_ref": total_frames_B,
        "decision_hash_mismatches": decision_hash_mismatches,
        "max_abs_mse_diff_C0999": float(max_mse_diff_C),
        "max_abs_mse_diff_B_ref": float(max_mse_diff_B),
        "max_abs_base_mse_diff": float(max_base_diff),
        "verified_Deploy_C0999_equal_domain_mse": round(0.5 * (dom_C_mses["music"] + dom_C_mses["env"]), 6),
        "verified_Deploy_B_ref_equal_domain_mse": round(0.5 * (dom_B_mses["music"] + dom_B_mses["env"]), 6),
        "verified_Deploy_B_minus_C0999": round(
            0.5 * ((dom_B_mses["music"] - dom_C_mses["music"]) + (dom_B_mses["env"] - dom_C_mses["env"])), 6
        ),
        "deploy_C0999_wall_sec_total": round(t_inf_C_total, 2),
        "deploy_C0999_wall_sec_per_audio_min": round(t_inf_C_total / total_audio_min, 3),
        "verifier_total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "verifier_peak_rss_mb": get_peak_rss_mb(),
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
