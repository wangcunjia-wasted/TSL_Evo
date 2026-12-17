"""Independent clean-process end-to-end WAV verifier for Section 96 real continuous transfer (§96.1 #5).

Loads ONLY the frozen Step B deploy JSONs (`s92_stepB_deploy_C0999.json`, `s92_stepB_deploy_B_ref.json`)
plus all 24 raw real continuous WAV files in a fresh Python process, independently slices [30.0s, 271.0s)
(born fresh at sample 480,000), runs exact `run_exact_forgetting_rollout` for BOTH deploy files across all
24 x 6,006 x 2 = 288,288 frames, and asserts exact 0 decision hash mismatches and <1e-10 unrounded MSE parity.
"""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from audit_s77_online_rls import RLS_DIM, RLS_FEAT_NAMES
from s88_longlife_core import get_peak_rss_mb
from s90_forgetting_core import run_exact_forgetting_rollout
from s96_continuous_core import slice_primary_window
from tsl_stream import Stage6M2Chain, configure_deterministic, load_wav_16k_mono

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "data" / "s96_real_continuous_manifest.json"


def main() -> None:
    depC_path = Path(sys.argv[1])
    depB_path = Path(sys.argv[2])
    exp_path = Path(sys.argv[3])

    depC = json.loads(depC_path.read_text(encoding="utf-8"))
    depB = json.loads(depB_path.read_text(encoding="utf-8"))
    expected = json.loads(exp_path.read_text(encoding="utf-8"))

    for d, emode, egam in ((depC, "online", 0.999), (depB, "static", None)):
        forb = [k for k in d.keys() if "blind" in k.lower() and k != "frozen_before_blind_utc"]
        assert not forb, f"Deploy leaks blind keys: {forb}"
        assert d["mode"] == emode and d["gamma"] == egam
        assert tuple(d["feature_names"]) == RLS_FEAT_NAMES

    depC_th = np.asarray(depC["theta_0"], dtype=np.float64)
    depB_th = np.asarray(depB["theta_0"], dtype=np.float64)
    assert depC_th.shape == (RLS_DIM,) and depB_th.shape == (RLS_DIM,)

    t0 = time.perf_counter()
    device = configure_deterministic()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert man.get("manual_audit_completed") is True

    max_diff_C = 0.0
    max_diff_B = 0.0
    max_diff_base = 0.0
    decision_mismatches = 0
    frames_C = 0
    frames_B = 0
    n_streams = 0
    t_inf_C = 0.0
    dom_C: dict[str, list[float]] = {"music": [], "env": []}
    dom_B: dict[str, list[float]] = {"music": [], "env": []}

    for dom, key in (("music", "music_sessions"), ("env", "env_sessions")):
        for rec in man[key]:
            sid = rec["session_id"]
            expC = expected["Deploy_C0999"][sid]
            expB = expected["Deploy_B_ref"][sid]
            full_wav = load_wav_16k_mono(rec["path"])
            wp = slice_primary_window(full_wav)
            del full_wav

            ts = time.perf_counter()
            enc = chain.encode_wave(wp)
            resC = run_exact_forgetting_rollout(chain, enc, depC_th, gamma=0.999, mode="online")
            t_inf_C += time.perf_counter() - ts
            resB = run_exact_forgetting_rollout(chain, enc, depB_th, gamma=1.0, mode="static")
            del wp, enc

            assert len(resC["ch_life"]) == int(expC["n_life_frames"]) == 6006
            assert len(resB["ch_life"]) == int(expB["n_life_frames"]) == 6006
            frames_C += len(resC["ch_life"])
            frames_B += len(resB["ch_life"])

            if hashlib.sha256(json.dumps(resC["ch_life"]).encode("utf-8")).hexdigest() != expC["chosen_cid_sha256"]:
                decision_mismatches += 1
            if hashlib.sha256(json.dumps(resB["ch_life"]).encode("utf-8")).hexdigest() != expB["chosen_cid_sha256"]:
                decision_mismatches += 1

            dC = abs(resC["mse_out_life"] - float(expC["mse_out_life_unrounded"]))
            dB = abs(resB["mse_out_life"] - float(expB["mse_out_life_unrounded"]))
            dBase = max(
                abs(resC["mse_base_life"] - float(expC["mse_base_life_unrounded"])),
                abs(resB["mse_base_life"] - float(expB["mse_base_life_unrounded"])),
            )
            max_diff_C = max(max_diff_C, dC)
            max_diff_B = max(max_diff_B, dB)
            max_diff_base = max(max_diff_base, dBase)
            assert dC < 1e-10 and dB < 1e-10 and dBase < 1e-10, f"{sid}: diff C={dC} B={dB} base={dBase}"

            dom_C[dom].append(resC["mse_out_life"])
            dom_B[dom].append(resB["mse_out_life"])
            n_streams += 1
            gc.collect()

    assert n_streams == 24 and frames_C == 144_144 and frames_B == 144_144
    assert decision_mismatches == 0
    total_audio_min = (24 * 241.0) / 60.0
    mC, eC = float(np.mean(dom_C["music"])), float(np.mean(dom_C["env"]))
    mB, eB = float(np.mean(dom_B["music"])), float(np.mean(dom_B["env"]))
    out = {
        "pass": True,
        "streams_checked": n_streams,
        "frames_checked_total": frames_C + frames_B,
        "decision_hash_mismatches": decision_mismatches,
        "max_abs_mse_diff_C0999": float(max_diff_C),
        "max_abs_mse_diff_B_ref": float(max_diff_B),
        "max_abs_base_mse_diff": float(max_diff_base),
        "verified_Deploy_C0999_eq_mse": round(0.5 * (mC + eC), 6),
        "verified_Deploy_B_ref_eq_mse": round(0.5 * (mB + eB), 6),
        "verified_Deploy_B_minus_C0999": round(0.5 * ((mB - mC) + (eB - eC)), 6),
        "deploy_C0999_wall_sec_total": round(t_inf_C, 2),
        "deploy_C0999_wall_sec_per_audio_min": round(t_inf_C / total_audio_min, 3),
        "verifier_elapsed_sec": round(time.perf_counter() - t0, 2),
        "verifier_peak_rss_mb": get_peak_rss_mb(),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
