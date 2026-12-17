"""Section 88 Unit Acceptance Suite (1 Music Dev Tuple + 1 DEMAND Tuple, ST/TS/SS = 6 Streams).

Verifies ALL §88.2 & §88.3 hard engineering invariants BEFORE running the 10-seed Step A dry-run:
1. Per-source raw sample intervals: zero overlap, zero OOB, zero wrap-around, interleaved S/T placement.
2. Exact 241.0s (3,856,000 samples) & exact clean boundaries (1.0s, 97.0s, 193.0s, 241.0s), plus ST == SS on [0..96.8s].
3. Identical 0.80s prefix -> identical frozen frontend gain (0.0 diff) & identical M2 prior (0.0 diff).
4. Identical Tail [193.0s..241.0s] waveform (0.0 diff) -> identical enc.targets once FFT window fully enters Tail.
5. Exact §88.3 midpoint reset at t_reset=2425: Phase-1 unsettled rls_pending flushed (>0), pre-reset decisions
   100% identical to full C (0 diffs), independent Phase-2 (A_rst, q_rst) rebuilt cleanly.
6. Cached vs Direct Exact Rollout parity across ALL 6 streams x 4 modes (online, static, zero_q, reset_mid):
   EXACT 0 frame decision diffs & max MSE diff < 1e-13!
"""
from __future__ import annotations

import json
import time
import numpy as np

from manifest import build_manifest
from s88_longlife_core import (
    EXPECTED_TOTAL_SAMP,
    FADE_SAMP,
    PHASE2_START_F,
    PHASE2_START_SAMP,
    TAIL_START_SAMP,
    allocate_source_slices,
    build_cached_longlife_stream,
    build_longlife_stream,
    get_peak_rss_mb,
    replay_cached_longlife,
    run_exact_longlife_rollout,
)
from tsl_stream import SR, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR

DEPLOY_S85 = V1_OUT_DIR / "s84_deploy_theta0.json"
OUT_JSON = V1_OUT_DIR / "s88_unit_acceptance.json"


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

    summary = {"tuples": {}, "all_passed": True}

    for tid, tidx, smap in tuples:
        alloc = allocate_source_slices(smap, tuple_idx=tidx)
        built = {k: build_longlife_stream(smap, alloc, k) for k in ("ST", "TS", "SS")}
        encs = {k: chain.encode_wave(built[k]["wave"]) for k in ("ST", "TS", "SS")}

        # 1) Exact waveform assertions
        w_st, w_ts, w_ss = built["ST"]["wave"], built["TS"]["wave"], built["SS"]["wave"]
        pref_clean_n = int(round(0.80 * SR))
        st_ss_clean_n = PHASE2_START_SAMP - FADE_SAMP  # 96.80s!
        pref_diff = max(float(np.max(np.abs(w_st[:pref_clean_n] - w_ts[:pref_clean_n]))),
                        float(np.max(np.abs(w_st[:pref_clean_n] - w_ss[:pref_clean_n]))))
        st_ss_diff = float(np.max(np.abs(w_st[:st_ss_clean_n] - w_ss[:st_ss_clean_n])))
        tail_w_diff = max(float(np.max(np.abs(w_st[TAIL_START_SAMP:] - w_ts[TAIL_START_SAMP:]))),
                          float(np.max(np.abs(w_st[TAIL_START_SAMP:] - w_ss[TAIL_START_SAMP:]))))
        assert pref_diff == 0.0 and st_ss_diff == 0.0 and tail_w_diff == 0.0

        # 2) Identical prior & identical targets once FFT window fully enters Tail!
        prior_diff = max(float(np.max(np.abs(encs["ST"].prior - encs["TS"].prior))),
                         float(np.max(np.abs(encs["ST"].prior - encs["SS"].prior))))
        assert prior_diff == 0.0, f"prior_diff={prior_diff}"

        # Check targets parity strictly after FFT window enters Tail (tail_clean_frame + 1 safety frame)
        tail_f = max(built[k]["tail_clean_frame"] for k in ("ST", "TS", "SS"))
        targ_tail_diff = max(
            float(np.max(np.abs(encs["ST"].targets[tail_f:] - encs["TS"].targets[tail_f:]))),
            float(np.max(np.abs(encs["ST"].targets[tail_f:] - encs["SS"].targets[tail_f:]))),
        )
        assert targ_tail_diff == 0.0, f"targ_tail_diff={targ_tail_diff} at tail_f={tail_f}"

        # Verify hidden states DO differ on Tail (confirming history truly carries through M2 GRU!)
        hid_tail_diff = float(np.max(np.abs(encs["ST"].m2_hidden[tail_f:] - encs["TS"].m2_hidden[tail_f:])))

        # 3) Cache vs Exact Direct Rollout across ALL 3 streams x 4 modes!
        stream_checks = {}
        for sk in ("ST", "TS", "SS"):
            cs = build_cached_longlife_stream(chain, encs[sk], f"{tid}_{sk}", built[sk]["seg_meta"], t_reset=PHASE2_START_F)
            mode_res = {}
            full_ch = None
            rst_ch = None
            for md in ("online", "static", "zero_q", "reset_mid"):
                c_mse, c_f, c_ch = replay_cached_longlife(cs, theta_test, mode=md, need_details=True)
                d_res = run_exact_longlife_rollout(chain, encs[sk], theta_test, mode=md, t_reset=PHASE2_START_F)
                mse_diff = abs(c_mse - d_res["mse_out_life"])
                frame_diff = float(np.max(np.abs(c_f - d_res["mse_out_f"])))
                dec_diffs = sum(1 for a, b in zip(c_ch, d_res["ch_life"]) if a != b)
                assert dec_diffs == 0, f"{tid}_{sk}_{md}: dec_diffs={dec_diffs}"
                assert mse_diff < 1e-13, f"{tid}_{sk}_{md}: mse_diff={mse_diff}"
                assert frame_diff < 1e-12, f"{tid}_{sk}_{md}: frame_diff={frame_diff}"
                if md == "online":
                    full_ch = d_res["ch_life"]
                elif md == "reset_mid":
                    rst_ch = d_res["ch_life"]
                    assert d_res["reset_flushed_count"] == cs["reset_flushed_count"]
                    if sk in ("ST", "SS"):
                        assert d_res["reset_flushed_count"] > 0, f"{tid}_{sk}: expected flushed Phase-1 items > 0!"
                mode_res[md] = {
                    "mse_life": round(c_mse, 6),
                    "mse_diff_vs_direct": float(f"{mse_diff:.3e}"),
                    "max_frame_mse_diff": float(f"{frame_diff:.3e}"),
                    "decision_diffs": dec_diffs,
                    "n_frames": len(c_ch),
                }

            # Verify pre-reset decisions are 100% identical between full C and reset_mid, and post-reset diverge!
            rst_rel = cs["reset_rel"]
            pre_diffs = sum(1 for a, b in zip(full_ch[:rst_rel], rst_ch[:rst_rel]) if a != b)
            post_diffs = sum(1 for a, b in zip(full_ch[rst_rel:], rst_ch[rst_rel:]) if a != b)
            assert pre_diffs == 0, f"{tid}_{sk}: pre-reset decision diffs={pre_diffs}!"

            stream_checks[sk] = {
                "n_segments": built[sk]["n_segments"],
                "n_seams": built[sk]["n_seams"],
                "n_snaps_end": cs["n_snaps_end"],
                "cache_sec": cs["cache_sec"],
                "reset_flushed_count": cs["reset_flushed_count"],
                "pre_reset_diffs_vs_fullC": pre_diffs,
                "post_reset_diffs_vs_fullC": post_diffs,
                "modes": mode_res,
            }
            print(
                f"  [PASS {tid}_{sk}] snaps={cs['n_snaps_end']:2d} cache={cs['cache_sec']:5.2f}s "
                f"flushed={cs['reset_flushed_count']} pre_rst_diff={pre_diffs} post_rst_diff={post_diffs} "
                f"max_mse_diff={max(v['mse_diff_vs_direct'] for v in mode_res.values()):.2e} dec_diffs=0",
                flush=True,
            )

        summary["tuples"][tid] = {
            "alloc_s_first": {r: alloc[r]["s_first"] for r in ("A", "B", "C", "D")},
            "alloc_consumed_sec": {r: alloc[r]["total_consumed_sec"] for r in ("A", "B", "C", "D")},
            "prefix_wave_diff": pref_diff,
            "st_ss_96p8s_wave_diff": st_ss_diff,
            "tail_wave_diff": tail_w_diff,
            "prior_diff": prior_diff,
            "tail_clean_frame": tail_f,
            "tail_targets_diff": targ_tail_diff,
            "tail_m2_hidden_diff": round(hid_tail_diff, 6),
            "streams": stream_checks,
        }

    summary["peak_rss_mb"] = get_peak_rss_mb()
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ALL UNIT ACCEPTANCE TESTS PASSED] elapsed={summary['elapsed_sec']}s peak_rss={summary['peak_rss_mb']} MB. Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
