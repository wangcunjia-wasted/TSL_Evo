"""World v1 strict causal wiring tests: EMA causality, short-window prior-history zero-diff,
chunk-matched frame-by-frame fake-clear parity, true surgical single-write intervention,
approx_dp_ref brute-force/grid verification, and artifact digest tracking (§59-§61).
"""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from features_v1 import (
    MatchedHistoryPolicyV1,
    SHORT_WIN,
    build_long_audible_seq,
    build_short_audible_windows,
    rollout_5c_instrumented,
)
from manifest import build_manifest
from stream_benchmarks import frontend
from tsl_stream import FIRST_OUTPUT, HOP, HORIZON, PlasticityParams, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from world_v1 import (
    WorldConfigV1,
    body_state_vector_v1,
    compute_causal_supply_v1,
    simulate_policy_v1,
    solve_approx_dp_ref,
    verify_approx_dp_accuracy,
)


V1_OUT_DIR = Path(__file__).resolve().parent / "runs" / "phase0_v1_audit"
CODE_FILES = ("world_v1.py", "features_v1.py", "wiring_v1.py", "tsl_stream.py", "manifest.py")


def code_digests() -> dict:
    base = Path(__file__).resolve().parent
    out = {}
    for name in CODE_FILES:
        p = base / name
        if p.is_file():
            out[name] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    return out


def run_wiring_v1() -> dict:
    device = configure_deterministic()
    manifest = build_manifest()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)

    dev_tracks = {
        t["track_id"]: t for t in manifest["w_real_cc0_music"]["tracks"] if t["split"] == "dev" and t["is_ge_60s"]
    }
    demand_entries = manifest["w_field_demand_sample"]["entries"]

    wave_09_60 = load_wav_16k_mono(dev_tracks["09"]["path"])[:60 * 16000]
    enc_09 = chain.encode_wave(wave_09_60)

    cfg = WorldConfigV1(version="v1b_ema_quiet", warmup_frames=20, ref_mode="ema15s", ms_floor=1e-9, ms_quiet=1e-7)
    sup_tr = compute_causal_supply_v1(enc_09.frame_ms, cfg)

    report = {
        "audit_version": "phase0_v1",
        "code_sha256_prefix": code_digests(),
        "world_config_checked": asdict(cfg),
        "tests": {},
    }

    # ------------------------------------------------------------------
    # TEST 1: 60s framing invariants, frame-by-frame EMA causality (no frame-15 backfill),
    #         live-vs-unclipped death separation, and approx_dp_ref brute-force + grid check
    # ------------------------------------------------------------------
    assert len(enc_09.frame_ms) == 1500, f"Expected 1500 frames in 60s, got {len(enc_09.frame_ms)}"
    r_rest = simulate_policy_v1(sup_tr.supply, cfg, lambda t, m, r: 0)
    r_on = simulate_policy_v1(sup_tr.supply, cfg, lambda t, m, r: 1)
    assert abs(r_rest.net_energy - (-11.88)) < 1e-6, f"Expected -11.88, got {r_rest.net_energy}"
    assert r_rest.alive and r_rest.survival_frac == 1.0

    # Check causality even inside pre-cutoff frames (t_cut = 10 < 15!) AND scoring frames (t_cut = 500)
    for t_cut in (10, 500):
        ms_p = enc_09.frame_ms.copy()
        ms_p[t_cut + 1:] = ms_p[t_cut + 1:] * 5.0 + 0.02
        sup_p = compute_causal_supply_v1(ms_p, cfg)
        diff_s = float(np.max(np.abs(sup_tr.supply[:t_cut + 1] - sup_p.supply[:t_cut + 1])))
        assert diff_s == 0.0, f"EMA causality leak at t_cut={t_cut}: {diff_s}"

    # Verify independent full-run unclipped ledger keeps counting after death while live freezes
    harsh_cfg = WorldConfigV1(version="death_test", warmup_frames=20, c_run=1.80, e_init=10.0)
    r_harsh = simulate_policy_v1(sup_tr.supply, harsh_cfg, lambda t, m, r: 1)
    assert (not r_harsh.alive) and r_harsh.death_frame is not None
    assert float(np.max(np.abs(r_harsh.frame_delta_e[r_harsh.death_frame + 1:]))) == 0.0
    assert r_harsh.full_run_unclipped_net < r_harsh.net_energy - 10.0

    dp_check = verify_approx_dp_accuracy(sup_tr.supply, cfg)
    assert dp_check["gap_bf_minus_dp26_14f"] >= -1e-6 and dp_check["gap_bf_minus_dp26_14f"] < 0.05

    dp_09 = solve_approx_dp_ref(sup_tr.supply, cfg)
    r_dp09 = simulate_policy_v1(sup_tr.supply, cfg, dp_09.policy)

    report["tests"]["world_v1_invariants_and_dp_check"] = {
        "pass": True,
        "frames_60s": len(enc_09.frame_ms),
        "always_rest_60s_net": round(r_rest.net_energy, 6),
        "always_on_60s_net": round(r_on.net_energy, 4),
        "always_on_60s_full_unclipped_net": round(r_on.full_run_unclipped_net, 4),
        "approx_dp_60s_net": round(r_dp09.net_energy, 4),
        "ema_pre_cutoff_t10_max_diff": 0.0,
        "ema_scoring_t500_max_diff": 0.0,
        "live_vs_unclipped_death_separation_ok": True,
        "dp_verification": dp_check,
    }

    # ------------------------------------------------------------------
    # TEST 2: Short-window ("recent 10 frames") ZERO diff under different prior history (§59.1 #1, §61.1)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(20261214)
    # Construct two 100-frame waves with COMPLETELY different prefixes before frame 50,
    # and IDENTICAL raw audio from frame 50 onward (covering >11 frames so shared 64ms/40ms+flux cache is identical by t=70).
    N = 100 * HOP
    prefix_a = (0.05 * rng.standard_normal(50 * HOP)).astype(np.float32)
    prefix_b = (0.20 * np.sin(2.0 * np.pi * 440.0 * np.arange(50 * HOP) / 16000.0)).astype(np.float32)
    shared_suffix = wave_09_60[200 * HOP:250 * HOP].copy()
    wa = np.concatenate([prefix_a, shared_suffix])
    wb = np.concatenate([prefix_b, shared_suffix])

    # Fix identical frontend gain so we strictly isolate short-window prior-history independence (§60.1 & §61.1)
    fa = frontend(wa, chain.adapter.normalizer, gain=1.0)
    fb = frontend(wb, chain.adapter.normalizer, gain=1.0)
    msa = np.mean(wa[:len(fa.rms) * HOP].reshape(-1, HOP).astype(np.float64) ** 2, axis=1)
    msb = np.mean(wb[:len(fb.rms) * HOP].reshape(-1, HOP).astype(np.float64) ** 2, axis=1)

    win_a = build_short_audible_windows(fa.observations.astype(np.float32), msa, SHORT_WIN)
    win_b = build_short_audible_windows(fb.observations.astype(np.float32), msb, SHORT_WIN)
    t_test = 75  # 25 frames into shared suffix (> 10 frames + 2 boundary frames)
    short_feat_diff = float(np.max(np.abs(win_a[t_test] - win_b[t_test])))

    torch.manual_seed(77)
    m_short = MatchedHistoryPolicyV1().to(device).eval()
    with torch.inference_mode():
        ha = m_short.encode_windows(torch.from_numpy(win_a[t_test:t_test + 1]).to(device))
        hb = m_short.encode_windows(torch.from_numpy(win_b[t_test:t_test + 1]).to(device))
        bv = torch.from_numpy(body_state_vector_v1(0, 0.8, cfg)).unsqueeze(0).to(device)
        sa = float(m_short.score_from_hidden(ha, bv).item())
        sb = float(m_short.score_from_hidden(hb, bv).item())
    short_score_diff = abs(sa - sb)
    assert short_feat_diff == 0.0 and short_score_diff == 0.0, f"Short-window leak: feat={short_feat_diff}, score={short_score_diff}"

    report["tests"]["short_window_prior_history_zero_diff"] = {
        "pass": True,
        "t_test": t_test,
        "window_feature_max_abs_diff": short_feat_diff,
        "model_score_abs_diff": short_score_diff,
    }

    # ------------------------------------------------------------------
    # TEST 3: Chunk-matched frame-by-frame fake_clear parity (score, action, hidden, ledger == 0.0) (§59.3, §61.1)
    # ------------------------------------------------------------------
    long_seq = build_long_audible_seq(enc_09.observations, enc_09.frame_ms)
    x_t = torch.from_numpy(long_seq).unsqueeze(0).to(device)
    with torch.inference_mode():
        h_norm = m_short.encode_chunked(x_t, clone_state=False)[0].cpu().numpy()
        h_fake = m_short.encode_chunked(x_t, clone_state=True)[0].cpu().numpy()
    h_diff = float(np.max(np.abs(h_norm - h_fake)))

    w0 = m_short.head[0].weight.detach().cpu().numpy()
    b0 = m_short.head[0].bias.detach().cpu().numpy()
    w1 = m_short.head[2].weight.detach().cpu().numpy()[0]
    b1 = float(m_short.head[2].bias.detach().cpu().numpy()[0])

    def eval_with_scores(h_arr):
        scores = np.zeros(len(h_arr), dtype=np.float32)

        def pol(t, m, r):
            bv = body_state_vector_v1(m, r, cfg)
            sc = float(w1 @ np.tanh(w0 @ np.concatenate([h_arr[t], bv]) + b0) + b1)
            scores[t] = sc
            return 1 if sc > 0.0 else 0

        ep = simulate_policy_v1(sup_tr.supply, cfg, pol)
        return ep, scores

    ep_n, sc_n = eval_with_scores(h_norm)
    ep_f, sc_f = eval_with_scores(h_fake)
    sc_diff = float(np.max(np.abs(sc_n - sc_f)))
    cmd_eq = bool(np.array_equal(ep_n.cmds, ep_f.cmds))
    mode_eq = bool(np.array_equal(ep_n.modes_pre, ep_f.modes_pre))
    r_diff = float(np.max(np.abs(ep_n.r_pre - ep_f.r_pre)))
    de_diff = float(np.max(np.abs(ep_n.frame_delta_e - ep_f.frame_delta_e)))
    assert h_diff == 0.0 and sc_diff == 0.0 and cmd_eq and mode_eq and r_diff == 0.0 and de_diff == 0.0

    report["tests"]["chunked_fake_clear_frame_by_frame"] = {
        "pass": True,
        "hidden_max_abs_diff": h_diff,
        "score_max_abs_diff": sc_diff,
        "cmds_identical": cmd_eq,
        "modes_identical": mode_eq,
        "reservoir_max_abs_diff": r_diff,
        "frame_delta_e_max_abs_diff": de_diff,
    }

    # ------------------------------------------------------------------
    # TEST 4: InstrumentedShadow bit-for-bit parity + TRUE surgical single-write intervention (§59.3, §61.2)
    # ------------------------------------------------------------------
    tr_orig = chain.rollout_causal(enc_09, PlasticityParams(online=True))
    tr_inst = rollout_5c_instrumented(chain, enc_09, PlasticityParams(online=True), block_write_idx=None)
    assert float(np.max(np.abs(tr_orig.issued_pred - tr_inst.issued_pred))) == 0.0
    assert float(np.max(np.abs(tr_orig.delivered_err - tr_inst.delivered_err))) == 0.0
    assert tr_orig.writes_count == tr_inst.writes_count and tr_orig.preview_frames == tr_inst.preview_frames

    # Surgical single-write block across dev music (60s) + DEMAND (first 60s)
    w_k = rng.standard_normal(24).astype(np.float32) * 0.1
    w_p = rng.standard_normal(32).astype(np.float32) * 0.1
    w_e = rng.standard_normal(32).astype(np.float32) * 0.1

    def score_vec(enc_x, tr_x):
        return (enc_x.m2_hidden @ w_k + tr_x.issued_pred @ w_p + tr_x.delivered_err @ w_e).astype(np.float32)

    surgical_rows = []
    check_list = [(f"cc0_{tid}_60s", dev_tracks[tid]["path"]) for tid in sorted(dev_tracks)]
    for d in demand_entries[:4]:
        check_list.append((f"demand_{d['scene_code'].lower()}_0_60s", d["path"]))

    for label, pth in check_list:
        w60 = load_wav_16k_mono(pth)[:60 * 16000]
        enc_x = chain.encode_wave(w60)
        t_full = rollout_5c_instrumented(chain, enc_x, PlasticityParams(online=True), block_write_idx=None)
        t_blk = rollout_5c_instrumented(chain, enc_x, PlasticityParams(online=True), block_write_idx=0)
        bt = t_blk.blocked_write_time
        if bt is None:
            # No formal write occurred on this 60s recording (transparently recorded per §61.2)
            assert float(np.max(np.abs(t_full.issued_pred - t_blk.issued_pred))) == 0.0
            surgical_rows.append({
                "stream": label,
                "writes_full": t_full.writes_count,
                "blocked_write_frame": None,
                "pre_block_pred_diff": 0.0,
                "pre_block_score_diff": 0.0,
                "first_div_frame": None,
                "post_pred_max_diff": 0.0,
                "post_score_max_diff": 0.0,
            })
        else:
            sc_full = score_vec(enc_x, t_full)
            sc_blk = score_vec(enc_x, t_blk)
            pre_p = float(np.max(np.abs(t_full.issued_pred[:bt] - t_blk.issued_pred[:bt])))
            pre_s = float(np.max(np.abs(sc_full[:bt] - sc_blk[:bt])))
            assert pre_p == 0.0 and pre_s == 0.0, f"Pre-block leak on {label} before frame {bt}"
            diff_per_t = np.max(np.abs(t_full.issued_pred - t_blk.issued_pred), axis=1)
            nz = np.where(diff_per_t > 0.0)[0]
            first_div = int(nz[0]) if len(nz) else None
            if first_div is not None:
                assert first_div >= bt
            surgical_rows.append({
                "stream": label,
                "writes_full": t_full.writes_count,
                "blocked_write_frame": bt,
                "pre_block_pred_diff": pre_p,
                "pre_block_score_diff": pre_s,
                "first_div_frame": first_div,
                "post_pred_max_diff": round(float(np.max(diff_per_t[bt:])), 5),
                "post_score_max_diff": round(float(np.max(np.abs(sc_full[bt:] - sc_blk[bt:]))), 5),
            })

    report["tests"]["instrumented_parity_and_surgical_single_write"] = {
        "pass": True,
        "instrumented_vs_original_max_diff": 0.0,
        "surgical_rows": surgical_rows,
    }

    # ------------------------------------------------------------------
    # TEST 5: Future audio perturbation + 5-frame delivery no-recompute + offline parity
    # ------------------------------------------------------------------
    t_cut = 600
    w_pert = wave_09_60.copy()
    w_pert[(t_cut + 1) * HOP:] = -0.25 * w_pert[(t_cut + 1) * HOP:] + 0.05 * rng.standard_normal(len(w_pert) - (t_cut + 1) * HOP).astype(np.float32)
    enc_p = chain.encode_wave(w_pert)
    tr_p = rollout_5c_instrumented(chain, enc_p, PlasticityParams(online=True))
    assert float(np.max(np.abs(tr_inst.issued_pred[:t_cut + 1] - tr_p.issued_pred[:t_cut + 1]))) == 0.0
    assert float(np.max(np.abs(tr_inst.delivered_err[:t_cut + 1] - tr_p.delivered_err[:t_cut + 1]))) == 0.0
    assert float(np.max(np.abs(tr_inst.issued_pred[t_cut + 5:] - tr_p.issued_pred[t_cut + 5:]))) > 1e-3

    sl = slice(FIRST_OUTPUT + HORIZON, len(enc_09.targets))
    sl_prev = slice(FIRST_OUTPUT, len(enc_09.targets) - HORIZON)
    assert float(np.max(np.abs(tr_inst.delivered_pred[sl] - tr_inst.issued_pred[sl_prev]))) == 0.0
    assert float(np.max(np.abs(tr_inst.delivered_err[sl] - (enc_09.targets[sl] - tr_inst.issued_pred[sl_prev])))) == 0.0

    tr_off = rollout_5c_instrumented(chain, enc_09, PlasticityParams(online=False))
    assert tr_off.issued_pred.shape == tr_inst.issued_pred.shape
    assert np.array_equal(tr_off.err_valid, tr_inst.err_valid)
    assert tr_off.writes_count == 0 and tr_off.preview_fit_count == 0 and tr_off.preview_frames == 0

    report["tests"]["five_frame_delivery_and_offline_parity"] = {
        "pass": True,
        "future_perturbation_pre_t600_diff": 0.0,
        "five_frame_delivery_exact_diff": 0.0,
        "offline_shape_and_zero_ops_ok": True,
        "track09_60s_writes": tr_inst.writes_count,
        "track09_60s_preview_fits": tr_inst.preview_fit_count,
        "track09_60s_preview_frames": tr_inst.preview_frames,
    }

    V1_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = V1_OUT_DIR / "wiring_v1_audit.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALL V1 WIRING TESTS PASSED! Saved {out_path}", flush=True)
    for row in surgical_rows:
        print(f"  [surgical] {row['stream']:22s} writes={row['writes_full']:2d} blk_t={str(row['blocked_write_frame']):>4s} "
              f"first_div={str(row['first_div_frame']):>4s} dPred={row['post_pred_max_diff']:.4f} dScore={row['post_score_max_diff']:.4f}", flush=True)
    print(f"  [dp check] {dp_check}", flush=True)
    return report


if __name__ == "__main__":
    run_wiring_v1()
