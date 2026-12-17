"""Path 1 Small 2x2 Action-Training Diagnostic + Visible-Supply Strip + Input-Gain Counterfactual
+ Same-Action-Head 5C Switch Replay (§63.1 & §63.3 #1).

Keeps World v1c, all 10 DEMAND sources, original fold prices, and W20 primary strictly unchanged.
Sealed music test split is NEVER touched.
"""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn

from audit_v1_table1 import (
    DEMAND_60S_STARTS_SEC,
    fit_raw_loudness_quantiles,
    slice_wave_60s,
)
from audit_v1_tables23 import (
    EPOCHS_5C,
    EPOCHS_HIST,
    FEE_PER_PREVIEW_FIT,
    FEE_PER_WRITE,
    SEEDS,
    avg_ep_dicts,
    count_params,
    make_5c_input,
    pack_ep,
    rollout_trained_model,
    vectorized_select_threshold,
)
from features_v1 import (
    AudibleNorm,
    FiveCPolicyV1,
    MatchedHistoryPolicyV1,
    SHORT_WIN,
    build_long_audible_seq,
    build_short_audible_windows,
    build_short_generic_windows,
    build_vis_supply_seq,
    fit_audible_norm,
    raw_base_channels,
    rollout_5c_instrumented,
)
from manifest import build_manifest
from tsl_stream import FIRST_OUTPUT, PlasticityParams, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR, code_digests
from world_v1 import (
    WorldConfigV1,
    body_state_vector_v1,
    breakeven_active_frames,
    calibrate_c_run_from_train_sources,
    compute_causal_supply_v1,
    simulate_policy_v1,
    solve_approx_dp_ref,
)


def build_prefix15_rel_long(obs34: np.ndarray, frame_ms: np.ndarray, prefix_n: int = FIRST_OUTPUT) -> np.ndarray:
    """§63.3 #1: Birth-prefix 15-frame relative log_ms (zero future info, zero running EMA state).
    Preserves diff(log_ms), remaining 10 channels, and exact 12 dims.
    """
    log_ms, spec10 = raw_base_channels(obs34, frame_ms)
    ref = float(np.mean(log_ms[:prefix_n]))
    rel = (log_ms - ref).astype(np.float32)
    diff = np.zeros_like(rel)
    if len(rel) > 1:
        diff[1:] = rel[1:] - rel[:-1]
    return np.concatenate([rel[:, None], diff[:, None], spec10], axis=1).astype(np.float32)


def build_prefix15_rel_short(obs34: np.ndarray, frame_ms: np.ndarray, win: int = SHORT_WIN, prefix_n: int = FIRST_OUTPUT) -> np.ndarray:
    """Slice 10-frame window FIRST, THEN diff inside window with diff[0]=0.0, using birth-prefix-15 relative log_ms."""
    log_ms, spec10 = raw_base_channels(obs34, frame_ms)
    ref = float(np.mean(log_ms[:prefix_n]))
    rel = (log_ms - ref).astype(np.float32)
    T = len(rel)
    pad_log = np.zeros(T + win - 1, dtype=np.float32)
    pad_log[win - 1:] = rel
    win_log = np.lib.stride_tricks.sliding_window_view(pad_log, win, axis=0)
    win_diff = np.zeros_like(win_log)
    win_diff[:, 1:] = win_log[:, 1:] - win_log[:, :-1]
    pad_spec = np.zeros((T + win - 1, spec10.shape[1]), dtype=np.float32)
    pad_spec[win - 1:] = spec10
    win_spec = np.transpose(np.lib.stride_tricks.sliding_window_view(pad_spec, win, axis=0), (0, 2, 1))
    return np.ascontiguousarray(np.concatenate([win_log[:, :, None], win_diff[:, :, None], win_spec], axis=2), dtype=np.float32)


def encode_seg_p1(chain: Stage6M2Chain, wave: np.ndarray, tag: str) -> dict:
    enc = chain.encode_wave(wave)
    tr_on = rollout_5c_instrumented(chain, enc, PlasticityParams(online=True))
    tr_off = rollout_5c_instrumented(chain, enc, PlasticityParams(online=False))
    # Also prepare 0.5x auditory input gain counterfactual features (strictly auditory-side only!)
    enc_half = chain.encode_wave(wave * 0.5)
    return {
        "tag": tag,
        "frames": len(enc.frame_ms),
        "obs34": enc.observations,
        "frame_ms": enc.frame_ms,
        "m2_hidden": enc.m2_hidden,
        "tr_on": tr_on,
        "tr_off": tr_off,
        "long_raw": build_long_audible_seq(enc.observations, enc.frame_ms),
        "short_raw": build_short_audible_windows(enc.observations, enc.frame_ms, SHORT_WIN),
        "long_pre15": build_prefix15_rel_long(enc.observations, enc.frame_ms),
        "short_pre15": build_prefix15_rel_short(enc.observations, enc.frame_ms, SHORT_WIN),
        # 0.5x auditory-input counterfactual features (world supply stays 1.0x!)
        "long_raw_half": build_long_audible_seq(enc_half.observations, enc_half.frame_ms),
        "short_raw_half": build_short_audible_windows(enc_half.observations, enc_half.frame_ms, SHORT_WIN),
        "long_pre15_half": build_prefix15_rel_long(enc_half.observations, enc_half.frame_ms),
        "short_pre15_half": build_prefix15_rel_short(enc_half.observations, enc_half.frame_ms, SHORT_WIN),
    }


def pick_primary_simple_on_train(train_source_segs: list[list[dict]], cfg: WorldConfigV1, loud_cfg: dict) -> dict:
    """§63.3 #1: Pre-select strongest simple baseline strictly on train recordings BEFORE scoring held-out."""
    ts, tp = loud_cfg["th_start"], loud_cfg["th_stop"]
    totals = {"always_rest": [], "always_on": [], "current_loudness_raw": []}
    for segs in train_source_segs:
        r_r, r_o, r_l = [], [], []
        for seg in segs:
            sup = compute_causal_supply_v1(seg["frame_ms"], cfg).supply
            lms = np.log(np.maximum(seg["frame_ms"], 0.0) + 1e-12)
            r_r.append(simulate_policy_v1(sup, cfg, lambda t, m, r: 0, compute_unclipped=False).net_energy)
            r_o.append(simulate_policy_v1(sup, cfg, lambda t, m, r: 1, compute_unclipped=False).net_energy)
            r_l.append(simulate_policy_v1(sup, cfg, lambda t, m, r: 1 if (lms[t] >= ts if m == 0 else lms[t] >= tp) else 0, compute_unclipped=False).net_energy)
        totals["always_rest"].append(float(np.mean(r_r)))
        totals["always_on"].append(float(np.mean(r_o)))
        totals["current_loudness_raw"].append(float(np.mean(r_l)))
    means = {k: round(float(np.mean(v)), 3) for k, v in totals.items()}
    winner = max(means, key=lambda k: means[k])
    return {"winner": winner, "train_means": means}


def train_model_flex(
    train_prep: list[dict],
    cfg: WorldConfigV1,
    fkey: str,
    *,
    is_short: bool,
    is_5c: bool,
    equal_weight: bool,
    seed: int,
    device: torch.device,
    epochs: int,
) -> tuple[nn.Module, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FiveCPolicyV1(100, 5, 32).to(device) if is_5c else MatchedHistoryPolicyV1(12, 5, 32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    B = len(train_prep)
    T = train_prep[0][fkey].shape[0]
    X_batch = torch.from_numpy(np.stack([item[fkey] for item in train_prep], axis=0)).to(device)
    flat_idx = torch.from_numpy(np.concatenate([item["t_idx"] + i * T for i, item in enumerate(train_prep)])).to(device)
    bodies_t = torch.from_numpy(np.concatenate([item["bodies"] for item in train_prep], axis=0)).to(device)
    advs_t = torch.from_numpy(np.concatenate([item["advs"] for item in train_prep], axis=0)).to(device)
    y_bin = (advs_t > 0.0).float()

    if equal_weight:
        wts = torch.ones_like(advs_t)
    else:
        wts = torch.clamp(advs_t.abs(), min=0.05, max=4.0)
        wts = wts / wts.mean()

    if is_short:
        X_flat = X_batch.reshape(B * T, X_batch.shape[2], X_batch.shape[3])

    bce = nn.BCEWithLogitsLoss(reduction="none")
    model.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        if is_short:
            h_flat = model.encode_windows(X_flat)
        else:
            out, _ = model.gru(X_batch)
            h_flat = out.reshape(B * T, -1)
        logits = model.score_from_hidden(h_flat[flat_idx], bodies_t)
        loss = (bce(logits, y_bin) * wts).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    model.eval()
    with torch.inference_mode():
        if is_short:
            h_all_np = model.encode_windows(X_flat).reshape(B, T, -1).cpu().numpy()
        else:
            h_all_np = model.encode_chunked(X_batch, clone_state=False).cpu().numpy()

    w0 = model.head[0].weight.detach().cpu().numpy()
    b0 = model.head[0].bias.detach().cpu().numpy()
    w1 = model.head[2].weight.detach().cpu().numpy()[0]
    b1 = float(model.head[2].bias.detach().cpu().numpy()[0])
    h_proj = np.einsum("btd,hd->bth", h_all_np, w0[:, :32]) + b0
    sups = np.stack([item["supply"] for item in train_prep], axis=0)
    best_th = vectorized_select_threshold(sups, h_proj, w0[:, 32:], w1, b1, cfg)
    return model, best_th


def mode_diagnostics(ep, scores: np.ndarray, dp, cfg: WorldConfigV1) -> dict:
    """§63.3: Per-mode score stats, start/stop recall vs approx_dp_ref, active duration before death."""
    W = cfg.warmup_frames
    sf = cfg.start_frame
    live = ep.alive_pre.copy()
    live[:sf] = False
    modes = ep.modes_pre
    cmds = ep.cmds
    r_pre = ep.r_pre

    idle_m = live & (modes == 0)
    warm_m = live & (modes > 0) & (modes < W)
    act_m = live & (modes == W)

    # Compute DP label on visited live IDLE & ACTIVE frames
    idle_idx = np.where(idle_m)[0]
    act_idx = np.where(act_m)[0]
    start_pos = [t for t in idle_idx if dp.advantage(int(t), 0, float(r_pre[t])) > 0.0]
    stop_pos = [t for t in act_idx if dp.advantage(int(t), W, float(r_pre[t])) < 0.0]

    start_recall = float(np.mean([cmds[t] == 1 for t in start_pos])) if start_pos else None
    stop_recall = float(np.mean([cmds[t] == 0 for t in stop_pos])) if stop_pos else None
    act_before_death_sec = round(float(np.sum(act_m & (cmds == 1))) * 0.04, 2)

    def mstat(mask):
        if not np.any(mask):
            return {"n": 0, "mean_score": None, "cmd1_rate": None}
        return {
            "n": int(np.sum(mask)),
            "mean_score": round(float(np.mean(scores[mask])), 3),
            "cmd1_rate": round(float(np.mean(cmds[mask])), 4),
        }

    return {
        "idle": mstat(idle_m),
        "warm": mstat(warm_m),
        "active": mstat(act_m),
        "start_recall": None if start_recall is None else round(start_recall, 4),
        "stop_recall": None if stop_recall is None else round(stop_recall, 4),
        "active_sec_before_death": act_before_death_sec,
    }


def run_fold_path1(
    train_source_segs: list[list[dict]],
    eval_sources: list[tuple[str, list[dict], dict | None]],
    base_v1b: WorldConfigV1,
    device: torch.device,
) -> dict:
    tr_sups = [[compute_causal_supply_v1(seg["frame_ms"], base_v1b).supply for seg in segs] for segs in train_source_segs]
    c_run = round(calibrate_c_run_from_train_sources(tr_sups, base_v1b), 4)
    cfg = replace(base_v1b, version="v1c_final_price", c_run=c_run)

    flat_train = [seg for segs in train_source_segs for seg in segs]
    tr_pairs = [[(seg["frame_ms"], compute_causal_supply_v1(seg["frame_ms"], cfg).supply) for seg in segs] for segs in train_source_segs]
    loud_cfg = fit_raw_loudness_quantiles(tr_pairs, cfg)
    primary_simple = pick_primary_simple_on_train(train_source_segs, cfg, loud_cfg)

    norm_raw = fit_audible_norm([seg["long_raw"] for seg in flat_train], cfg.start_frame)
    norm_pre15 = fit_audible_norm([seg["long_pre15"] for seg in flat_train], cfg.start_frame)
    vis_seqs = [
        build_vis_supply_seq(seg["obs34"], st.s_raw, st.supply)
        for seg in flat_train
        for st in (compute_causal_supply_v1(seg["frame_ms"], cfg),)
    ]
    norm_vis = fit_audible_norm(vis_seqs, cfg.start_frame)

    # Prepare live-only DP training targets (strictly excluding dead frames!)
    ts, tp = loud_cfg["th_start"], loud_cfg["th_stop"]
    train_prep = []
    for seg in flat_train:
        st = compute_causal_supply_v1(seg["frame_ms"], cfg)
        sup = st.supply
        lms = np.log(np.maximum(seg["frame_ms"], 0.0) + 1e-12)
        dp = solve_approx_dp_ref(sup, cfg, n_r=26)
        ep_dp = simulate_policy_v1(sup, cfg, dp.policy, compute_unclipped=False)
        ep_rest = simulate_policy_v1(sup, cfg, lambda t, m, r: 0, compute_unclipped=False)
        ep_loud = simulate_policy_v1(sup, cfg, lambda t, m, r: 1 if (lms[t] >= ts if m == 0 else lms[t] >= tp) else 0, compute_unclipped=False)

        t_idx, bodies, advs = [], [], []
        for ep in (ep_dp, ep_loud, ep_rest):
            for t in range(cfg.start_frame, len(sup)):
                if not ep.alive_pre[t]:
                    continue
                m = int(ep.modes_pre[t])
                r = float(ep.r_pre[t])
                t_idx.append(t)
                bodies.append(body_state_vector_v1(m, r, cfg))
                advs.append(dp.advantage(t, m, r))

        lr = norm_raw.transform(seg["long_raw"])
        sr = norm_raw.transform(seg["short_raw"])
        lp = norm_pre15.transform(seg["long_pre15"])
        sp = norm_pre15.transform(seg["short_pre15"])
        vr = build_vis_supply_seq(seg["obs34"], st.s_raw, sup)
        lv = norm_vis.transform(vr)
        sv = norm_vis.transform(build_short_generic_windows(vr, SHORT_WIN))

        train_prep.append({
            "supply": sup,
            "short_raw": sr, "long_raw": lr,
            "short_pre15": sp, "long_pre15": lp,
            "short_vis": sv, "long_vis": lv,
            "5c_off_pre15": make_5c_input(lp, seg["m2_hidden"], seg["tr_off"]),
            "5c_on_pre15": make_5c_input(lp, seg["m2_hidden"], seg["tr_on"]),
            "t_idx": np.asarray(t_idx, dtype=np.int64),
            "bodies": np.asarray(bodies, dtype=np.float32),
            "advs": np.asarray(advs, dtype=np.float32),
        })

    # Train 2x2 factorial cells (short & long) + visible_supply (eq & adv) + 5C-ON/OFF (eq_weight on pre15)
    cells = {
        "raw_adv": ("short_raw", "long_raw", False),
        "raw_eq": ("short_raw", "long_raw", True),
        "pre15_adv": ("short_pre15", "long_pre15", False),
        "pre15_eq": ("short_pre15", "long_pre15", True),
        "vis_adv": ("short_vis", "long_vis", False),
        "vis_eq": ("short_vis", "long_vis", True),
    }
    trained = {}
    for cname, (sk, lk, eq) in cells.items():
        trained[cname] = {
            "short": [train_model_flex(train_prep, cfg, sk, is_short=True, is_5c=False, equal_weight=eq, seed=sd, device=device, epochs=EPOCHS_HIST) for sd in SEEDS],
            "long": [train_model_flex(train_prep, cfg, lk, is_short=False, is_5c=False, equal_weight=eq, seed=sd, device=device, epochs=EPOCHS_HIST) for sd in SEEDS],
        }
    trained_5c = {
        "off_eq": [train_model_flex(train_prep, cfg, "5c_off_pre15", is_short=False, is_5c=True, equal_weight=True, seed=sd, device=device, epochs=EPOCHS_5C) for sd in SEEDS],
        "on_eq": [train_model_flex(train_prep, cfg, "5c_on_pre15", is_short=False, is_5c=True, equal_weight=True, seed=sd, device=device, epochs=EPOCHS_5C) for sd in SEEDS],
    }

    def eval_seg(seg: dict, do_gain_cf: bool = True) -> dict:
        st = compute_causal_supply_v1(seg["frame_ms"], cfg)
        sup = st.supply
        lms = np.log(np.maximum(seg["frame_ms"], 0.0) + 1e-12)
        dp = solve_approx_dp_ref(sup, cfg, n_r=26)

        simples = {
            "always_rest": pack_ep(simulate_policy_v1(sup, cfg, lambda t, m, r: 0)),
            "always_on": pack_ep(simulate_policy_v1(sup, cfg, lambda t, m, r: 1)),
            "current_loudness_raw": pack_ep(simulate_policy_v1(sup, cfg, lambda t, m, r: 1 if (lms[t] >= ts if m == 0 else lms[t] >= tp) else 0)),
            "approx_dp_ref": pack_ep(simulate_policy_v1(sup, cfg, dp.policy)),
        }

        feats = {
            "short_raw": norm_raw.transform(seg["short_raw"]),
            "long_raw": norm_raw.transform(seg["long_raw"]),
            "short_pre15": norm_pre15.transform(seg["short_pre15"]),
            "long_pre15": norm_pre15.transform(seg["long_pre15"]),
            "short_raw_half": norm_raw.transform(seg["short_raw_half"]),
            "long_raw_half": norm_raw.transform(seg["long_raw_half"]),
            "short_pre15_half": norm_pre15.transform(seg["short_pre15_half"]),
            "long_pre15_half": norm_pre15.transform(seg["long_pre15_half"]),
        }
        vr = build_vis_supply_seq(seg["obs34"], st.s_raw, sup)
        feats["long_vis"] = norm_vis.transform(vr)
        feats["short_vis"] = norm_vis.transform(build_short_generic_windows(vr, SHORT_WIN))

        cell_out = {}
        for cname, (sk, lk, _) in cells.items():
            s_rows = []
            for s_idx, sd in enumerate(SEEDS):
                m_sh, th_sh = trained[cname]["short"][s_idx]
                m_lg, th_lg = trained[cname]["long"][s_idx]

                ep_sh, _, sc_sh = rollout_trained_model(m_sh, th_sh, feats[sk], sup, cfg, is_short=True, device=device)
                ep_lg, h_lg, sc_lg = rollout_trained_model(m_lg, th_lg, feats[lk], sup, cfg, is_short=False, clone_state=False, device=device)
                ep_fk, h_fk, sc_fk = rollout_trained_model(m_lg, th_lg, feats[lk], sup, cfg, is_short=False, clone_state=True, device=device)
                ep_strip, _, _ = rollout_trained_model(m_lg, th_lg, feats[sk], sup, cfg, is_short=True, device=device)

                assert float(np.max(np.abs(h_lg - h_fk))) == 0.0 and float(np.max(np.abs(sc_lg - sc_fk))) == 0.0
                assert np.array_equal(ep_lg.cmds, ep_fk.cmds)

                row = {
                    "seed": sd,
                    "th_short": th_sh,
                    "th_long": th_lg,
                    "short": pack_ep(ep_sh),
                    "long": pack_ep(ep_lg),
                    "long_stripped_10f": pack_ep(ep_strip),
                    "dLS": round(ep_lg.net_energy - ep_sh.net_energy, 3),
                    "dL_strip": round(ep_lg.net_energy - ep_strip.net_energy, 3),
                    "short_diag": mode_diagnostics(ep_sh, sc_sh, dp, cfg),
                    "long_diag": mode_diagnostics(ep_lg, sc_lg, dp, cfg),
                }
                # Auditory-only 0.5x input gain counterfactual (world supply fixed at 1.0x!)
                if do_gain_cf and cname in ("raw_eq", "pre15_eq"):
                    ep_sh_h, _, _ = rollout_trained_model(m_sh, th_sh, feats[f"{sk}_half"], sup, cfg, is_short=True, device=device)
                    ep_lg_h, _, _ = rollout_trained_model(m_lg, th_lg, feats[f"{lk}_half"], sup, cfg, is_short=False, device=device)
                    row["gain05_short_cmd_flip"] = round(float(np.mean(ep_sh.cmds[cfg.start_frame:] != ep_sh_h.cmds[cfg.start_frame:])), 4)
                    row["gain05_long_cmd_flip"] = round(float(np.mean(ep_lg.cmds[cfg.start_frame:] != ep_lg_h.cmds[cfg.start_frame:])), 4)
                    row["gain05_short_dnet"] = round(ep_sh_h.net_energy - ep_sh.net_energy, 3)
                    row["gain05_long_dnet"] = round(ep_lg_h.net_energy - ep_lg.net_energy, 3)
                s_rows.append(row)

            cell_out[cname] = {
                "short": avg_ep_dicts([r["short"] for r in s_rows]),
                "long": avg_ep_dicts([r["long"] for r in s_rows]),
                "long_stripped_10f": avg_ep_dicts([r["long_stripped_10f"] for r in s_rows]),
                "dLS": round(float(np.mean([r["dLS"] for r in s_rows])), 3),
                "dL_strip": round(float(np.mean([r["dL_strip"] for r in s_rows])), 3),
                "per_seed": s_rows,
            }

        # Same-Action-Head Paired 5C Switch Replay (§63.1, equal_weight on pre15)
        x_off = make_5c_input(feats["long_pre15"], seg["m2_hidden"], seg["tr_off"])
        x_on = make_5c_input(feats["long_pre15"], seg["m2_hidden"], seg["tr_on"])
        fee_vec = (
            seg["tr_on"].write_events_at.astype(np.float64) * FEE_PER_WRITE
            + seg["tr_on"].preview_fits_at.astype(np.float64) * FEE_PER_PREVIEW_FIT
        )
        fc_rows = []
        for s_idx, sd in enumerate(SEEDS):
            m_off, th_off = trained_5c["off_eq"][s_idx]
            m_on, th_on = trained_5c["on_eq"][s_idx]
            # Native arm rollouts
            ep_off_native, _, _ = rollout_trained_model(m_off, th_off, x_off, sup, cfg, is_short=False, device=device)
            ep_on_native, _, _ = rollout_trained_model(m_on, th_on, x_on, sup, cfg, is_short=False, device=device)
            ep_on_paid, _, _ = rollout_trained_model(m_on, th_on, x_on, sup, cfg, is_short=False, extra_cost=fee_vec, device=device)
            # Same-head switched-input paired replays!
            ep_onHead_offIn, _, _ = rollout_trained_model(m_on, th_on, x_off, sup, cfg, is_short=False, device=device)
            ep_offHead_onIn, _, _ = rollout_trained_model(m_off, th_off, x_on, sup, cfg, is_short=False, device=device)
            fc_rows.append({
                "seed": sd,
                "off_native": pack_ep(ep_off_native),
                "on_native_unpaid": pack_ep(ep_on_native),
                "on_native_paid": pack_ep(ep_on_paid),
                "onHead_offInput": pack_ep(ep_onHead_offIn),
                "offHead_onInput": pack_ep(ep_offHead_onIn),
                "d_native_unpaid": round(ep_on_native.net_energy - ep_off_native.net_energy, 3),
                "d_native_paid": round(ep_on_paid.net_energy - ep_off_native.net_energy, 3),
                "d_sameHead_onTrained_onMinusOff": round(ep_on_native.net_energy - ep_onHead_offIn.net_energy, 3),
                "d_sameHead_offTrained_onMinusOff": round(ep_offHead_onIn.net_energy - ep_off_native.net_energy, 3),
            })

        fivec_block = {
            "off_native": avg_ep_dicts([r["off_native"] for r in fc_rows]),
            "on_native_unpaid": avg_ep_dicts([r["on_native_unpaid"] for r in fc_rows]),
            "on_native_paid": avg_ep_dicts([r["on_native_paid"] for r in fc_rows]),
            "onHead_offInput": avg_ep_dicts([r["onHead_offInput"] for r in fc_rows]),
            "offHead_onInput": avg_ep_dicts([r["offHead_onInput"] for r in fc_rows]),
            "d_native_unpaid": round(float(np.mean([r["d_native_unpaid"] for r in fc_rows])), 3),
            "d_native_paid": round(float(np.mean([r["d_native_paid"] for r in fc_rows])), 3),
            "d_sameHead_onTrained_onMinusOff": round(float(np.mean([r["d_sameHead_onTrained_onMinusOff"] for r in fc_rows])), 3),
            "d_sameHead_offTrained_onMinusOff": round(float(np.mean([r["d_sameHead_offTrained_onMinusOff"] for r in fc_rows])), 3),
            "per_seed": fc_rows,
        }
        return {"simples": simples, "cells": cell_out, "fivec_eq_pre15": fivec_block}

    def agg_source(src_name: str, seg_evals: list[dict]) -> dict:
        out = {
            "source": src_name,
            "c_run": c_run,
            "breakeven_active_frames": breakeven_active_frames(cfg),
            "train_primary_simple": primary_simple,
            "simples": {k: avg_ep_dicts([e["simples"][k] for e in seg_evals]) for k in seg_evals[0]["simples"]},
            "cells": {},
        }
        for cname in cells:
            per_seed_src = []
            for s_idx, sd in enumerate(SEEDS):
                ps = {
                    "seed": sd,
                    "th_short": seg_evals[0]["cells"][cname]["per_seed"][s_idx]["th_short"],
                    "th_long": seg_evals[0]["cells"][cname]["per_seed"][s_idx]["th_long"],
                    "short_net": round(float(np.mean([e["cells"][cname]["per_seed"][s_idx]["short"]["net"] for e in seg_evals])), 3),
                    "long_net": round(float(np.mean([e["cells"][cname]["per_seed"][s_idx]["long"]["net"] for e in seg_evals])), 3),
                    "dLS": round(float(np.mean([e["cells"][cname]["per_seed"][s_idx]["dLS"] for e in seg_evals])), 3),
                    "dL_strip": round(float(np.mean([e["cells"][cname]["per_seed"][s_idx]["dL_strip"] for e in seg_evals])), 3),
                }
                sr_vals = [e["cells"][cname]["per_seed"][s_idx]["long_diag"]["start_recall"] for e in seg_evals if e["cells"][cname]["per_seed"][s_idx]["long_diag"]["start_recall"] is not None]
                st_vals = [e["cells"][cname]["per_seed"][s_idx]["long_diag"]["stop_recall"] for e in seg_evals if e["cells"][cname]["per_seed"][s_idx]["long_diag"]["stop_recall"] is not None]
                ps["long_start_recall"] = round(float(np.mean(sr_vals)), 4) if sr_vals else None
                ps["long_stop_recall"] = round(float(np.mean(st_vals)), 4) if st_vals else None
                if "gain05_long_cmd_flip" in seg_evals[0]["cells"][cname]["per_seed"][s_idx]:
                    ps["gain05_short_flip"] = round(float(np.mean([e["cells"][cname]["per_seed"][s_idx]["gain05_short_cmd_flip"] for e in seg_evals])), 4)
                    ps["gain05_long_flip"] = round(float(np.mean([e["cells"][cname]["per_seed"][s_idx]["gain05_long_cmd_flip"] for e in seg_evals])), 4)
                    ps["gain05_short_dnet"] = round(float(np.mean([e["cells"][cname]["per_seed"][s_idx]["gain05_short_dnet"] for e in seg_evals])), 3)
                    ps["gain05_long_dnet"] = round(float(np.mean([e["cells"][cname]["per_seed"][s_idx]["gain05_long_dnet"] for e in seg_evals])), 3)
                per_seed_src.append(ps)
            out["cells"][cname] = {
                "short": avg_ep_dicts([e["cells"][cname]["short"] for e in seg_evals]),
                "long": avg_ep_dicts([e["cells"][cname]["long"] for e in seg_evals]),
                "long_stripped_10f": avg_ep_dicts([e["cells"][cname]["long_stripped_10f"] for e in seg_evals]),
                "dLS": round(float(np.mean([e["cells"][cname]["dLS"] for e in seg_evals])), 3),
                "dL_strip": round(float(np.mean([e["cells"][cname]["dL_strip"] for e in seg_evals])), 3),
                "per_seed": per_seed_src,
            }

        fc_keys = ("off_native", "on_native_unpaid", "on_native_paid", "onHead_offInput", "offHead_onInput")
        fc_dkeys = ("d_native_unpaid", "d_native_paid", "d_sameHead_onTrained_onMinusOff", "d_sameHead_offTrained_onMinusOff")
        out["fivec_eq_pre15"] = {
            **{k: avg_ep_dicts([e["fivec_eq_pre15"][k] for e in seg_evals]) for k in fc_keys},
            **{dk: round(float(np.mean([e["fivec_eq_pre15"][dk] for e in seg_evals])), 3) for dk in fc_dkeys},
            "per_seed": [
                {
                    "seed": sd,
                    "d_native_unpaid": round(float(np.mean([e["fivec_eq_pre15"]["per_seed"][s_idx]["d_native_unpaid"] for e in seg_evals])), 3),
                    "d_native_paid": round(float(np.mean([e["fivec_eq_pre15"]["per_seed"][s_idx]["d_native_paid"] for e in seg_evals])), 3),
                    "d_sameHead_onTrained": round(float(np.mean([e["fivec_eq_pre15"]["per_seed"][s_idx]["d_sameHead_onTrained_onMinusOff"] for e in seg_evals])), 3),
                    "d_sameHead_offTrained": round(float(np.mean([e["fivec_eq_pre15"]["per_seed"][s_idx]["d_sameHead_offTrained_onMinusOff"] for e in seg_evals])), 3),
                }
                for s_idx, sd in enumerate(SEEDS)
            ],
        }
        return out

    rows_60, rows_full = [], []
    for src_name, segs60, full_seg in eval_sources:
        rows_60.append(agg_source(src_name, [eval_seg(s, do_gain_cf=True) for s in segs60]))
        if full_seg is not None:
            rows_full.append(agg_source(f"{src_name}_full", [eval_seg(full_seg, do_gain_cf=False)]))
    return {"per_source_60s": rows_60, "per_source_full": rows_full}


def summarize_p1(rows: list[dict]) -> dict:
    out = {"n_sources": len(rows)}
    out["simples"] = {k: avg_ep_dicts([r["simples"][k] for r in rows]) for k in rows[0]["simples"]}
    # Primary train-selected simple baseline score on held-out
    prim_nets = [r["simples"][r["train_primary_simple"]["winner"]]["net"] for r in rows]
    out["train_selected_primary_simple_mean_net"] = round(float(np.mean(prim_nets)), 3)
    out["cells"] = {}
    for cname in rows[0]["cells"]:
        dls = [r["cells"][cname]["dLS"] for r in rows]
        dst = [r["cells"][cname]["dL_strip"] for r in rows]
        out["cells"][cname] = {
            "short_net": round(float(np.mean([r["cells"][cname]["short"]["net"] for r in rows])), 3),
            "long_net": round(float(np.mean([r["cells"][cname]["long"]["net"] for r in rows])), 3),
            "short_alive": round(float(np.mean([r["cells"][cname]["short"]["alive"] for r in rows])), 3),
            "long_alive": round(float(np.mean([r["cells"][cname]["long"]["alive"] for r in rows])), 3),
            "short_startups": round(float(np.mean([r["cells"][cname]["short"]["startups"] for r in rows])), 2),
            "long_startups": round(float(np.mean([r["cells"][cname]["long"]["startups"] for r in rows])), 2),
            "dLS_mean": round(float(np.mean(dls)), 3),
            "dLS_median": round(float(np.median(dls)), 3),
            "long_wins_vs_short": f"{sum(1 for x in dls if x > 0)}/{len(dls)}",
            "long_beats_primary_simple": f"{sum(1 for r, p in zip(rows, prim_nets) if r['cells'][cname]['long']['net'] > p)}/{len(rows)}",
            "dL_strip_mean": round(float(np.mean(dst)), 3),
            "dL_strip_median": round(float(np.median(dst)), 3),
        }
    fc = [r["fivec_eq_pre15"] for r in rows]
    out["fivec_eq_pre15"] = {
        "off_native_net": round(float(np.mean([x["off_native"]["net"] for x in fc])), 3),
        "on_native_unpaid_net": round(float(np.mean([x["on_native_unpaid"]["net"] for x in fc])), 3),
        "on_native_paid_net": round(float(np.mean([x["on_native_paid"]["net"] for x in fc])), 3),
        "d_native_unpaid_mean": round(float(np.mean([x["d_native_unpaid"] for x in fc])), 3),
        "d_native_paid_mean": round(float(np.mean([x["d_native_paid"] for x in fc])), 3),
        "d_sameHead_onTrained_mean": round(float(np.mean([x["d_sameHead_onTrained_onMinusOff"] for x in fc])), 3),
        "d_sameHead_onTrained_median": round(float(np.median([x["d_sameHead_onTrained_onMinusOff"] for x in fc])), 3),
        "d_sameHead_offTrained_mean": round(float(np.mean([x["d_sameHead_offTrained_onMinusOff"] for x in fc])), 3),
        "d_sameHead_offTrained_median": round(float(np.median([x["d_sameHead_offTrained_onMinusOff"] for x in fc])), 3),
        "sameHead_onTrained_wins": f"{sum(1 for x in fc if x['d_sameHead_onTrained_onMinusOff'] > 0)}/{len(fc)}",
    }
    return out


def run_path1_diag() -> dict:
    t0 = time.perf_counter()
    device = configure_deterministic()
    manifest = build_manifest()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)
    base_v1b = WorldConfigV1(version="v1b_ema_quiet", warmup_frames=20, ref_mode="ema15s", ms_floor=1e-9, ms_quiet=1e-7)

    tracks = manifest["w_real_cc0_music"]["tracks"]
    demand = manifest["w_field_demand_sample"]["entries"]

    print("Encoding Music + DEMAND segments (with 0.5x auditory gain counterfactuals)...", flush=True)
    m_train = [(f"cc0_{t['track_id']}", [encode_seg_p1(chain, slice_wave_60s(load_wav_16k_mono(t["path"]), 0), f"cc0_{t['track_id']}_60s")])
               for t in tracks if t["split"] == "train" and t["is_ge_60s"]]
    m_dev = []
    for t in tracks:
        if t["split"] == "dev" and t["is_ge_60s"]:
            w = load_wav_16k_mono(t["path"])
            m_dev.append((f"cc0_{t['track_id']}", [encode_seg_p1(chain, slice_wave_60s(w, 0), f"cc0_{t['track_id']}_60s")], None))

    d_10 = []
    for d in demand:
        name = f"demand_{d['scene_code'].lower()}"
        w = load_wav_16k_mono(d["path"])
        segs60 = [encode_seg_p1(chain, slice_wave_60s(w, st), f"{name}_{st}_{st+60}s") for st in DEMAND_60S_STARTS_SEC]
        sfull = encode_seg_p1(chain, w, f"{name}_300s")
        d_10.append((name, segs60, sfull))
    print(f"Encoded in {time.perf_counter() - t0:.1f}s.", flush=True)

    # 1) Music dev 60s
    tm0 = time.perf_counter()
    m_res = run_fold_path1([segs for _, segs in m_train], m_dev, base_v1b, device)
    m_sum = summarize_p1(m_res["per_source_60s"])
    m_sum_ex12 = summarize_p1([r for r in m_res["per_source_60s"] if r["source"] != "cc0_12"])
    print(f"\n[Music dev 60s W20 done in {time.perf_counter()-tm0:.1f}s]", flush=True)
    for cname, cv in m_sum["cells"].items():
        print(f"  {cname:10s}: sh={cv['short_net']:+6.2f} lg={cv['long_net']:+6.2f} dLS={cv['dLS_mean']:+6.2f}(med={cv['dLS_median']:+5.2f},w={cv['long_wins_vs_short']}) strip={cv['dL_strip_mean']:+6.2f} st={cv['short_startups']:.1f}/{cv['long_startups']:.1f}", flush=True)
    print(f"  5C_eq_pre15: {m_sum['fivec_eq_pre15']}", flush=True)

    # 2) DEMAND 10-fold LOO (60s + 300s endurance!)
    loo_60, loo_300 = [], []
    for k in range(len(d_10)):
        tf0 = time.perf_counter()
        tr_9 = [d_10[j][1] for j in range(len(d_10)) if j != k]
        ev_name, ev_60, ev_full = d_10[k]
        fr = run_fold_path1(tr_9, [(ev_name, ev_60, ev_full)], base_v1b, device)
        loo_60.extend(fr["per_source_60s"])
        loo_300.extend(fr["per_source_full"])
        r0 = fr["per_source_60s"][0]
        print(
            f"  [LOO {k+1:2d}/10 {ev_name:16s} {time.perf_counter()-tf0:4.1f}s] "
            f"raw_eq:{r0['cells']['raw_eq']['short']['net']:+6.1f}/{r0['cells']['raw_eq']['long']['net']:+6.1f} "
            f"pre15_eq:{r0['cells']['pre15_eq']['short']['net']:+6.1f}/{r0['cells']['pre15_eq']['long']['net']:+6.1f} "
            f"vis_eq:{r0['cells']['vis_eq']['short']['net']:+6.1f}/{r0['cells']['vis_eq']['long']['net']:+6.1f}(str={r0['cells']['vis_eq']['dL_strip']:+5.1f}) "
            f"5C_sameH={r0['fivec_eq_pre15']['d_sameHead_onTrained_onMinusOff']:+5.1f}",
            flush=True,
        )

    d_sum_60 = summarize_p1(loo_60)
    d_sum_300 = summarize_p1(loo_300)
    print("\n=== DEMAND 10-FOLD LOO 60s SUMMARY (W20) ===", flush=True)
    print(f"  Primary train-selected simple mean net = {d_sum_60['train_selected_primary_simple_mean_net']:+.2f} "
          f"(rest={d_sum_60['simples']['always_rest']['net']:+.2f}, on={d_sum_60['simples']['always_on']['net']:+.2f}, dp={d_sum_60['simples']['approx_dp_ref']['net']:+.2f})", flush=True)
    for cname, cv in d_sum_60["cells"].items():
        print(f"  {cname:10s}: sh={cv['short_net']:+6.2f} lg={cv['long_net']:+6.2f} dLS={cv['dLS_mean']:+6.2f}(med={cv['dLS_median']:+5.2f},w={cv['long_wins_vs_short']},>prim={cv['long_beats_primary_simple']}) strip={cv['dL_strip_mean']:+6.2f}(med={cv['dL_strip_median']:+5.2f}) st={cv['short_startups']:.1f}/{cv['long_startups']:.1f}", flush=True)
    print(f"  5C_eq_pre15 60s : {d_sum_60['fivec_eq_pre15']}", flush=True)
    print("\n=== DEMAND 10-FOLD LOO 300s ENDURANCE SUMMARY (W20) ===", flush=True)
    for cname, cv in d_sum_300["cells"].items():
        print(f"  {cname:10s}: sh={cv['short_net']:+7.2f}(a={cv['short_alive']:.2f}) lg={cv['long_net']:+7.2f}(a={cv['long_alive']:.2f}) dLS={cv['dLS_mean']:+6.2f} strip={cv['dL_strip_mean']:+6.2f} st={cv['short_startups']:.1f}/{cv['long_startups']:.1f}", flush=True)
    print(f"  5C_eq_pre15 300s: {d_sum_300['fivec_eq_pre15']}", flush=True)

    # Full code digests including audit scripts (§63.4)
    digests = {
        **code_digests(),
        "audit_v1_table1.py": hashlib.sha256((Path(__file__).resolve().parent / "audit_v1_table1.py").read_bytes()).hexdigest()[:16],
        "audit_v1_tables23.py": hashlib.sha256((Path(__file__).resolve().parent / "audit_v1_tables23.py").read_bytes()).hexdigest()[:16],
        "audit_path1_diag.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
    }

    report = {
        "audit_version": "phase0_v1_path1_2x2_and_samehead_5c",
        "code_sha256_prefix": digests,
        "matched_history_params": count_params(MatchedHistoryPolicyV1()),
        "fivec_policy_params": count_params(FiveCPolicyV1()),
        "seeds": list(SEEDS),
        "music_dev_60s": {**m_res, "summary": m_sum, "summary_excl12": m_sum_ex12},
        "demand_10fold_loo_60s": {"per_source": loo_60, "summary": d_sum_60},
        "demand_10fold_loo_300s": {"per_source": loo_300, "summary": d_sum_300},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = V1_OUT_DIR / "path1_2x2_diag_audit.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Path 1 diagnostic audit to {out_path} in {report['elapsed_sec']}s", flush=True)
    return report


if __name__ == "__main__":
    run_path1_diag()
