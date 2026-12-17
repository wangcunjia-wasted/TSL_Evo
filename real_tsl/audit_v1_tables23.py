"""Phase 0 World v1 Tables 2 & 3:
- Table 2: No-shortcut matched-capacity short_10f vs long_raw (+ visible-supply control,
  per-seed & per-recording, history-clear & frame-by-frame fake-clear, common 60s & full endurance,
  Music train->dev, 10-fold DEMAND outer LOO, Music->DEMAND zero-shot).
- Table 3: Same-segment 5C-ON vs 5C-OFF (0.2s MSE + 1.64s counterfactual start-net Ridge probe,
  closed-loop survival unpaid & paid with predetermined per-op learning fees + breakeven fee rate).
"""

from dataclasses import asdict, replace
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
    frame_ms_from_wave,
    slice_wave_60s,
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
    rollout_5c_instrumented,
)
from manifest import build_manifest
from tsl_stream import PlasticityParams, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR, code_digests
from world_v1 import (
    FIXED_OBS_ACTIVE_FRAMES,
    WorldConfigV1,
    body_state_vector_v1,
    breakeven_active_frames,
    calibrate_c_run_from_train_sources,
    compute_causal_supply_v1,
    fixed_window_start_net_labels,
    simulate_policy_v1,
    solve_approx_dp_ref,
)


SEEDS = (101, 202, 303)
EPOCHS_HIST = 45
EPOCHS_5C = 45
# Predetermined learning fees locked BEFORE seeing held-out results (§61.2)
FEE_PER_WRITE = 0.05
FEE_PER_PREVIEW_FIT = 0.005


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def encode_independent_segment(chain: Stage6M2Chain, wave: np.ndarray, tag: str) -> dict:
    """Slice-first independent birth: fresh gain calibration, frontend, M2, 5C-ON, and 5C-OFF."""
    enc = chain.encode_wave(wave)
    tr_on = rollout_5c_instrumented(chain, enc, PlasticityParams(online=True))
    tr_off = rollout_5c_instrumented(chain, enc, PlasticityParams(online=False))
    return {
        "tag": tag,
        "frames": len(enc.frame_ms),
        "obs34": enc.observations,
        "frame_ms": enc.frame_ms,
        "m2_hidden": enc.m2_hidden,
        "tr_on": tr_on,
        "tr_off": tr_off,
        "long_aud_raw": build_long_audible_seq(enc.observations, enc.frame_ms),
        "short_aud_raw": build_short_audible_windows(enc.observations, enc.frame_ms, SHORT_WIN),
    }


def make_5c_input(aud_norm: np.ndarray, m2_hidden: np.ndarray, tr) -> np.ndarray:
    """100-dim strictly causal input: [audible_norm(12), m2_hidden(24), issued_pred(32), delivered_err(32)]."""
    return np.concatenate([aud_norm, m2_hidden, tr.issued_pred, tr.delivered_err], axis=1).astype(np.float32)


def prepare_dp_targets_for_segments(
    segs: list[dict],
    cfg: WorldConfigV1,
    loud_cfg: dict,
    aud_norm: AudibleNorm,
    vis_norm: AudibleNorm,
) -> list[dict]:
    """Collect counterfactual approx_dp_ref targets strictly on LIVE frames (alive_pre == True, §59.1 #2)."""
    ts, tp = loud_cfg["th_start"], loud_cfg["th_stop"]
    out = []
    for seg in segs:
        st = compute_causal_supply_v1(seg["frame_ms"], cfg)
        sup = st.supply
        lms = np.log(np.maximum(seg["frame_ms"], 0.0) + 1e-12)
        dp = solve_approx_dp_ref(sup, cfg, n_r=26)
        ep_dp = simulate_policy_v1(sup, cfg, dp.policy)
        ep_rest = simulate_policy_v1(sup, cfg, lambda t, m, r: 0)
        ep_loud = simulate_policy_v1(sup, cfg, lambda t, m, r: 1 if (lms[t] >= ts if m == 0 else lms[t] >= tp) else 0)

        T = len(sup)
        t_idx, bodies, advs = [], [], []
        for ep in (ep_dp, ep_loud, ep_rest):
            for t in range(cfg.start_frame, T):
                if not ep.alive_pre[t]:
                    continue  # Strictly exclude dead-state frames (§59.1 #2)!
                m = int(ep.modes_pre[t])
                r = float(ep.r_pre[t])
                t_idx.append(t)
                bodies.append(body_state_vector_v1(m, r, cfg))
                advs.append(dp.advantage(t, m, r))

        long_aud = aud_norm.transform(seg["long_aud_raw"])
        short_aud = aud_norm.transform(seg["short_aud_raw"])
        vis_raw = build_vis_supply_seq(seg["obs34"], st.s_raw, sup)
        long_vis = vis_norm.transform(vis_raw)
        short_vis = vis_norm.transform(build_short_generic_windows(vis_raw, SHORT_WIN))

        out.append({
            "tag": seg["tag"],
            "supply": sup,
            "long_aud": long_aud,
            "short_aud": short_aud,
            "long_vis": long_vis,
            "short_vis": short_vis,
            "in_5c_on": make_5c_input(long_aud, seg["m2_hidden"], seg["tr_on"]),
            "in_5c_off": make_5c_input(long_aud, seg["m2_hidden"], seg["tr_off"]),
            "t_idx": np.asarray(t_idx, dtype=np.int64),
            "bodies": np.asarray(bodies, dtype=np.float32),
            "advs": np.asarray(advs, dtype=np.float32),
        })
    return out


def vectorized_select_threshold(
    sups: np.ndarray,         # (B, T) float64
    h_proj: np.ndarray,       # (B, T, 32) float32
    w0_b: np.ndarray,         # (32, 5) float32
    w1: np.ndarray,           # (32,) float32
    b1: float,
    cfg: WorldConfigV1,
    thresholds: tuple[float, ...] = (-0.6, -0.3, -0.1, 0.0, 0.1, 0.3, 0.6),
) -> float:
    """Exact vectorized live-net threshold search across all B segments x K thresholds simultaneously."""
    B, T = sups.shape
    K = len(thresholds)
    N = B * K
    W = cfg.warmup_frames
    inv_W = 1.0 / float(max(W, 1))
    inv_r = 1.0 / max(cfg.r_cap, 1e-6)
    r_keep = 1.0 - cfg.r_leak

    # Tile B segments across K thresholds: idx = k * B + b
    th_vec = np.repeat(np.asarray(thresholds, dtype=np.float32), B)
    mode = np.zeros(N, dtype=np.int32)
    r_val = np.zeros(N, dtype=np.float64)
    energy = np.full(N, cfg.e_init, dtype=np.float64)
    alive = np.ones(N, dtype=bool)
    w0_b_T = w0_b.T.astype(np.float32)  # (5, 32)
    w1_f = w1.astype(np.float32)

    for t in range(T):
        sup_t = np.tile(sups[:, t], K)
        r_avail = np.minimum(cfg.r_cap, r_val * r_keep + sup_t)
        if t < cfg.start_frame:
            r_val = r_avail
            continue
        is_idle = (mode == 0)
        is_act = (mode == W)
        is_warm = (~is_idle) & (~is_act)
        bv = np.zeros((N, 5), dtype=np.float32)
        bv[:, 0] = is_idle
        bv[:, 1] = is_warm
        bv[:, 2] = is_act
        bv[:, 3] = np.where(is_warm, mode * inv_W, 0.0)
        bv[:, 4] = (r_val * inv_r).astype(np.float32)

        hp_t = np.tile(h_proj[:, t, :], (K, 1))
        scores = np.tanh(hp_t + bv @ w0_b_T) @ w1_f + b1
        cmd = (scores > th_vec) & alive

        # Update only alive entries
        a_idle = alive & is_idle
        a_warm = alive & is_warm
        a_act = alive & is_act

        c_idle_on = a_idle & cmd
        c_idle_off = a_idle & (~cmd)
        c_warm_on = a_warm & cmd
        c_warm_off = a_warm & (~cmd)
        c_act_on = a_act & cmd
        c_act_off = a_act & (~cmd)

        harvest = np.where(c_act_on, np.minimum(r_avail, cfg.harvest_rate), 0.0)
        r_after = r_avail - harvest
        delta = np.zeros(N, dtype=np.float64)
        delta[c_idle_on] = -(cfg.c_start + cfg.c_warm)
        delta[c_idle_off] = -cfg.c_base
        delta[c_warm_on] = -cfg.c_warm
        delta[c_warm_off] = -cfg.c_base
        delta[c_act_on] = harvest[c_act_on] - cfg.c_run
        delta[c_act_off] = -cfg.c_base

        energy += delta
        next_mode = mode.copy()
        next_mode[c_idle_on] = W if W == 1 else (W - 1)
        next_mode[c_idle_off] = 0
        next_mode[c_warm_on] = np.where(mode[c_warm_on] == 1, W, mode[c_warm_on] - 1)
        next_mode[c_warm_off] = 0
        next_mode[c_act_on] = W
        next_mode[c_act_off] = 0

        mode = np.where(alive, next_mode, mode)
        r_val = r_after
        alive = alive & (energy > 0.0)

    nets = (energy - cfg.e_init).reshape(K, B).sum(axis=1)
    return float(thresholds[int(np.argmax(nets))])


def train_policy_model(
    train_prep: list[dict],
    cfg: WorldConfigV1,
    kind: str,  # "short_10f" | "long_raw" | "short_vis" | "long_vis" | "5c_on" | "5c_off"
    seed: int,
    device: torch.device,
    epochs: int = EPOCHS_HIST,
) -> tuple[nn.Module, float]:
    """Batched GPU training + vectorized exact threshold search."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    is_5c = kind in ("5c_on", "5c_off")
    model = FiveCPolicyV1(100, 5, 32).to(device) if is_5c else MatchedHistoryPolicyV1(12, 5, 32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    field_map = {
        "short_10f": "short_aud",
        "long_raw": "long_aud",
        "short_vis": "short_vis",
        "long_vis": "long_vis",
        "5c_on": "in_5c_on",
        "5c_off": "in_5c_off",
    }
    fkey = field_map[kind]
    is_short = kind in ("short_10f", "short_vis")

    B = len(train_prep)
    T = train_prep[0][fkey].shape[0]
    X_batch = torch.from_numpy(np.stack([item[fkey] for item in train_prep], axis=0)).to(device)
    flat_idx_list, bodies_list, advs_list = [], [], []
    for b_i, item in enumerate(train_prep):
        flat_idx_list.append(item["t_idx"] + b_i * T)
        bodies_list.append(item["bodies"])
        advs_list.append(item["advs"])
    flat_idx = torch.from_numpy(np.concatenate(flat_idx_list)).to(device)
    bodies_t = torch.from_numpy(np.concatenate(bodies_list, axis=0)).to(device)
    advs_t = torch.from_numpy(np.concatenate(advs_list, axis=0)).to(device)
    y_bin = (advs_t > 0.0).float()
    wts = torch.clamp(advs_t.abs(), min=0.05, max=4.0)
    wts = wts / wts.mean()

    if is_short:
        X_flat_win = X_batch.reshape(B * T, X_batch.shape[2], X_batch.shape[3])

    bce = nn.BCEWithLogitsLoss(reduction="none")
    model.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        if is_short:
            h_flat = model.encode_windows(X_flat_win)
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
            h_all_np = model.encode_windows(X_flat_win).reshape(B, T, -1).cpu().numpy()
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


@torch.inference_mode()
def rollout_trained_model(
    model: nn.Module,
    th: float,
    x_input: np.ndarray,
    supply: np.ndarray,
    cfg: WorldConfigV1,
    *,
    is_short: bool,
    clone_state: bool = False,
    extra_cost: np.ndarray | None = None,
    device: torch.device,
):
    model.eval()
    x_t = torch.from_numpy(x_input).to(device)
    if is_short:
        h_np = model.encode_windows(x_t).cpu().numpy()
    else:
        h_np = model.encode_chunked(x_t.unsqueeze(0), clone_state=clone_state)[0].cpu().numpy()

    w0 = model.head[0].weight.detach().cpu().numpy()
    b0 = model.head[0].bias.detach().cpu().numpy()
    w1 = model.head[2].weight.detach().cpu().numpy()[0]
    b1 = float(model.head[2].bias.detach().cpu().numpy()[0])

    scores = np.zeros(len(supply), dtype=np.float32)

    def pol(t, m, r):
        bv = body_state_vector_v1(m, r, cfg)
        sc = float(w1 @ np.tanh(w0 @ np.concatenate([h_np[t], bv]) + b0) + b1)
        scores[t] = sc
        return 1 if sc > th else 0

    ep = simulate_policy_v1(supply, cfg, pol, extra_cost=extra_cost)
    return ep, h_np, scores


def pack_ep(ep) -> dict:
    return {
        "net": round(ep.net_energy, 3),
        "full_unclipped_net": round(ep.full_run_unclipped_net, 3),
        "alive": int(ep.alive),
        "alive_sec": ep.alive_sec,
        "surv_frac": round(ep.survival_frac, 4),
        "startups": ep.startups,
        "false_starts": ep.false_starts,
        "active_frac": round(ep.active_frac, 4),
        "net_excl_tail5s": round(ep.net_excl_tail5s, 3),
        "net_tail5s_only": round(ep.net_tail5s_only, 3),
    }


def avg_ep_dicts(items: list[dict]) -> dict:
    keys = items[0].keys()
    return {k: round(float(np.mean([x[k] for x in items])), 3) for k in keys}


def probe_decision_info_5c(
    train_segs: list[dict],
    eval_segs: list[dict],
    cfg: WorldConfigV1,
    aud_norm: AudibleNorm,
    ridge_alpha: float = 100.0,
) -> dict:
    """§59.2 & §61.2: Same starting-state IDLE samples -> measure 0.2s spectral MSE AND
    linear-probe predictability (R^2, Pearson r) of 1.64s (W + 21 active) counterfactual start-vs-rest net.
    """
    def collect_xy(seg_list, online: bool):
        Xs, ys, mses = [], [], []
        for seg in seg_list:
            st = compute_causal_supply_v1(seg["frame_ms"], cfg)
            valid_win, diff_net = fixed_window_start_net_labels(st.supply, cfg, FIXED_OBS_ACTIVE_FRAMES)
            tr = seg["tr_on"] if online else seg["tr_off"]
            # Strictly exclude invalid 5C frames AND incomplete tail windows (§61.2)
            mask = valid_win & tr.err_valid & tr.pred_valid
            if not np.any(mask):
                continue
            la = aud_norm.transform(seg["long_aud_raw"])
            feat = make_5c_input(la, seg["m2_hidden"], tr)[mask]
            Xs.append(feat)
            ys.append(diff_net[mask])
            mses.append(tr.delivered_mse[mask])
        X = np.concatenate(Xs, axis=0).astype(np.float64)
        y = np.concatenate(ys, axis=0).astype(np.float64)
        m = np.concatenate(mses, axis=0).astype(np.float64)
        return X, y, m

    out = {}
    for tag, flag in (("off", False), ("on", True)):
        Xtr, ytr, _ = collect_xy(train_segs, flag)
        Xev, yev, mev = collect_xy(eval_segs, flag)
        # Augment bias & solve ridge strictly on train
        Xtr_b = np.concatenate([Xtr, np.ones((len(Xtr), 1))], axis=1)
        Xev_b = np.concatenate([Xev, np.ones((len(Xev), 1))], axis=1)
        reg = np.eye(Xtr_b.shape[1]) * ridge_alpha
        reg[-1, -1] = 1e-6
        w = np.linalg.solve(Xtr_b.T @ Xtr_b + reg, Xtr_b.T @ ytr)
        pred = Xev_b @ w
        ss_res = float(np.sum((yev - pred) ** 2))
        ss_tot = float(np.sum((yev - np.mean(yev)) ** 2)) + 1e-12
        r2 = 1.0 - ss_res / ss_tot
        corr = float(np.corrcoef(yev, pred)[0, 1]) if np.std(pred) > 1e-9 and np.std(yev) > 1e-9 else 0.0
        err_corr = float(np.corrcoef(yev, mev)[0, 1]) if np.std(mev) > 1e-9 and np.std(yev) > 1e-9 else 0.0
        out[tag] = {
            "n_samples": int(len(yev)),
            "mse_0.2s_valid": round(float(np.mean(mev)), 5),
            "probe_1.64s_r2": round(r2, 4),
            "probe_1.64s_pearson_r": round(corr, 4),
            "corr_delivered_mse_vs_1.64s_net": round(err_corr, 4),
        }
    out["mse_0.2s_gain_pct"] = round(100.0 * (out["off"]["mse_0.2s_valid"] - out["on"]["mse_0.2s_valid"]) / max(out["off"]["mse_0.2s_valid"], 1e-12), 2)
    out["probe_1.64s_r2_delta_on_minus_off"] = round(out["on"]["probe_1.64s_r2"] - out["off"]["probe_1.64s_r2"], 4)
    return out


def run_fold_suite(
    train_source_segs: list[list[dict]],
    eval_sources: list[tuple[str, list[dict], dict | None]],  # (source_name, list_of_60s_segs, optional_full_seg)
    base_v1b: WorldConfigV1,
    device: torch.device,
    *,
    run_5c_pair: bool = True,
    fixed_c_run: float | None = None,
    train_norm_override: tuple[AudibleNorm, AudibleNorm, dict] | None = None,
    pretrained_models: dict | None = None,
) -> dict:
    """Train on train_source_segs (or reuse pretrained_models for zero-shot transfer) and evaluate eval_sources."""
    if fixed_c_run is None:
        tr_sups = [[compute_causal_supply_v1(seg["frame_ms"], base_v1b).supply for seg in segs] for segs in train_source_segs]
        c_run = round(calibrate_c_run_from_train_sources(tr_sups, base_v1b), 4)
    else:
        c_run = float(fixed_c_run)
    cfg = replace(base_v1b, version="v1c_final_price", c_run=c_run)

    flat_train = [seg for segs in train_source_segs for seg in segs]

    if train_norm_override is None:
        tr_pairs = [[(seg["frame_ms"], compute_causal_supply_v1(seg["frame_ms"], cfg).supply) for seg in segs] for segs in train_source_segs]
        loud_cfg = fit_raw_loudness_quantiles(tr_pairs, cfg)
        aud_norm = fit_audible_norm([seg["long_aud_raw"] for seg in flat_train], cfg.start_frame)
        vis_seqs = [
            build_vis_supply_seq(seg["obs34"], st.s_raw, st.supply)
            for seg in flat_train
            for st in (compute_causal_supply_v1(seg["frame_ms"], cfg),)
        ]
        vis_norm = fit_audible_norm(vis_seqs, cfg.start_frame)
    else:
        aud_norm, vis_norm, loud_cfg = train_norm_override

    if pretrained_models is None:
        train_prep = prepare_dp_targets_for_segments(flat_train, cfg, loud_cfg, aud_norm, vis_norm)
        models = {
            "short_10f": [train_policy_model(train_prep, cfg, "short_10f", sd, device, EPOCHS_HIST) for sd in SEEDS],
            "long_raw": [train_policy_model(train_prep, cfg, "long_raw", sd, device, EPOCHS_HIST) for sd in SEEDS],
            "short_vis": [train_policy_model(train_prep, cfg, "short_vis", sd, device, EPOCHS_HIST) for sd in SEEDS],
            "long_vis": [train_policy_model(train_prep, cfg, "long_vis", sd, device, EPOCHS_HIST) for sd in SEEDS],
        }
        if run_5c_pair:
            models["5c_off"] = [train_policy_model(train_prep, cfg, "5c_off", sd, device, EPOCHS_5C) for sd in SEEDS]
            models["5c_on"] = [train_policy_model(train_prep, cfg, "5c_on", sd, device, EPOCHS_5C) for sd in SEEDS]
    else:
        models = pretrained_models

    # Evaluate each source (averaging within source first for multi-60s DEMAND sources!)
    ts, tp = loud_cfg["th_start"], loud_cfg["th_stop"]
    per_source_60 = []
    per_source_full = []

    def eval_one_seg(seg: dict) -> dict:
        st = compute_causal_supply_v1(seg["frame_ms"], cfg)
        sup = st.supply
        lms = np.log(np.maximum(seg["frame_ms"], 0.0) + 1e-12)
        dp = solve_approx_dp_ref(sup, cfg, n_r=26)

        r_rest = pack_ep(simulate_policy_v1(sup, cfg, lambda t, m, r: 0))
        r_on = pack_ep(simulate_policy_v1(sup, cfg, lambda t, m, r: 1))
        r_loud = pack_ep(simulate_policy_v1(sup, cfg, lambda t, m, r: 1 if (lms[t] >= ts if m == 0 else lms[t] >= tp) else 0))
        r_dp = pack_ep(simulate_policy_v1(sup, cfg, dp.policy))

        long_aud = aud_norm.transform(seg["long_aud_raw"])
        short_aud = aud_norm.transform(seg["short_aud_raw"])
        vis_raw = build_vis_supply_seq(seg["obs34"], st.s_raw, sup)
        long_vis = vis_norm.transform(vis_raw)
        short_vis = vis_norm.transform(build_short_generic_windows(vis_raw, SHORT_WIN))

        seed_rows = []
        max_fake_score_diff = 0.0
        max_fake_h_diff = 0.0
        max_fake_de_diff = 0.0
        all_fake_cmds_ok = True

        for s_idx, sd in enumerate(SEEDS):
            m_sh, th_sh = models["short_10f"][s_idx]
            m_lg, th_lg = models["long_raw"][s_idx]
            m_sv, th_sv = models["short_vis"][s_idx]
            m_lv, th_lv = models["long_vis"][s_idx]

            ep_sh, _, _ = rollout_trained_model(m_sh, th_sh, short_aud, sup, cfg, is_short=True, device=device)
            ep_lg, h_lg, sc_lg = rollout_trained_model(m_lg, th_lg, long_aud, sup, cfg, is_short=False, clone_state=False, device=device)
            ep_fk, h_fk, sc_fk = rollout_trained_model(m_lg, th_lg, long_aud, sup, cfg, is_short=False, clone_state=True, device=device)
            ep_strip, _, _ = rollout_trained_model(m_lg, th_lg, short_aud, sup, cfg, is_short=True, device=device)
            ep_sv, _, _ = rollout_trained_model(m_sv, th_sv, short_vis, sup, cfg, is_short=True, device=device)
            ep_lv, _, _ = rollout_trained_model(m_lv, th_lv, long_vis, sup, cfg, is_short=False, device=device)

            # Frame-by-frame fake_clear assertion (§59.3 & §61.1)
            max_fake_h_diff = max(max_fake_h_diff, float(np.max(np.abs(h_lg - h_fk))))
            max_fake_score_diff = max(max_fake_score_diff, float(np.max(np.abs(sc_lg - sc_fk))))
            max_fake_de_diff = max(max_fake_de_diff, float(np.max(np.abs(ep_lg.frame_delta_e - ep_fk.frame_delta_e))))
            all_fake_cmds_ok = all_fake_cmds_ok and bool(np.array_equal(ep_lg.cmds, ep_fk.cmds))

            srow = {
                "seed": sd,
                "short_10f": pack_ep(ep_sh),
                "long_raw": pack_ep(ep_lg),
                "long_stripped_to_10f": pack_ep(ep_strip),
                "short_vis_supply": pack_ep(ep_sv),
                "long_vis_supply": pack_ep(ep_lv),
                "delta_long_minus_short": round(ep_lg.net_energy - ep_sh.net_energy, 3),
                "delta_long_minus_short_excl5s": round(ep_lg.net_excl_tail5s - ep_sh.net_excl_tail5s, 3),
                "delta_long_minus_stripped": round(ep_lg.net_energy - ep_strip.net_energy, 3),
                "delta_vis_long_minus_short": round(ep_lv.net_energy - ep_sv.net_energy, 3),
            }

            if run_5c_pair and "5c_on" in models:
                m_off, th_off = models["5c_off"][s_idx]
                m_on, th_on = models["5c_on"][s_idx]
                x_off = make_5c_input(long_aud, seg["m2_hidden"], seg["tr_off"])
                x_on = make_5c_input(long_aud, seg["m2_hidden"], seg["tr_on"])
                ep_5off, _, _ = rollout_trained_model(m_off, th_off, x_off, sup, cfg, is_short=False, device=device)
                ep_5on_unpaid, _, _ = rollout_trained_model(m_on, th_on, x_on, sup, cfg, is_short=False, device=device)
                fee_vec = (
                    seg["tr_on"].write_events_at.astype(np.float64) * FEE_PER_WRITE
                    + seg["tr_on"].preview_fits_at.astype(np.float64) * FEE_PER_PREVIEW_FIT
                )
                ep_5on_paid, _, _ = rollout_trained_model(m_on, th_on, x_on, sup, cfg, is_short=False, extra_cost=fee_vec, device=device)
                ops_total = max(1, seg["tr_on"].writes_count + seg["tr_on"].preview_fit_count)
                srow["fivec_off"] = pack_ep(ep_5off)
                srow["fivec_on_unpaid"] = pack_ep(ep_5on_unpaid)
                srow["fivec_on_paid"] = {**pack_ep(ep_5on_paid), "total_fee_paid": round(ep_5on_paid.total_extra_fee, 4)}
                srow["delta_5c_unpaid_minus_off"] = round(ep_5on_unpaid.net_energy - ep_5off.net_energy, 3)
                srow["delta_5c_paid_minus_off"] = round(ep_5on_paid.net_energy - ep_5off.net_energy, 3)
                srow["breakeven_fee_per_op"] = round((ep_5on_unpaid.net_energy - ep_5off.net_energy) / float(ops_total), 5)

            seed_rows.append(srow)

        assert max_fake_h_diff == 0.0 and max_fake_score_diff == 0.0 and max_fake_de_diff == 0.0 and all_fake_cmds_ok, (
            f"Fake-clear frame parity violated on {seg['tag']}: h={max_fake_h_diff}, sc={max_fake_score_diff}, de={max_fake_de_diff}"
        )

        # Average across the 3 seeds for segment summary while keeping all 3 seeds in JSON
        mean_seg = {
            "always_rest": r_rest,
            "always_on": r_on,
            "current_loudness_raw": r_loud,
            "approx_dp_ref": r_dp,
            "short_10f": avg_ep_dicts([r["short_10f"] for r in seed_rows]),
            "long_raw": avg_ep_dicts([r["long_raw"] for r in seed_rows]),
            "long_stripped_to_10f": avg_ep_dicts([r["long_stripped_to_10f"] for r in seed_rows]),
            "short_vis_supply": avg_ep_dicts([r["short_vis_supply"] for r in seed_rows]),
            "long_vis_supply": avg_ep_dicts([r["long_vis_supply"] for r in seed_rows]),
            "delta_long_minus_short": round(float(np.mean([r["delta_long_minus_short"] for r in seed_rows])), 3),
            "delta_long_minus_short_excl5s": round(float(np.mean([r["delta_long_minus_short_excl5s"] for r in seed_rows])), 3),
            "delta_long_minus_stripped": round(float(np.mean([r["delta_long_minus_stripped"] for r in seed_rows])), 3),
            "delta_vis_long_minus_short": round(float(np.mean([r["delta_vis_long_minus_short"] for r in seed_rows])), 3),
            "fake_clear_max_score_diff": max_fake_score_diff,
            "per_seed": seed_rows,
        }
        if run_5c_pair and "5c_on" in models:
            tr_on = seg["tr_on"]
            tr_off = seg["tr_off"]
            mse_off = float(np.mean(tr_off.delivered_mse[tr_off.err_valid]))
            mse_on = float(np.mean(tr_on.delivered_mse[tr_on.err_valid]))
            mean_seg["fivec_off"] = avg_ep_dicts([r["fivec_off"] for r in seed_rows])
            mean_seg["fivec_on_unpaid"] = avg_ep_dicts([r["fivec_on_unpaid"] for r in seed_rows])
            mean_seg["fivec_on_paid"] = avg_ep_dicts([r["fivec_on_paid"] for r in seed_rows])
            mean_seg["delta_5c_unpaid_minus_off"] = round(float(np.mean([r["delta_5c_unpaid_minus_off"] for r in seed_rows])), 3)
            mean_seg["delta_5c_paid_minus_off"] = round(float(np.mean([r["delta_5c_paid_minus_off"] for r in seed_rows])), 3)
            mean_seg["breakeven_fee_per_op"] = round(float(np.mean([r["breakeven_fee_per_op"] for r in seed_rows])), 5)
            mean_seg["fivec_ops"] = {
                "mse_off": round(mse_off, 5),
                "mse_on": round(mse_on, 5),
                "mse_gain_pct": round(100.0 * (mse_off - mse_on) / max(mse_off, 1e-12), 2),
                "writes": tr_on.writes_count,
                "preview_fits": tr_on.preview_fit_count,
                "preview_frames": tr_on.preview_frames,
                "snapshots": tr_on.snapshots_count,
            }
        return mean_seg

    def agg_segs_within_source(src_name: str, seg_evals: list[dict]) -> dict:
        keys_ep = ("always_rest", "always_on", "current_loudness_raw", "approx_dp_ref",
                   "short_10f", "long_raw", "long_stripped_to_10f", "short_vis_supply", "long_vis_supply")
        out = {"source": src_name, "n_segments": len(seg_evals), "c_run": c_run, "breakeven_active_frames": breakeven_active_frames(cfg)}
        for k in keys_ep:
            out[k] = avg_ep_dicts([s[k] for s in seg_evals])
        for sk in ("delta_long_minus_short", "delta_long_minus_short_excl5s", "delta_long_minus_stripped", "delta_vis_long_minus_short"):
            out[sk] = round(float(np.mean([s[sk] for s in seg_evals])), 3)
        out["fake_clear_max_score_diff"] = max(s["fake_clear_max_score_diff"] for s in seg_evals)
        # Preserve per-seed source averages!
        per_seed_src = []
        for s_idx, sd in enumerate(SEEDS):
            ps = {
                "seed": sd,
                "short_10f_net": round(float(np.mean([s["per_seed"][s_idx]["short_10f"]["net"] for s in seg_evals])), 3),
                "long_raw_net": round(float(np.mean([s["per_seed"][s_idx]["long_raw"]["net"] for s in seg_evals])), 3),
                "delta_L_minus_S": round(float(np.mean([s["per_seed"][s_idx]["delta_long_minus_short"] for s in seg_evals])), 3),
                "delta_L_minus_strip": round(float(np.mean([s["per_seed"][s_idx]["delta_long_minus_stripped"] for s in seg_evals])), 3),
            }
            if run_5c_pair and "fivec_off" in seg_evals[0]:
                ps["fivec_off_net"] = round(float(np.mean([s["per_seed"][s_idx]["fivec_off"]["net"] for s in seg_evals])), 3)
                ps["fivec_on_unpaid_net"] = round(float(np.mean([s["per_seed"][s_idx]["fivec_on_unpaid"]["net"] for s in seg_evals])), 3)
                ps["fivec_on_paid_net"] = round(float(np.mean([s["per_seed"][s_idx]["fivec_on_paid"]["net"] for s in seg_evals])), 3)
                ps["delta_5c_unpaid"] = round(float(np.mean([s["per_seed"][s_idx]["delta_5c_unpaid_minus_off"] for s in seg_evals])), 3)
                ps["delta_5c_paid"] = round(float(np.mean([s["per_seed"][s_idx]["delta_5c_paid_minus_off"] for s in seg_evals])), 3)
            per_seed_src.append(ps)
        out["per_seed_source_mean"] = per_seed_src

        if run_5c_pair and "fivec_off" in seg_evals[0]:
            for k in ("fivec_off", "fivec_on_unpaid", "fivec_on_paid"):
                out[k] = avg_ep_dicts([s[k] for s in seg_evals])
            for sk in ("delta_5c_unpaid_minus_off", "delta_5c_paid_minus_off", "breakeven_fee_per_op"):
                out[sk] = round(float(np.mean([s[sk] for s in seg_evals])), 4)
            ops_keys = seg_evals[0]["fivec_ops"].keys()
            out["fivec_ops"] = {ok: round(float(np.mean([s["fivec_ops"][ok] for s in seg_evals])), 4) for ok in ops_keys}
        return out

    decision_info_by_source = {}
    for src_name, segs_60, full_seg in eval_sources:
        ev60 = [eval_one_seg(s) for s in segs_60]
        src_row = agg_segs_within_source(src_name, ev60)
        if run_5c_pair:
            di = probe_decision_info_5c(flat_train, segs_60, cfg, aud_norm)
            src_row["decision_info_5c"] = di
            decision_info_by_source[src_name] = di
        per_source_60.append(src_row)
        if full_seg is not None:
            per_source_full.append(agg_segs_within_source(f"{src_name}_full", [eval_one_seg(full_seg)]))

    return {
        "c_run": c_run,
        "breakeven_active_frames": breakeven_active_frames(cfg),
        "loud_cfg": loud_cfg,
        "per_source_60s": per_source_60,
        "per_source_full": per_source_full,
        "_artifacts_for_transfer": (models, aud_norm, vis_norm, loud_cfg, c_run),
    }


def summarize_source_rows(rows: list[dict], include_5c: bool = True) -> dict:
    if not rows:
        return {}
    out = {"n_sources": len(rows)}
    ep_keys = ["always_rest", "always_on", "current_loudness_raw", "approx_dp_ref",
               "short_10f", "long_raw", "long_stripped_to_10f", "short_vis_supply", "long_vis_supply"]
    if include_5c and "fivec_off" in rows[0]:
        ep_keys += ["fivec_off", "fivec_on_unpaid", "fivec_on_paid"]
    for k in ep_keys:
        out[k] = avg_ep_dicts([r[k] for r in rows])
    for sk in ("delta_long_minus_short", "delta_long_minus_short_excl5s", "delta_long_minus_stripped", "delta_vis_long_minus_short"):
        out[sk] = round(float(np.mean([r[sk] for r in rows])), 3)
    out["long_wins_vs_short"] = f"{sum(1 for r in rows if r['delta_long_minus_short'] > 0)}/{len(rows)}"
    out["long_beats_best_simple"] = f"{sum(1 for r in rows if r['long_raw']['net'] > max(r['always_rest']['net'], r['always_on']['net'], r['current_loudness_raw']['net']))}/{len(rows)}"
    if include_5c and "delta_5c_unpaid_minus_off" in rows[0]:
        out["delta_5c_unpaid_minus_off"] = round(float(np.mean([r["delta_5c_unpaid_minus_off"] for r in rows])), 3)
        out["delta_5c_paid_minus_off"] = round(float(np.mean([r["delta_5c_paid_minus_off"] for r in rows])), 3)
        out["fivec_unpaid_wins_vs_off"] = f"{sum(1 for r in rows if r['delta_5c_unpaid_minus_off'] > 0)}/{len(rows)}"
        out["fivec_paid_wins_vs_off"] = f"{sum(1 for r in rows if r['delta_5c_paid_minus_off'] > 0)}/{len(rows)}"
        out["mean_mse_gain_pct"] = round(float(np.mean([r["fivec_ops"]["mse_gain_pct"] for r in rows])), 2)
        out["mean_writes"] = round(float(np.mean([r["fivec_ops"]["writes"] for r in rows])), 2)
        out["mean_preview_fits"] = round(float(np.mean([r["fivec_ops"]["preview_fits"] for r in rows])), 2)
        if "decision_info_5c" in rows[0]:
            out["mean_probe_1.64s_r2_off"] = round(float(np.mean([r["decision_info_5c"]["off"]["probe_1.64s_r2"] for r in rows])), 4)
            out["mean_probe_1.64s_r2_on"] = round(float(np.mean([r["decision_info_5c"]["on"]["probe_1.64s_r2"] for r in rows])), 4)
            out["mean_probe_1.64s_r_off"] = round(float(np.mean([r["decision_info_5c"]["off"]["probe_1.64s_pearson_r"] for r in rows])), 4)
            out["mean_probe_1.64s_r_on"] = round(float(np.mean([r["decision_info_5c"]["on"]["probe_1.64s_pearson_r"] for r in rows])), 4)
    return out


def run_tables23() -> dict:
    t0 = time.perf_counter()
    device = configure_deterministic()
    manifest = build_manifest()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)

    tracks = manifest["w_real_cc0_music"]["tracks"]
    demand = manifest["w_field_demand_sample"]["entries"]
    assert len(demand) == 10, f"Expected 10 DEMAND sources, got {len(demand)}"

    print("Encoding independent 60s & full-length lives (test split strictly sealed)...", flush=True)
    m_train_60 = []
    for t in tracks:
        if t["split"] == "train" and t["is_ge_60s"]:
            w = load_wav_16k_mono(t["path"])
            m_train_60.append((f"cc0_{t['track_id']}", [encode_independent_segment(chain, slice_wave_60s(w, 0), f"cc0_{t['track_id']}_60s")]))

    m_dev_sources = []
    for t in tracks:
        if t["split"] == "dev" and t["is_ge_60s"]:
            w = load_wav_16k_mono(t["path"])
            s60 = encode_independent_segment(chain, slice_wave_60s(w, 0), f"cc0_{t['track_id']}_60s")
            sfull = encode_independent_segment(chain, w, f"cc0_{t['track_id']}_full")
            m_dev_sources.append((f"cc0_{t['track_id']}", [s60], sfull))

    d_sources = []
    for d in demand:
        name = f"demand_{d['scene_code'].lower()}"
        w = load_wav_16k_mono(d["path"])
        segs60 = [encode_independent_segment(chain, slice_wave_60s(w, st), f"{name}_{st}_{st+60}s") for st in DEMAND_60S_STARTS_SEC]
        sfull = encode_independent_segment(chain, w, f"{name}_300s")
        d_sources.append((name, segs60, sfull))

    print(f"Encoding complete in {time.perf_counter() - t0:.1f}s.", flush=True)

    full_report = {
        "audit_version": "phase0_v1_tables23",
        "code_sha256_prefix": code_digests(),
        "seeds": list(SEEDS),
        "matched_history_params": count_params(MatchedHistoryPolicyV1()),
        "fivec_policy_params": count_params(FiveCPolicyV1()),
        "locked_learning_fees": {"fee_per_write": FEE_PER_WRITE, "fee_per_preview_fit": FEE_PER_PREVIEW_FIT},
        "by_warmup": {},
    }

    # Primary W20 (full 10-fold LOO + 5C ON/OFF + endurance + zero-shot) + Sensitivity W10 & W30 (history + music 5C)
    for W in (20, 10, 30):
        print(f"\n================ Running Tables 2 & 3 for W{W} ({W*0.04:.2f}s) ================", flush=True)
        base_v1b = WorldConfigV1(version="v1b_ema_quiet", warmup_frames=W, ref_mode="ema15s", ms_floor=1e-9, ms_quiet=1e-7)
        do_5c_loo = (W == 20)

        # 1) Music train 13 -> dev 5 (+ full endurance)
        m_res = run_fold_suite(
            [segs for _, segs in m_train_60],
            m_dev_sources,
            base_v1b,
            device,
            run_5c_pair=True,
        )
        m_models, m_aud_norm, m_vis_norm, m_loud_cfg, m_c_run = m_res.pop("_artifacts_for_transfer")
        m_dev_sum = summarize_source_rows(m_res["per_source_60s"], include_5c=True)
        m_dev_excl12_sum = summarize_source_rows([r for r in m_res["per_source_60s"] if r["source"] != "cc0_12"], include_5c=True)
        print(
            f"  [Music dev 60s W{W} c={m_c_run:.3f}] rest={m_dev_sum['always_rest']['net']:+6.2f} "
            f"on={m_dev_sum['always_on']['net']:+6.2f} loud={m_dev_sum['current_loudness_raw']['net']:+6.2f} "
            f"sh10={m_dev_sum['short_10f']['net']:+6.2f} long={m_dev_sum['long_raw']['net']:+6.2f} "
            f"dp={m_dev_sum['approx_dp_ref']['net']:+6.2f} | dLS={m_dev_sum['delta_long_minus_short']:+5.2f} "
            f"strip={m_dev_sum['delta_long_minus_stripped']:+5.2f} | "
            f"5C off={m_dev_sum['fivec_off']['net']:+6.2f} on={m_dev_sum['fivec_on_unpaid']['net']:+6.2f} "
            f"paid={m_dev_sum['fivec_on_paid']['net']:+6.2f}",
            flush=True,
        )

        # 2) Music -> 10 DEMAND zero-shot transfer (frozen music-train c_run & models, W20 primary)
        zeroshot_block = None
        if W == 20:
            zs = run_fold_suite(
                [segs for _, segs in m_train_60],
                [(name, segs60, None) for name, segs60, _ in d_sources],
                base_v1b,
                device,
                run_5c_pair=True,
                fixed_c_run=m_c_run,
                train_norm_override=(m_aud_norm, m_vis_norm, m_loud_cfg),
                pretrained_models=m_models,
            )
            zs.pop("_artifacts_for_transfer")
            zs["summary_10src_60s"] = summarize_source_rows(zs["per_source_60s"], include_5c=True)
            zeroshot_block = zs
            zsm = zs["summary_10src_60s"]
            print(
                f"  [Music->DEMAND 0-shot W20 c={m_c_run:.3f}] rest={zsm['always_rest']['net']:+6.2f} "
                f"sh10={zsm['short_10f']['net']:+6.2f} long={zsm['long_raw']['net']:+6.2f} "
                f"5Coff={zsm['fivec_off']['net']:+6.2f} 5Con={zsm['fivec_on_unpaid']['net']:+6.2f} "
                f"dp={zsm['approx_dp_ref']['net']:+6.2f}",
                flush=True,
            )

        # 3) DEMAND 10-Fold Outer Leave-One-Recording-Out (LOO)
        loo_60_rows = []
        loo_full_rows = []
        for k in range(len(d_sources)):
            tf0 = time.perf_counter()
            tr_9 = [d_sources[j][1] for j in range(len(d_sources)) if j != k]
            ev_name, ev_60, ev_full = d_sources[k]
            f_res = run_fold_suite(
                tr_9,
                [(ev_name, ev_60, ev_full if W == 20 else None)],
                base_v1b,
                device,
                run_5c_pair=do_5c_loo,
            )
            f_res.pop("_artifacts_for_transfer")
            loo_60_rows.extend(f_res["per_source_60s"])
            loo_full_rows.extend(f_res["per_source_full"])
            r0 = f_res["per_source_60s"][0]
            print(
                f"    [LOO W{W} {k+1:2d}/10 {ev_name:16s} {time.perf_counter()-tf0:4.1f}s] "
                f"sh10={r0['short_10f']['net']:+6.2f} long={r0['long_raw']['net']:+6.2f} "
                f"dp={r0['approx_dp_ref']['net']:+6.2f} dLS={r0['delta_long_minus_short']:+5.2f}",
                flush=True,
            )

        d_loo_sum = summarize_source_rows(loo_60_rows, include_5c=do_5c_loo)
        d_full_sum = summarize_source_rows(loo_full_rows, include_5c=do_5c_loo) if loo_full_rows else {}
        extra_5c = (
            f" | 5C off={d_loo_sum['fivec_off']['net']:+6.2f} on={d_loo_sum['fivec_on_unpaid']['net']:+6.2f} "
            f"paid={d_loo_sum['fivec_on_paid']['net']:+6.2f} R2:{d_loo_sum['mean_probe_1.64s_r2_off']:.3f}->{d_loo_sum['mean_probe_1.64s_r2_on']:.3f}"
            if do_5c_loo else ""
        )
        print(
            f"  [DEMAND 10-LOO 60s W{W}] rest={d_loo_sum['always_rest']['net']:+6.2f} "
            f"on={d_loo_sum['always_on']['net']:+6.2f} loud={d_loo_sum['current_loudness_raw']['net']:+6.2f} "
            f"sh10={d_loo_sum['short_10f']['net']:+6.2f} long={d_loo_sum['long_raw']['net']:+6.2f} "
            f"dp={d_loo_sum['approx_dp_ref']['net']:+6.2f} | dLS={d_loo_sum['delta_long_minus_short']:+5.2f} "
            f"strip={d_loo_sum['delta_long_minus_stripped']:+5.2f} vis_dLS={d_loo_sum['delta_vis_long_minus_short']:+5.2f}{extra_5c}",
            flush=True,
        )

        full_report["by_warmup"][f"W{W}"] = {
            "warmup_frames": W,
            "warmup_sec": round(W * 0.04, 2),
            "music_dev": {
                **m_res,
                "summary_dev_60s": m_dev_sum,
                "summary_dev_60s_excl12": m_dev_excl12_sum,
                "summary_dev_full_endurance": summarize_source_rows(m_res["per_source_full"], include_5c=True),
            },
            "music_to_demand_zeroshot": zeroshot_block,
            "demand_10fold_loo": {
                "per_source_60s": loo_60_rows,
                "summary_60s": d_loo_sum,
                "per_source_300s_endurance": loo_full_rows,
                "summary_300s_endurance": d_full_sum,
            },
        }

    full_report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    V1_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = V1_OUT_DIR / "tables23_audit.json"
    out_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Tables 2 & 3 audit to {out_path} in {full_report['elapsed_sec']}s", flush=True)
    return full_report


if __name__ == "__main__":
    run_tables23()
