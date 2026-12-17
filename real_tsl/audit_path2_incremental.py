"""Path 2 Incremental Audit (§65.3): Delayed t -> t+5 8-band selection comparing:
  - mean10 (10-frame causal moving average of de-standardized linear filter-bank response)
  - mean10_hyst (mean10 with train-fit switching hysteresis)
  - mean10 + 5C-OFF, mean10 + 5C-ON (unweighted sum)
  - Lightweight disagreement selector (sel_on, sel_off) + same-head prediction swap
  - Matched-capacity recent-observation-only selector (sel_obs_ctrl: mean10 vs cur/short2)
  - Switching cost curve (predetermined relative cost grid), per-source disagreement gain/loss,
    and post-hoc stratification by whether the dominant band shifted between t and t+5.

Read-only on TSL/, step1b/, v0 archive, and sealed music test split.
"""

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

from audit_path2_band_select import group_bands, spec_z_to_linear_energy
from audit_v1_table1 import DEMAND_60S_STARTS_SEC, slice_wave_60s
from features_v1 import rollout_5c_instrumented
from manifest import build_manifest
from tsl_stream import FIRST_OUTPUT, HORIZON, PlasticityParams, Stage6M2Chain, configure_deterministic, load_wav_16k_mono
from wiring_v1 import V1_OUT_DIR, code_digests


N_BANDS = 8
MEAN_WIN = 10
SEEDS = (101, 202, 303)
# Predetermined relative switching-cost multipliers (fraction of train mean per-frame oracle band response)
COST_GRID_REL = (0.0, 0.02, 0.05, 0.10, 0.20, 0.40)


def causal_moving_avg(x: np.ndarray, win: int = MEAN_WIN) -> np.ndarray:
    """Strictly causal moving average over [max(0, t-win+1) .. t] for every frame t."""
    T, B = x.shape
    cs = np.vstack([np.zeros((1, B), dtype=np.float64), np.cumsum(x, axis=0, dtype=np.float64)])
    idx = np.arange(T)
    lo = np.maximum(0, idx - win + 1)
    counts = (idx - lo + 1)[:, None].astype(np.float64)
    return (cs[idx + 1] - cs[lo]) / counts


def causal_moving_std(x: np.ndarray, win: int = MEAN_WIN) -> np.ndarray:
    m1 = causal_moving_avg(x, win)
    m2 = causal_moving_avg(x * x, win)
    return np.sqrt(np.maximum(m2 - m1 * m1, 0.0))


def apply_hysteresis(scores: np.ndarray, margin_rel: float) -> np.ndarray:
    """Sequential causal command selection with relative switching hysteresis margin.
    Command issued at t = FIRST_OUTPUT..T-HORIZON-1. Returns int64 (T,) commands.
    """
    T, B = scores.shape
    cmds = np.zeros(T, dtype=np.int64)
    if T <= FIRST_OUTPUT:
        return cmds
    cur = int(np.argmax(scores[FIRST_OUTPUT]))
    cmds[FIRST_OUTPUT] = cur
    for t in range(FIRST_OUTPUT + 1, T):
        row = scores[t]
        best = int(np.argmax(row))
        if best != cur:
            if row[best] > row[cur] * (1.0 + margin_rel):
                cur = best
        cmds[t] = cur
    return cmds


def score_command_trace(
    cmds: np.ndarray,
    true_bands: np.ndarray,  # (T, B)
    rms: np.ndarray,
    silence_rms: float,
    cost_abs_list: list[float],
) -> dict:
    """Strictly delayed t -> t+5 settlement; commands never overwrite earlier commands.
    Switching is counted continuously across all issued commands t = FIRST_OUTPUT+1 .. T-HORIZON-1.
    """
    T = len(true_bands)
    t_idx = np.arange(FIRST_OUTPUT, T - HORIZON, dtype=np.int64)
    fut_idx = t_idx + HORIZON

    yf = true_bands[fut_idx]                      # (N, B)
    chosen = cmds[t_idx]                          # (N,)
    got = yf[np.arange(len(t_idx)), chosen]       # (N,)
    best_idx = np.argmax(yf, axis=1)
    best_e = yf[np.arange(len(t_idx)), best_idx]

    switches = np.zeros(len(t_idx), dtype=np.float64)
    if len(t_idx) > 1:
        switches[1:] = (chosen[1:] != chosen[:-1]).astype(np.float64)
    sw_count = int(np.sum(switches))
    sw_rate = float(np.mean(switches[1:])) if len(t_idx) > 1 else 0.0

    is_silent = rms[fut_idx] < silence_rms
    is_active = ~is_silent

    sum_best_act = float(np.sum(best_e[is_active])) + 1e-12
    sum_got_act = float(np.sum(got[is_active]))
    sum_best_all = float(np.sum(best_e)) + 1e-12
    sum_got_all = float(np.sum(got))

    # Cost curve: net captured energy share relative to oracle (sum(got - c*sw) / sum(best)) across continuous stream
    cost_curve = {}
    for c_rel, c_abs in zip(COST_GRID_REL, cost_abs_list):
        net_share = float((sum_got_all - c_abs * sw_count) / sum_best_all)
        cost_curve[f"c{c_rel:.2f}"] = round(net_share, 5)

    return {
        "n_active": int(np.sum(is_active)),
        "n_silent": int(np.sum(is_silent)),
        "share_active": round(sum_got_act / sum_best_act, 5),
        "share_all": round(sum_got_all / sum_best_all, 5),
        "regret_active": round(float(np.mean(best_e[is_active] - got[is_active])), 6) if np.any(is_active) else 0.0,
        "top1_active": round(float(np.mean(chosen[is_active] == best_idx[is_active])), 5) if np.any(is_active) else 0.0,
        "switches": sw_count,
        "switch_rate": round(sw_rate, 5),
        "cost_curve": cost_curve,
    }


def disagreement_audit(
    cmds_cand: np.ndarray,
    cmds_m10: np.ndarray,
    true_bands: np.ndarray,
    rms: np.ndarray,
    silence_rms: float,
) -> dict:
    """§65.3 #2: Disagreement rate, realized energy gain/loss on disagreement frames,
    and post-hoc stratification by whether the dominant band shifted between t and t+5.
    """
    T = len(true_bands)
    t_idx = np.arange(FIRST_OUTPUT, T - HORIZON, dtype=np.int64)
    fut_idx = t_idx + HORIZON
    yf = true_bands[fut_idx]
    yc = true_bands[t_idx]
    active = rms[fut_idx] >= silence_rms

    c_cand = cmds_cand[t_idx]
    c_m10 = cmds_m10[t_idx]
    dis = (c_cand != c_m10) & active

    n_act = int(np.sum(active))
    n_dis = int(np.sum(dis))
    sum_best_act = float(np.sum(np.max(yf[active], axis=1))) + 1e-12

    e_cand = yf[np.arange(len(t_idx)), c_cand]
    e_m10 = yf[np.arange(len(t_idx)), c_m10]
    diff = e_cand - e_m10

    shifted = (np.argmax(yf, axis=1) != np.argmax(yc, axis=1)) & active
    stayed = (~shifted) & active

    def strat(mask: np.ndarray) -> dict:
        m = dis & mask
        nm = int(np.sum(m))
        if nm == 0:
            return {"n_dis": 0, "net_gain_share": 0.0, "win_rate": 0.0}
        return {
            "n_dis": nm,
            "net_gain_share": round(float(np.sum(diff[m]) / sum_best_act), 5),
            "win_rate": round(float(np.mean(diff[m] > 0.0)), 4),
        }

    return {
        "disagree_rate": round(n_dis / max(n_act, 1), 5),
        "n_dis": n_dis,
        "net_gain_share_on_dis": round(float(np.sum(diff[dis]) / sum_best_act), 5) if n_dis else 0.0,
        "win_rate_on_dis": round(float(np.mean(diff[dis] > 0.0)), 4) if n_dis else 0.0,
        "posthoc_shifted_dom": strat(shifted),
        "posthoc_stayed_dom": strat(stayed),
    }


def build_selector_features(
    true_bands: np.ndarray,   # (T, B)
    m10: np.ndarray,          # (T, B)
    std10: np.ndarray,        # (T, B)
    alt_scores: np.ndarray,   # (T, B) prediction bands (for sel_on/sel_off) OR cur/short2 bands (for sel_obs_ctrl)
    delivered_mse: np.ndarray | None,
    err_valid: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal 6-dim minimal disagreement-selector features (§65.3 #1):
      0: relative gap in m10: (m10[b_m10] - m10[b_alt]) / (m10[b_m10] + eps)
      1: relative gap in alt_scores: (alt[b_alt] - alt[b_m10]) / (alt[b_alt] + eps)
      2: recent volatility of b_m10 (std10 / (m10 + eps))
      3: recent volatility of b_alt (std10 / (m10 + eps))
      4: current-frame relative preference (cur[b_alt] - cur[b_m10]) / (cur[b_alt] + cur[b_m10] + eps)
      5: causal settled historical return difference of alt vs m10 up to frame t (strictly using k <= t - H!)
    Returns (feats (T, 6), b_m10 (T,), b_alt (T,)).
    """
    T, B = true_bands.shape
    b_m10 = np.argmax(m10, axis=1)
    b_alt = np.argmax(alt_scores, axis=1)
    t_all = np.arange(T)

    m_b0 = m10[t_all, b_m10]
    m_b1 = m10[t_all, b_alt]
    a_b0 = alt_scores[t_all, b_m10]
    a_b1 = alt_scores[t_all, b_alt]
    c_b0 = true_bands[t_all, b_m10]
    c_b1 = true_bands[t_all, b_alt]

    eps = 1e-9
    f0 = (m_b0 - m_b1) / (m_b0 + eps)
    f1 = (a_b1 - a_b0) / (a_b1 + eps)
    f2 = std10[t_all, b_m10] / (m_b0 + eps)
    f3 = std10[t_all, b_alt] / (m_b1 + eps)
    f4 = (c_b1 - c_b0) / (c_b1 + c_b0 + eps)

    # Feature 5: Strictly causal settled historical advantage of b_alt over b_m10 up to frame t!
    # At frame t, only decisions issued at k <= t - HORIZON have settled at k + HORIZON <= t.
    settled_gain = np.zeros(T, dtype=np.float64)
    settled_den = np.zeros(T, dtype=np.float64)
    if T > FIRST_OUTPUT + HORIZON:
        k_idx = np.arange(FIRST_OUTPUT, T - HORIZON)
        arr_idx = k_idx + HORIZON
        e_alt_k = true_bands[arr_idx, b_alt[k_idx]]
        e_m10_k = true_bands[arr_idx, b_m10[k_idx]]
        settled_gain[arr_idx] = e_alt_k - e_m10_k
        settled_den[arr_idx] = e_m10_k

    # Causal EMA of settled advantage (tau = 4s = 100 frames)
    alpha = 1.0 - np.exp(-1.0 / 100.0)
    f5 = np.zeros(T, dtype=np.float64)
    eg, ed = 0.0, 0.0
    for t in range(T):
        if t >= FIRST_OUTPUT + HORIZON:
            eg = (1.0 - alpha) * eg + alpha * settled_gain[t]
            ed = (1.0 - alpha) * ed + alpha * settled_den[t]
        f5[t] = eg / (ed + eps) if ed > 1e-12 else 0.0

    feats = np.stack([f0, f1, f2, f3, f4, f5], axis=1)
    feats = np.clip(feats, -5.0, 5.0).astype(np.float32)
    return feats, b_m10, b_alt


class DisagreementSelector(nn.Module):
    """Tiny matched-capacity MLP (6 -> 16 -> 1, 129 params) deciding trust-alt vs keep-mean10."""

    def __init__(self, in_dim: int = 6, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_selector(
    train_items: list[dict],   # each: {feats, b_m10, b_alt, true_bands}
    seed: int,
    device: torch.device,
    epochs: int = 120,
) -> tuple[DisagreementSelector, np.ndarray, np.ndarray, float]:
    """Train selector strictly on train disagreement frames (t in FIRST_OUTPUT..T-H-1 where b_alt != b_m10)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    Xs, ys, ws = [], [], []
    for item in train_items:
        T = len(item["true_bands"])
        t_idx = np.arange(FIRST_OUTPUT, T - HORIZON)
        fut = t_idx + HORIZON
        dis = item["b_alt"][t_idx] != item["b_m10"][t_idx]
        if not np.any(dis):
            continue
        ti = t_idx[dis]
        fi = fut[dis]
        e_alt = item["true_bands"][fi, item["b_alt"][ti]]
        e_m10 = item["true_bands"][fi, item["b_m10"][ti]]
        diff = e_alt - e_m10
        scale = float(np.mean(np.max(item["true_bands"][fut], axis=1))) + 1e-9
        Xs.append(item["feats"][ti])
        ys.append((diff > 0.0).astype(np.float32))
        ws.append(np.clip(np.abs(diff) / scale, 0.05, 3.0).astype(np.float32))

    if not Xs:
        # Degenerate: zero disagreements on train -> always keep mean10
        model = DisagreementSelector().to(device).eval()
        return model, np.zeros(6, dtype=np.float32), np.ones(6, dtype=np.float32), 1e9

    X_all = np.concatenate(Xs, axis=0)
    y_all = np.concatenate(ys, axis=0)
    w_all = np.concatenate(ws, axis=0)
    mean = X_all.mean(axis=0).astype(np.float32)
    std = np.maximum(X_all.std(axis=0), 1e-4).astype(np.float32)
    Xn = (X_all - mean) / std

    model = DisagreementSelector().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-3)
    xt = torch.from_numpy(Xn).to(device)
    yt = torch.from_numpy(y_all).to(device)
    wt = torch.from_numpy(w_all / (w_all.mean() + 1e-9)).to(device)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    model.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = (bce(model(xt), yt) * wt).mean()
        loss.backward()
        opt.step()

    # Select logit threshold strictly on train (maximizing zero-fee captured energy share across train items)
    model.eval()
    with torch.inference_mode():
        probs_per_item = [
            model(torch.from_numpy((item["feats"] - mean) / std).to(device)).cpu().numpy()
            for item in train_items
        ]

    best_th = 0.0
    best_gain = -1e18
    for th in (-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0, 2.0):
        tot = 0.0
        for item, sc in zip(train_items, probs_per_item):
            T = len(item["true_bands"])
            t_idx = np.arange(FIRST_OUTPUT, T - HORIZON)
            fut = t_idx + HORIZON
            dis = item["b_alt"][t_idx] != item["b_m10"][t_idx]
            pick_alt = dis & (sc[t_idx] > th)
            cmds = np.where(pick_alt, item["b_alt"][t_idx], item["b_m10"][t_idx])
            got = float(np.sum(item["true_bands"][fut, cmds]))
            best_e = float(np.sum(np.max(item["true_bands"][fut], axis=1))) + 1e-12
            tot += got / best_e
        if tot > best_gain:
            best_gain = tot
            best_th = th

    return model, mean, std, float(best_th)


@torch.inference_mode()
def apply_selector(
    model: DisagreementSelector,
    mean: np.ndarray,
    std: np.ndarray,
    th: float,
    feats: np.ndarray,
    b_m10: np.ndarray,
    b_alt: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    sc = model(torch.from_numpy((feats - mean) / std).to(device)).cpu().numpy()
    pick_alt = (b_alt != b_m10) & (sc > th)
    return np.where(pick_alt, b_alt, b_m10).astype(np.int64)


def run_incremental_audit() -> dict:
    t0 = time.perf_counter()
    device = configure_deterministic()
    manifest = build_manifest()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)
    mean32 = chain.adapter.normalizer.mean[:32].astype(np.float64)
    std32 = chain.adapter.normalizer.std[:32].astype(np.float64)
    silence_rms = float(chain.gate.silence_rms)

    tracks = manifest["w_real_cc0_music"]["tracks"]
    demand = manifest["w_field_demand_sample"]["entries"]

    def encode_seg(wave: np.ndarray):
        enc = chain.encode_wave(wave)
        tr_on = rollout_5c_instrumented(chain, enc, PlasticityParams(online=True))
        tr_off = rollout_5c_instrumented(chain, enc, PlasticityParams(online=False))
        return {
            "b8_true": group_bands(spec_z_to_linear_energy(enc.targets, mean32, std32), N_BANDS),
            "b8_on": group_bands(spec_z_to_linear_energy(tr_on.issued_pred, mean32, std32), N_BANDS),
            "b8_off": group_bands(spec_z_to_linear_energy(tr_off.issued_pred, mean32, std32), N_BANDS),
            "rms": enc.rms,
            "mse_on_vec": tr_on.delivered_mse,
            "mse_off_vec": tr_off.delivered_mse,
            "err_valid": tr_on.err_valid,
        }

    print("Encoding reusable 8-band linear-response caches (Music train/dev 60s + DEMAND 10x3x60s + 10x300s)...", flush=True)
    m_train = [(f"cc0_{t['track_id']}", [encode_seg(slice_wave_60s(load_wav_16k_mono(t["path"]), 0))])
               for t in tracks if t["split"] == "train" and t["is_ge_60s"]]
    m_dev = [(f"cc0_{t['track_id']}", [encode_seg(slice_wave_60s(load_wav_16k_mono(t["path"]), 0))], None)
             for t in tracks if t["split"] == "dev" and t["is_ge_60s"]]
    d_10 = []
    for d in demand:
        w = load_wav_16k_mono(d["path"])
        segs60 = [encode_seg(slice_wave_60s(w, st)) for st in DEMAND_60S_STARTS_SEC]
        s300 = encode_seg(w)
        d_10.append((f"demand_{d['scene_code'].lower()}", segs60, s300))
    print(f"Encoded all caches in {time.perf_counter() - t0:.1f}s.", flush=True)

    def eval_domain(scale_mode: str, train_fn, eval_sources, include_300s: bool):
        per_src_60 = []
        per_src_300 = []

        for idx, (src_name, segs60, seg300) in enumerate(eval_sources):
            tr_srcs = train_fn(idx)

            # 1) Train-only band equalization weights + proper per-segment share fixed-band selection (§65.2)
            tr_raw_means = [
                np.mean([s["b8_true"][FIRST_OUTPUT + HORIZON:].mean(axis=0) for s in tsegs], axis=0)
                for _, tsegs in tr_srcs
            ]
            band_wt = (1.0 / np.maximum(np.mean(tr_raw_means, axis=0), 1e-12)) if scale_mode == "train_equalized" else np.ones(N_BANDS)

            # Select train_fixed_band by mean per-segment share averaged equally across train sources (tie -> smallest idx)
            band_shares = np.zeros(N_BANDS, dtype=np.float64)
            for _, tsegs in tr_srcs:
                src_b = np.zeros(N_BANDS, dtype=np.float64)
                for s in tsegs:
                    bt = s["b8_true"][FIRST_OUTPUT + HORIZON:] * band_wt[None, :]
                    best_sum = float(np.sum(np.max(bt, axis=1))) + 1e-12
                    src_b += bt.sum(axis=0) / best_sum
                band_shares += src_b / len(tsegs)
            fixed_band = int(np.argmax(band_shares))

            # Train mean per-frame oracle band response -> defines consistent absolute switching costs for the curve!
            oracle_means = []
            for _, tsegs in tr_srcs:
                om = [float(np.mean(np.max(s["b8_true"][FIRST_OUTPUT + HORIZON:] * band_wt[None, :], axis=1))) for s in tsegs]
                oracle_means.append(float(np.mean(om)))
            train_oracle_scale = float(np.mean(oracle_means))
            cost_abs_list = [c_rel * train_oracle_scale for c_rel in COST_GRID_REL]

            # Build train items for hysteresis search & selectors
            def prep_seg(s: dict) -> dict:
                bt = s["b8_true"] * band_wt[None, :]
                bo = s["b8_on"] * band_wt[None, :]
                bf = s["b8_off"] * band_wt[None, :]
                m10 = causal_moving_avg(bt, MEAN_WIN)
                st10 = causal_moving_std(bt, MEAN_WIN)
                # Recent-observation-only alternative: 2-frame causal short avg (no 5C/M2!)
                m2_obs = causal_moving_avg(bt, 2)
                f_on, bm, ba_on = build_selector_features(bt, m10, st10, bo, s["mse_on_vec"], s["err_valid"])
                f_off, _, ba_off = build_selector_features(bt, m10, st10, bf, s["mse_off_vec"], s["err_valid"])
                f_obs, _, ba_obs = build_selector_features(bt, m10, st10, m2_obs, None, None)
                return {
                    "true_bands": bt, "pred_on": bo, "pred_off": bf, "m10": m10, "std10": st10, "rms": s["rms"],
                    "f_on": f_on, "b_m10": bm, "b_on": ba_on,
                    "f_off": f_off, "b_off": ba_off,
                    "f_obs": f_obs, "b_obs": ba_obs,
                }

            tr_prepped = [prep_seg(s) for _, tsegs in tr_srcs for s in tsegs]

            # Fit hysteresis margin for mean10_hyst strictly on train (for representative moderate cost c=0.10, fixed across curve)
            best_hyst = 0.0
            best_hyst_val = -1e18
            c010 = cost_abs_list[COST_GRID_REL.index(0.10)]
            for mh in (0.0, 0.05, 0.10, 0.15, 0.25, 0.40):
                vals = []
                for tp in tr_prepped:
                    cm = apply_hysteresis(tp["m10"], mh)
                    sc = score_command_trace(cm, tp["true_bands"], tp["rms"], silence_rms, cost_abs_list)
                    vals.append(sc["cost_curve"]["c0.10"])
                v = float(np.mean(vals))
                if v > best_hyst_val:
                    best_hyst_val = v
                    best_hyst = mh

            # Train 3-seed matched selectors (sel_on, sel_off, sel_obs_ctrl) strictly on train!
            tr_on_items = [{"feats": p["f_on"], "b_m10": p["b_m10"], "b_alt": p["b_on"], "true_bands": p["true_bands"]} for p in tr_prepped]
            tr_off_items = [{"feats": p["f_off"], "b_m10": p["b_m10"], "b_alt": p["b_off"], "true_bands": p["true_bands"]} for p in tr_prepped]
            tr_obs_items = [{"feats": p["f_obs"], "b_m10": p["b_m10"], "b_alt": p["b_obs"], "true_bands": p["true_bands"]} for p in tr_prepped]

            sel_on_models = [train_selector(tr_on_items, sd, device) for sd in SEEDS]
            sel_off_models = [train_selector(tr_off_items, sd, device) for sd in SEEDS]
            sel_obs_models = [train_selector(tr_obs_items, sd, device) for sd in SEEDS]

            def eval_one(s: dict) -> dict:
                p = prep_seg(s)
                bt, m10, bo, bf, rms = p["true_bands"], p["m10"], p["pred_on"], p["pred_off"], p["rms"]

                c_m10 = p["b_m10"]
                c_hyst = apply_hysteresis(m10, best_hyst)
                c_off = p["b_off"]
                c_on = p["b_on"]
                c_pers = np.argmax(bt, axis=1)
                c_fix = np.full(len(bt), fixed_band, dtype=np.int64)
                c_sum_off = np.argmax(m10 + bf, axis=1)
                c_sum_on = np.argmax(m10 + bo, axis=1)

                fixed_methods = {
                    "mean10": c_m10,
                    "mean10_hyst": c_hyst,
                    "persist_cur": c_pers,
                    "train_fixed": c_fix,
                    "5c_off": c_off,
                    "5c_on": c_on,
                    "mean10_plus_off": c_sum_off,
                    "mean10_plus_on": c_sum_on,
                }
                res = {
                    name: score_command_trace(cm, bt, rms, silence_rms, cost_abs_list)
                    for name, cm in fixed_methods.items()
                }
                res["disagree_5c_on_vs_m10"] = disagreement_audit(c_on, c_m10, bt, rms, silence_rms)
                res["disagree_sum_on_vs_m10"] = disagreement_audit(c_sum_on, c_m10, bt, rms, silence_rms)

                # Multi-seed selector evaluations + same-head prediction swap (§65.3 #2)!
                seed_sel = {k: [] for k in ("sel_obs_ctrl", "sel_off", "sel_on", "sel_onHead_offPred", "sel_offHead_onPred")}
                seed_dis_on = []
                for s_idx, sd in enumerate(SEEDS):
                    m_obs, mu_o, st_o, th_o = sel_obs_models[s_idx]
                    m_off, mu_f, st_f, th_f = sel_off_models[s_idx]
                    m_on, mu_n, st_n, th_n = sel_on_models[s_idx]

                    cm_obs = apply_selector(m_obs, mu_o, st_o, th_o, p["f_obs"], p["b_m10"], p["b_obs"], device)
                    cm_off = apply_selector(m_off, mu_f, st_f, th_f, p["f_off"], p["b_m10"], p["b_off"], device)
                    cm_on = apply_selector(m_on, mu_n, st_n, th_n, p["f_on"], p["b_m10"], p["b_on"], device)
                    # Same-head prediction swaps!
                    cm_onH_offP = apply_selector(m_on, mu_n, st_n, th_n, p["f_off"], p["b_m10"], p["b_off"], device)
                    cm_offH_onP = apply_selector(m_off, mu_f, st_f, th_f, p["f_on"], p["b_m10"], p["b_on"], device)

                    seed_sel["sel_obs_ctrl"].append(score_command_trace(cm_obs, bt, rms, silence_rms, cost_abs_list))
                    seed_sel["sel_off"].append(score_command_trace(cm_off, bt, rms, silence_rms, cost_abs_list))
                    seed_sel["sel_on"].append(score_command_trace(cm_on, bt, rms, silence_rms, cost_abs_list))
                    seed_sel["sel_onHead_offPred"].append(score_command_trace(cm_onH_offP, bt, rms, silence_rms, cost_abs_list))
                    seed_sel["sel_offHead_onPred"].append(score_command_trace(cm_offH_onP, bt, rms, silence_rms, cost_abs_list))
                    seed_dis_on.append(disagreement_audit(cm_on, c_m10, bt, rms, silence_rms))

                def avg_trace(lst):
                    return {
                        "share_active": round(float(np.mean([x["share_active"] for x in lst])), 5),
                        "share_all": round(float(np.mean([x["share_all"] for x in lst])), 5),
                        "regret_active": round(float(np.mean([x["regret_active"] for x in lst])), 6),
                        "top1_active": round(float(np.mean([x["top1_active"] for x in lst])), 5),
                        "switches": round(float(np.mean([x["switches"] for x in lst])), 2),
                        "switch_rate": round(float(np.mean([x["switch_rate"] for x in lst])), 5),
                        "cost_curve": {
                            ck: round(float(np.mean([x["cost_curve"][ck] for x in lst])), 5)
                            for ck in lst[0]["cost_curve"]
                        },
                    }

                for k, lst in seed_sel.items():
                    res[k] = avg_trace(lst)
                res["sel_per_seed_share"] = [
                    {
                        "seed": SEEDS[i],
                        "sel_obs": seed_sel["sel_obs_ctrl"][i]["share_active"],
                        "sel_off": seed_sel["sel_off"][i]["share_active"],
                        "sel_on": seed_sel["sel_on"][i]["share_active"],
                        "onHead_offPred": seed_sel["sel_onHead_offPred"][i]["share_active"],
                        "offHead_onPred": seed_sel["sel_offHead_onPred"][i]["share_active"],
                    }
                    for i in range(len(SEEDS))
                ]
                res["disagree_sel_on_vs_m10"] = {
                    "disagree_rate": round(float(np.mean([x["disagree_rate"] for x in seed_dis_on])), 5),
                    "net_gain_share_on_dis": round(float(np.mean([x["net_gain_share_on_dis"] for x in seed_dis_on])), 5),
                    "win_rate_on_dis": round(float(np.mean([x["win_rate_on_dis"] for x in seed_dis_on])), 4),
                    "posthoc_shifted_gain": round(float(np.mean([x["posthoc_shifted_dom"]["net_gain_share"] for x in seed_dis_on])), 5),
                    "posthoc_stayed_gain": round(float(np.mean([x["posthoc_stayed_dom"]["net_gain_share"] for x in seed_dis_on])), 5),
                }
                return res

            def agg_segs(seg_res_list: list[dict], label: str) -> dict:
                methods = (
                    "mean10", "mean10_hyst", "persist_cur", "train_fixed",
                    "5c_off", "5c_on", "mean10_plus_off", "mean10_plus_on",
                    "sel_obs_ctrl", "sel_off", "sel_on", "sel_onHead_offPred", "sel_offHead_onPred",
                )
                out = {"source": label, "fixed_band": fixed_band, "hyst_margin": best_hyst}
                for m in methods:
                    out[m] = {
                        "share_active": round(float(np.mean([x[m]["share_active"] for x in seg_res_list])), 5),
                        "share_all": round(float(np.mean([x[m]["share_all"] for x in seg_res_list])), 5),
                        "regret_active": round(float(np.mean([x[m]["regret_active"] for x in seg_res_list])), 6),
                        "top1_active": round(float(np.mean([x[m]["top1_active"] for x in seg_res_list])), 5),
                        "switches": round(float(np.mean([x[m]["switches"] for x in seg_res_list])), 2),
                        "switch_rate": round(float(np.mean([x[m]["switch_rate"] for x in seg_res_list])), 5),
                        "cost_curve": {
                            ck: round(float(np.mean([x[m]["cost_curve"][ck] for x in seg_res_list])), 5)
                            for ck in seg_res_list[0][m]["cost_curve"]
                        },
                    }
                out["disagree_5c_on_vs_m10"] = {
                    "disagree_rate": round(float(np.mean([x["disagree_5c_on_vs_m10"]["disagree_rate"] for x in seg_res_list])), 5),
                    "net_gain_share_on_dis": round(float(np.mean([x["disagree_5c_on_vs_m10"]["net_gain_share_on_dis"] for x in seg_res_list])), 5),
                    "shifted_gain": round(float(np.mean([x["disagree_5c_on_vs_m10"]["posthoc_shifted_dom"]["net_gain_share"] for x in seg_res_list])), 5),
                    "stayed_gain": round(float(np.mean([x["disagree_5c_on_vs_m10"]["posthoc_stayed_dom"]["net_gain_share"] for x in seg_res_list])), 5),
                }
                out["disagree_sel_on_vs_m10"] = {
                    k: round(float(np.mean([x["disagree_sel_on_vs_m10"][k] for x in seg_res_list])), 5)
                    for k in seg_res_list[0]["disagree_sel_on_vs_m10"]
                }
                out["sel_per_seed_share"] = [
                    {
                        "seed": SEEDS[i],
                        **{
                            k: round(float(np.mean([x["sel_per_seed_share"][i][k] for x in seg_res_list])), 5)
                            for k in ("sel_obs", "sel_off", "sel_on", "onHead_offPred", "offHead_onPred")
                        },
                    }
                    for i in range(len(SEEDS))
                ]
                return out

            per_src_60.append(agg_segs([eval_one(s) for s in segs60], src_name))
            if include_300s and seg300 is not None:
                per_src_300.append(agg_segs([eval_one(seg300)], f"{src_name}_300s"))

        def summarize(rows: list[dict]) -> dict:
            if not rows:
                return {}
            methods = (
                "mean10", "mean10_hyst", "persist_cur", "train_fixed",
                "5c_off", "5c_on", "mean10_plus_off", "mean10_plus_on",
                "sel_obs_ctrl", "sel_off", "sel_on", "sel_onHead_offPred", "sel_offHead_onPred",
            )
            out = {"n_sources": len(rows)}
            for m in methods:
                out[m] = {
                    "share_active": round(float(np.mean([r[m]["share_active"] for r in rows])), 5),
                    "top1_active": round(float(np.mean([r[m]["top1_active"] for r in rows])), 5),
                    "switch_rate": round(float(np.mean([r[m]["switch_rate"] for r in rows])), 5),
                    "cost_curve": {
                        ck: round(float(np.mean([r[m]["cost_curve"][ck] for r in rows])), 5)
                        for ck in rows[0][m]["cost_curve"]
                    },
                }
            # Key paired contrasts (percentage points)
            def contrast(a, b):
                diffs = [100.0 * (r[a]["share_active"] - r[b]["share_active"]) for r in rows]
                return {
                    "mean_pp": round(float(np.mean(diffs)), 3),
                    "median_pp": round(float(np.median(diffs)), 3),
                    "wins": f"{sum(1 for d in diffs if d > 0)}/{len(diffs)}",
                }
            out["contrasts_share_pp"] = {
                "sum_on_minus_m10": contrast("mean10_plus_on", "mean10"),
                "sum_off_minus_m10": contrast("mean10_plus_off", "mean10"),
                "sum_on_minus_sum_off": contrast("mean10_plus_on", "mean10_plus_off"),
                "sel_on_minus_m10": contrast("sel_on", "mean10"),
                "sel_on_minus_sel_obs": contrast("sel_on", "sel_obs_ctrl"),
                "sel_on_minus_sel_off": contrast("sel_on", "sel_off"),
                "sel_sameHead_onTrained_onMinusOff": contrast("sel_on", "sel_onHead_offPred"),
                "sel_sameHead_offTrained_onMinusOff": contrast("sel_offHead_onPred", "sel_off"),
                "5c_on_minus_m10": contrast("5c_on", "mean10"),
                "5c_on_minus_5c_off": contrast("5c_on", "5c_off"),
            }
            return out

        return {
            "per_source_60s": per_src_60,
            "summary_60s": summarize(per_src_60),
            "per_source_300s": per_src_300,
            "summary_300s": summarize(per_src_300),
        }

    report = {
        "audit_version": "phase0_v1_path2_incremental_s65",
        "code_sha256_prefix": {
            **code_digests(),
            "audit_path2_incremental.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        },
        "selector_params": sum(p.numel() for p in DisagreementSelector().parameters()),
        "cost_grid_rel": list(COST_GRID_REL),
        "results": {},
    }

    for scale_mode in ("raw_linear", "train_equalized"):
        res_m = eval_domain(scale_mode, lambda _: m_train, m_dev, include_300s=False)
        res_d = eval_domain(scale_mode, lambda idx: [(d_10[j][0], d_10[j][1]) for j in range(len(d_10)) if j != idx], d_10, include_300s=True)
        report["results"][scale_mode] = {"music_dev_60s": res_m, "demand_10_loo": res_d}

        for label, sm in ((f"Music 60s ({scale_mode})", res_m["summary_60s"]),
                          (f"DEMAND 60s ({scale_mode})", res_d["summary_60s"]),
                          (f"DEMAND 300s ({scale_mode})", res_d["summary_300s"])):
            c = sm["contrasts_share_pp"]
            print(
                f"[{label:28s}] m10={sm['mean10']['share_active']*100:.2f} hyst={sm['mean10_hyst']['share_active']*100:.2f} "
                f"m10+off={sm['mean10_plus_off']['share_active']*100:.2f} m10+on={sm['mean10_plus_on']['share_active']*100:.2f} "
                f"| sel_obs={sm['sel_obs_ctrl']['share_active']*100:.2f} sel_off={sm['sel_off']['share_active']*100:.2f} sel_on={sm['sel_on']['share_active']*100:.2f} "
                f"| 5c_on={sm['5c_on']['share_active']*100:.2f} | d(selOn-m10)={c['sel_on_minus_m10']['mean_pp']:+.2f}({c['sel_on_minus_m10']['wins']}) "
                f"d(selOn-obs)={c['sel_on_minus_sel_obs']['mean_pp']:+.2f} d(sameH_on)={c['sel_sameHead_onTrained_onMinusOff']['mean_pp']:+.2f}({c['sel_sameHead_onTrained_onMinusOff']['wins']})",
                flush=True,
            )

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    V1_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = V1_OUT_DIR / "path2_incremental_audit.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Path 2 incremental audit to {out_path} in {report['elapsed_sec']}s", flush=True)
    return report


if __name__ == "__main__":
    run_incremental_audit()
