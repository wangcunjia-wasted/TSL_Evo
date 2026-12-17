"""Pilot 7B-2 Diagnosis A (Part 1): Frozen Readout Probes + Per-Round Release-Chime Counterfactual.

Strictly follows GPT §§50-51:
  - All 9 g=256 continuous-migration W4 Late seats (r0: 3,4,5,7; r1: 3,4,8; r2: 4,7).
  - 5 Linear probes on identical full-life continuous streams (no round/onset/release inputs, no per-round reset):
      1) feat34   : raw 34-dim acoustic features entering M2
      2) x24      : frozen M2 24-dim recurrent output x(t)
      3) m8_reset : 8-dim controller output with h_{t-1}=0 every frame (isolates controller cross-frame accumulation)
      4) m8       : full frozen controller 8-dim state m(t)
      5) xm32     : concatenated [x(t), m(t)]
  - 2 Native controller readout probes (exact p4_gru.py formula, weights projected to [-5, 5]):
      6) native_65  : ONLY g[209:273] (W_mem) + g[208] (b_out) updated; sensory direct path & GRU8 frozen
      7) native_273 : supplemental full native readout g[:273] updated; GRU8 recurrent weights frozen
  - Strictly separated full-life dev streams:
      FIT = seed(rep, 24, 4, 256)
      VAL = seed(rep, 25, 4, 256)  (selects hyperparameter config per seat & probe)
      CFM = seed(rep, 26, 4, 256)  (locked final evaluation ONLY after selection! 480/600/720ms cooldowns, W3 & W4)
      GAP = seed(rep, 27, 4, 256)  (locked variable-blank +-20 frame confirmation!)
  - Per-round release-chime counterfactual on seed(rep, 33, 4, 256) verifying zero pre-release diff and
    reporting true pre-release Late-Empty hidden trajectories (auditing r2 u4 before 1.84s).
  - Sealed graduation exam 610199 is NEVER touched; probe weights NEVER flow back to evolution.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import time
import numpy as np
import torch
import torch.nn.functional as F

from p4_gru import forward as gru_fwd
from p6b_evolve import frozen, load, atomic_text
from p7b2_world import BIOMES, seed
from p7b2_evolve import ROOT
from p7b2_exams import build_mode_sound
from p7b2_step1_scan import discover_nine_seats
from p7b2_diagA_core import (
    KIND_FIT, KIND_VAL, KIND_CFM, KIND_GAP, KIND_CHIME_CF,
    seed_registry_table, eval_events_detailed, summarize_detailed, detailed_item,
    eval_cooldown_battery, native_readout_torch, compute_m_reset,
    release_chime_counterfactual_life,
)
from pilot4 import w, encode

PROBES = ("feat34", "x24", "m8_reset", "m8", "xm32", "native_65", "native_273")
# Balanced frame-level BCE + MIL hybrid grid: (w_pre, w_out, use_mil) — prevents 20x negative collapse on native_65/273!
HP_GRID = (
    (1.0, 1.0, False),
    (1.5, 1.5, False),
    (3.0, 2.0, False),
    (2.0, 2.0, True),
)


def build_offline_masks(events: np.ndarray, biome):
    """Build OFFLINE-ONLY training masks on FIT stream (never exposed to readout forward pass!).

    Returns:
      win_spans: list of (l, f_start, f_end_excl) for every Late round's legal pre-release window [warm, end]
      pre_mask:  (L, T) bool — frames in Late rounds BEFORE legal window (from round start up to f_start)
      out_mask:  (L, T) bool — ALL frames outside any Late legal window (includes Early, Empty, pre-window, post-window)
    """
    L, R, _ = events.shape
    T = int(events[0, :, 0].sum())
    warm = int(biome.warm_ms) * w.MS
    end = int(biome.end_ms) * w.MS
    win_spans = []
    in_win = np.zeros((L, T), dtype=bool)
    pre_mask = np.zeros((L, T), dtype=bool)
    for l in range(L):
        off = 0
        for j in range(R):
            nf, y, rel, onset = map(int, events[l, j])
            if y == 1 and rel > 0:
                arrival = off * w.HOP + rel
                f_list = []
                for li in range(nf):
                    t = (off + li + 1) * w.HOP
                    lag = arrival - t
                    if warm <= lag <= end:
                        f_list.append(off + li)
                if f_list:
                    fs, fe = f_list[0], f_list[-1] + 1
                    win_spans.append((l, fs, fe))
                    in_win[l, fs:fe] = True
                    pre_mask[l, off:fs] = True
            off += nf
    out_mask = ~in_win
    return win_spans, pre_mask, out_mask


def pack_win_indices(win_spans, device):
    """Pack variable-length (7-8 frame) window spans into fixed (N_late, W_max) gather indices + validity mask."""
    n_late = len(win_spans)
    w_max = max(fe - fs for _, fs, fe in win_spans)
    l_idx = np.zeros((n_late, w_max), dtype=np.int64)
    t_idx = np.zeros((n_late, w_max), dtype=np.int64)
    valid = np.zeros((n_late, w_max), dtype=bool)
    for idx, (l, fs, fe) in enumerate(win_spans):
        ln = fe - fs
        l_idx[idx, :ln] = l
        t_idx[idx, :ln] = np.arange(fs, fe)
        valid[idx, :ln] = True
    return (
        torch.as_tensor(l_idx, device=device),
        torch.as_tensor(t_idx, device=device),
        torch.as_tensor(valid, device=device),
    )


def balanced_window_loss(sc: torch.Tensor, l_idx, t_idx, valid, pos_mask_t, pre_mask_t, out_mask_t, w_pre: float, w_out: float, use_mil: bool):
    """Offline loss on FIT: balanced positive in-window vs pre-window & outside-window (prevents silent collapse)."""
    if use_mil:
        w_sc = sc[l_idx, t_idx].masked_fill(~valid, -1e4)
        pos_loss = F.softplus(0.60 - w_sc.max(dim=1).values).mean()
    else:
        pos_loss = F.softplus(-sc[pos_mask_t]).mean()
    pre_pen = F.softplus(sc[pre_mask_t]).mean()
    out_pen = F.softplus(sc[out_mask_t]).mean()
    return pos_loss + w_pre * pre_pen + w_out * out_pen


def select_best_shift_on_val(sc_v: np.ndarray, ev_val: np.ndarray, biome, lo: float, hi: float, n_pts: int = 41):
    """Select scalar bias shift db strictly on VAL stream (no peeking at CFM!)."""
    shifts = np.linspace(lo, hi, n_pts)
    fires = np.stack([sc_v + db > 0 for db in shifts], axis=0)
    rows = eval_events_detailed(
        fires, ev_val, int(biome.warm_ms) * w.MS, int(biome.end_ms) * w.MS,
        int(round(biome.cost * 10000)), w.HOP, w.READY,
    )
    mv = summarize_detailed(rows, ev_val[:, :, 1])
    # Rank by VAL W4 solo_net, tie-break by first_open_late_hit_rate
    best_i = max(range(len(shifts)), key=lambda i: (float(mv["solo_net"][i]), float(mv["first_open_late_hit_rate"][i])))
    return float(shifts[best_i]), detailed_item(mv, best_i)


def fit_linear_probe(feat_fit: torch.Tensor, feat_val: torch.Tensor, masks_fit, ev_val: np.ndarray, biome):
    """Fit 1D linear probe on FIT across HP_GRID (standardized on FIT stats only!), select HP & bias shift strictly on VAL."""
    device = feat_fit.device
    mu = feat_fit.reshape(-1, feat_fit.shape[-1]).mean(dim=0)
    sd = feat_fit.reshape(-1, feat_fit.shape[-1]).std(dim=0).clamp_min(1e-4)
    zf = (feat_fit - mu) / sd
    zv = (feat_val - mu) / sd

    l_idx, t_idx, valid, pos_t, pre_t, out_t = masks_fit
    D = feat_fit.shape[-1]

    best_key = (-1e9, -1e9)
    best_state = None
    best_hp = None
    best_val_metrics = None

    for hp_i, (w_pre, w_out, use_mil) in enumerate(HP_GRID):
        torch.manual_seed(1000 + hp_i)
        w_lin = torch.zeros(D, device=device, requires_grad=True)
        b_lin = torch.tensor(0.0, device=device, requires_grad=True)
        opt = torch.optim.Adam([w_lin, b_lin], lr=0.05)
        for _ in range(260):
            opt.zero_grad()
            sc = zf @ w_lin + b_lin
            loss = balanced_window_loss(sc, l_idx, t_idx, valid, pos_t, pre_t, out_t, w_pre, w_out, use_mil) + 1e-4 * (w_lin ** 2).sum()
            loss.backward()
            opt.step()
        with torch.no_grad():
            sc_v = (zv @ w_lin + b_lin).cpu().numpy()
            db, val_m = select_best_shift_on_val(sc_v, ev_val, biome, -5.0, 2.0, n_pts=41)
            key = (val_m["solo_net"], val_m["first_open_late_hit_rate"])
            if key > best_key:
                best_key = key
                best_state = (w_lin.detach().clone(), (b_lin.detach() + db).clone(), mu.clone(), sd.clone())
                best_hp = dict(w_pre=w_pre, w_out=w_out, use_mil=use_mil, val_db=round(db, 4))
                best_val_metrics = val_m

    return best_state, best_hp, best_val_metrics


def fit_native_probe(g_row: np.ndarray, x_fit: torch.Tensor, m_fit: torch.Tensor,
                     x_val: torch.Tensor, m_val: torch.Tensor,
                     masks_fit, ev_val: np.ndarray, biome, mode: str = "native_65"):
    """Fit constrained native readout (native_65: W_mem+b_out; native_273: full g[:273]) on FIT, select strictly on VAL within [-5,5]."""
    device = x_fit.device
    p0 = torch.as_tensor(g_row[0], device=device, dtype=torch.float32)
    l_idx, t_idx, valid, pos_t, pre_t, out_t = masks_fit

    best_key = (-1e9, -1e9)
    best_params = None
    best_hp = None
    best_val_metrics = None

    for hp_i, (w_pre, w_out, use_mil) in enumerate(HP_GRID):
        w_in = p0[:192].view(8, 24).clone()
        b_in = p0[192:200].clone()
        w_out_p = p0[200:208].clone()
        b_out = p0[208].clone()
        w_mem = p0[209:273].view(8, 8).clone()

        if mode == "native_65":
            w_mem.requires_grad_(True)
            b_out.requires_grad_(True)
            opt_params = [w_mem, b_out]
        elif mode == "native_273":
            for t in (w_in, b_in, w_out_p, b_out, w_mem):
                t.requires_grad_(True)
            opt_params = [w_in, b_in, w_out_p, b_out, w_mem]
        else:
            raise ValueError(mode)

        opt = torch.optim.Adam(opt_params, lr=0.05)
        for _ in range(320):
            opt.zero_grad()
            sc = native_readout_torch(x_fit, m_fit, w_in, b_in, w_out_p, b_out, w_mem)
            reg = sum((t ** 2).sum() for t in opt_params)
            loss = balanced_window_loss(sc, l_idx, t_idx, valid, pos_t, pre_t, out_t, w_pre, w_out, use_mil) + 1e-4 * reg
            loss.backward()
            opt.step()
            with torch.no_grad():
                for t in opt_params:
                    t.clamp_(-5.0, 5.0)

        with torch.no_grad():
            sc_v = native_readout_torch(x_val, m_val, w_in, b_in, w_out_p, b_out, w_mem).cpu().numpy()
            b_cur = float(b_out.item())
            # Sweep b_out strictly inside native [-5, 5] clip bounds!
            db, val_m = select_best_shift_on_val(sc_v, ev_val, biome, -5.0 - b_cur, 5.0 - b_cur, n_pts=41)
            key = (val_m["solo_net"], val_m["first_open_late_hit_rate"])
            if key > best_key:
                best_key = key
                b_final = torch.clamp(b_out.detach() + db, -5.0, 5.0)
                best_params = tuple(t.detach().clone() for t in (w_in, b_in, w_out_p, b_final, w_mem))
                best_hp = dict(w_pre=w_pre, w_out=w_out, use_mil=use_mil, val_db=round(db, 4))
                best_val_metrics = val_m

    return best_params, best_hp, best_val_metrics


def eval_probe_locked(sc_cfm: np.ndarray, ev_cfm: np.ndarray, sc_gap: np.ndarray, ev_gap: np.ndarray,
                      biome_w4, biome_w3):
    """Evaluate locked probe scores on untouched CFM (480/600/720ms on W4 + 600ms on W3) & GAP (600ms on W4)."""
    fire_c = (sc_cfm > 0)[None]
    fire_g = (sc_gap > 0)[None]
    bat_w4 = eval_cooldown_battery(fire_c, ev_cfm, biome_w4, cooldowns_ms=(480, 600, 720))
    # Verify first_req_in_window_rate is 100% invariant across 480 / 600 / 720 ms cooldowns!
    assert bat_w4["480"]["first_req_in_window_rate"][0] == bat_w4["600"]["first_req_in_window_rate"][0] == bat_w4["720"]["first_req_in_window_rate"][0]
    bat_w3 = eval_cooldown_battery(fire_c, ev_cfm, biome_w3, cooldowns_ms=(600,))
    bat_gap = eval_cooldown_battery(fire_g, ev_gap, biome_w4, cooldowns_ms=(600,))
    return dict(
        cfm_W4_480=detailed_item(bat_w4["480"], 0),
        cfm_W4_600=detailed_item(bat_w4["600"], 0),
        cfm_W4_720=detailed_item(bat_w4["720"], 0),
        cfm_W3_600=detailed_item(bat_w3["600"], 0),
        gap_W4_600=detailed_item(bat_gap["600"], 0),
    )


def main():
    tic = time.perf_counter()
    reg = seed_registry_table((0, 1, 2))
    seats_9 = discover_nine_seats()
    base, _ = frozen()
    device = base.device

    biome_w4 = BIOMES["Flat-80"][4]
    biome_w3 = BIOMES["Flat-80"][3]

    out = {
        "seed_registry": reg,
        "probes": list(PROBES),
        "seats": {},
        "by_rep": {},
        "chime_counterfactual": {},
    }
    csv_rows = []

    with ThreadPoolExecutor(4) as pool:
        for rep in (0, 1, 2):
            rep_seats = [x for x in seats_9 if x[0] == rep]
            # Build FIT & VAL streams first (CFM & GAP only touched AFTER all selection for this rep is locked!)
            snd_fit, raw_fit, ev_fit = build_mode_sound(base, pool, seed(rep, KIND_FIT, 4, 256), biome_w4, "West", "clued", n_lives=8, rounds=100)
            snd_val, raw_val, ev_val = build_mode_sound(base, pool, seed(rep, KIND_VAL, 4, 256), biome_w4, "West", "clued", n_lives=8, rounds=100)

            win_spans, pre_np, out_np = build_offline_masks(ev_fit, biome_w4)
            l_idx, t_idx, valid = pack_win_indices(win_spans, device)
            pos_t = torch.as_tensor(~out_np, device=device)
            masks_fit = (l_idx, t_idx, valid, pos_t, torch.as_tensor(pre_np, device=device), torch.as_tensor(out_np, device=device))

            raw_fit_t = torch.as_tensor(raw_fit, device=device, dtype=torch.float32).clone()
            raw_val_t = torch.as_tensor(raw_val, device=device, dtype=torch.float32).clone()
            x_fit = snd_fit.latent.clone()
            x_val = snd_val.latent.clone()

            pops, _ = load(ROOT / f"r{rep}", 256)

            # Shared seat-independent linear probes: feat34 and x24 (fit ONCE per rep!)
            feat34_state, feat34_hp, feat34_val = fit_linear_probe(raw_fit_t, raw_val_t, masks_fit, ev_val, biome_w4)
            x24_state, x24_hp, x24_val = fit_linear_probe(x_fit, x_val, masks_fit, ev_val, biome_w4)

            # Fit per-seat probes strictly on FIT + select strictly on VAL
            locked_models = {}
            for _, arm, key, slot in rep_seats:
                seat_tag = f"r{rep}_{key}_s{slot}"
                g = pops[key].genes[slot - 1:slot].copy()
                _, m_fit_4 = gru_fwd(g, x_fit)
                _, m_val_4 = gru_fwd(g, x_val)
                m_fit = m_fit_4[0].clone()
                m_val = m_val_4[0].clone()
                mr_fit = compute_m_reset(g, x_fit).clone()
                mr_val = compute_m_reset(g, x_val).clone()

                mr_st, mr_hp, mr_val_m = fit_linear_probe(mr_fit, mr_val, masks_fit, ev_val, biome_w4)
                m8_st, m8_hp, m8_val_m = fit_linear_probe(m_fit, m_val, masks_fit, ev_val, biome_w4)
                xm_st, xm_hp, xm_val_m = fit_linear_probe(
                    torch.cat([x_fit, m_fit], dim=-1), torch.cat([x_val, m_val], dim=-1), masks_fit, ev_val, biome_w4
                )
                n65_p, n65_hp, n65_val_m = fit_native_probe(g, x_fit, m_fit, x_val, m_val, masks_fit, ev_val, biome_w4, mode="native_65")
                n273_p, n273_hp, n273_val_m = fit_native_probe(g, x_fit, m_fit, x_val, m_val, masks_fit, ev_val, biome_w4, mode="native_273")

                locked_models[seat_tag] = dict(
                    g=g, arm=arm, key=key, slot=slot,
                    feat34=(feat34_state, feat34_hp, feat34_val),
                    x24=(x24_state, x24_hp, x24_val),
                    m8_reset=(mr_st, mr_hp, mr_val_m),
                    m8=(m8_st, m8_hp, m8_val_m),
                    xm32=(xm_st, xm_hp, xm_val_m),
                    native_65=(n65_p, n65_hp, n65_val_m),
                    native_273=(n273_p, n273_hp, n273_val_m),
                )

            # NOW (and ONLY now!) load untouched CFM and GAP streams for final locked evaluation!
            snd_cfm, raw_cfm, ev_cfm = build_mode_sound(base, pool, seed(rep, KIND_CFM, 4, 256), biome_w4, "West", "clued", n_lives=8, rounds=100)
            raw_gap, ev_gap = build_mode_sound(base, pool, seed(rep, KIND_GAP, 4, 256), biome_w4, "West", "clued", n_lives=8, rounds=100, jitter=True)
            x_cfm = snd_cfm.latent
            x_gap = encode(base, raw_gap)
            raw_cfm_t = torch.as_tensor(raw_cfm, device=device, dtype=torch.float32)
            raw_gap_t = torch.as_tensor(raw_gap, device=device, dtype=torch.float32)

            rep_agg = {p: [] for p in ("parent",) + PROBES}

            for seat_tag, lm in locked_models.items():
                g = lm["g"]
                with torch.no_grad():
                    sc_p_cfm, m_cfm_4 = gru_fwd(g, x_cfm)
                    sc_p_gap, m_gap_4 = gru_fwd(g, x_gap)
                    m_cfm = m_cfm_4[0]
                    m_gap = m_gap_4[0]
                    mr_cfm = compute_m_reset(g, x_cfm)
                    mr_gap = compute_m_reset(g, x_gap)

                seat_res = {}
                # Parent baseline on exact same locked CFM & GAP streams
                seat_res["parent"] = eval_probe_locked(sc_p_cfm[0].cpu().numpy(), ev_cfm, sc_p_gap[0].cpu().numpy(), ev_gap, biome_w4, biome_w3)
                rep_agg["parent"].append(seat_res["parent"])

                # Linear probes
                lin_feats = dict(
                    feat34=(raw_cfm_t, raw_gap_t),
                    x24=(x_cfm, x_gap),
                    m8_reset=(mr_cfm, mr_gap),
                    m8=(m_cfm, m_gap),
                    xm32=(torch.cat([x_cfm, m_cfm], dim=-1), torch.cat([x_gap, m_gap], dim=-1)),
                )
                for pname, (fc, fg) in lin_feats.items():
                    (w_l, b_l, mu, sd), hp, val_m = lm[pname]
                    with torch.no_grad():
                        sc_c = (((fc - mu) / sd) @ w_l + b_l).cpu().numpy()
                        sc_g = (((fg - mu) / sd) @ w_l + b_l).cpu().numpy()
                    ev_locked = eval_probe_locked(sc_c, ev_cfm, sc_g, ev_gap, biome_w4, biome_w3)
                    ev_locked["hp"] = hp
                    ev_locked["val_W4_600"] = val_m
                    seat_res[pname] = ev_locked
                    rep_agg[pname].append(ev_locked)

                # Native probes
                for pname in ("native_65", "native_273"):
                    params, hp, val_m = lm[pname]
                    w_in, b_in, w_out, b_out, w_mem = params
                    with torch.no_grad():
                        sc_c = native_readout_torch(x_cfm, m_cfm, w_in, b_in, w_out, b_out, w_mem).cpu().numpy()
                        sc_g = native_readout_torch(x_gap, m_gap, w_in, b_in, w_out, b_out, w_mem).cpu().numpy()
                    ev_locked = eval_probe_locked(sc_c, ev_cfm, sc_g, ev_gap, biome_w4, biome_w3)
                    ev_locked["hp"] = hp
                    ev_locked["val_W4_600"] = val_m
                    # Record exact L2 parameter distance from parent!
                    p0 = torch.as_tensor(g[0], device=device)
                    g_new = p0.clone()
                    g_new[:192] = w_in.reshape(-1)
                    g_new[192:200] = b_in
                    g_new[200:208] = w_out
                    g_new[208] = b_out
                    g_new[209:273] = w_mem.reshape(-1)
                    ev_locked["l2_dist_from_parent"] = round(float(torch.linalg.norm(g_new - p0).item()), 4)
                    seat_res[pname] = ev_locked
                    rep_agg[pname].append(ev_locked)

                out["seats"][seat_tag] = seat_res

                # Per-round release-chime counterfactual audit (2 lives x up to 20 Late rounds = ~40 forked rounds!)
                cf0 = release_chime_counterfactual_life(base, g, seed(rep, KIND_CHIME_CF, 4, 256), 0, biome_w4, "West", rounds=100, max_late_targets=20)
                cf1 = release_chime_counterfactual_life(base, g, seed(rep, KIND_CHIME_CF, 4, 256), 1, biome_w4, "West", rounds=100, max_late_targets=20)
                max_pre_x = max(cf0["max_pre_x_diff"], cf1["max_pre_x_diff"])
                max_pre_m = max(cf0["max_pre_m_diff"], cf1["max_pre_m_diff"])
                max_pre_sc = max(cf0["max_pre_sc_diff"], cf1["max_pre_sc_diff"])
                assert max_pre_x <= 1e-5 and max_pre_m <= 1e-5 and max_pre_sc <= 1e-5
                diff_norm = 0.5 * ((cf0["late_m_norm"] - cf0["emp_m"]) + (cf1["late_m_norm"] - cf1["emp_m"]))       # (55, 8)
                diff_noch = 0.5 * ((cf0["late_m_nochime"] - cf0["emp_m"]) + (cf1["late_m_nochime"] - cf1["emp_m"])) # (55, 8)
                # Pre-release window: frames f=0..44 -> frame-end times 40ms..1800ms (strictly < 1840ms - 25ms jitter = 1815ms!)
                units_cf = []
                for u in range(8):
                    pk_all_norm = (int(np.argmax(np.abs(diff_norm[:, u]))) + 1) * 40
                    pk_all_noch = (int(np.argmax(np.abs(diff_noch[:, u]))) + 1) * 40
                    pk_pre_noch = (int(np.argmax(np.abs(diff_noch[:45, u]))) + 1) * 40
                    units_cf.append(dict(
                        unit=u,
                        pk_all_norm_ms=pk_all_norm,
                        pk_all_nochime_ms=pk_all_noch,
                        pk_pre_1800_ms=pk_pre_noch,
                        diff_024s=round(float(diff_noch[5, u]), 4),
                        diff_140s=round(float(diff_noch[34, u]), 4),
                        diff_176s=round(float(diff_noch[43, u]), 4),
                        diff_196s_norm=round(float(diff_norm[48, u]), 4),
                        diff_196s_nochime=round(float(diff_noch[48, u]), 4),
                    ))
                out["chime_counterfactual"][seat_tag] = dict(
                    n_late_forked=cf0["n_late_forked"] + cf1["n_late_forked"],
                    max_pre_x_diff=max_pre_x,
                    max_pre_m_diff=max_pre_m,
                    max_pre_sc_diff=max_pre_sc,
                    units=units_cf,
                )

                # Print crisp per-seat line across all probes on locked CFM W4 600ms
                line_parts = []
                for pn in ("parent",) + PROBES:
                    m6 = seat_res[pn]["cfm_W4_600"]
                    line_parts.append(
                        f"{pn}[net={m6['solo_net']:+.2f},al={m6['survival']},fR={m6['first_req_in_window_rate']*100:.0f}%,f1={m6['first_open_late_hit_rate']*100:.0f}%,1o={m6['exact_one_open_hit_rate']*100:.0f}%,opL={m6['opens_per_late']:.2f}]"
                    )
                    csv_rows.append(dict(
                        rep=rep, seat=seat_tag, probe=pn,
                        w4_600_net=m6["solo_net"], w4_600_surv=m6["survival"],
                        w4_600_late=m6["late_recall"], w4_600_fReq=m6["first_req_in_window_rate"],
                        w4_600_f1=m6["first_open_late_hit_rate"], w4_600_f12=m6["first_two_open_late_hit_rate"],
                        w4_600_ex1=m6["exact_one_open_hit_rate"], w4_600_opL=m6["opens_per_late"],
                        w4_600_false=m6["empty_false_open"], w4_600_3rd=m6["third_open_hit_share"],
                        w4_480_net=seat_res[pn]["cfm_W4_480"]["solo_net"], w4_480_late=seat_res[pn]["cfm_W4_480"]["late_recall"],
                        w4_720_net=seat_res[pn]["cfm_W4_720"]["solo_net"], w4_720_late=seat_res[pn]["cfm_W4_720"]["late_recall"],
                        gap_net=seat_res[pn]["gap_W4_600"]["solo_net"], gap_surv=seat_res[pn]["gap_W4_600"]["survival"],
                        gap_f1=seat_res[pn]["gap_W4_600"]["first_open_late_hit_rate"],
                        w3_600_net=seat_res[pn]["cfm_W3_600"]["solo_net"],
                    ))
                print(f"{seat_tag:16} | " + " | ".join(line_parts), flush=True)

            # Aggregate by rep
            rep_sum = {}
            for pn, items in rep_agg.items():
                rep_sum[pn] = dict(
                    mean_w4_600_net=round(float(np.mean([x["cfm_W4_600"]["solo_net"] for x in items])), 4),
                    mean_w4_600_surv=round(float(np.mean([x["cfm_W4_600"]["survival"] for x in items])), 2),
                    n_pos_w4_600=int(sum(x["cfm_W4_600"]["solo_net"] > 0 for x in items)),
                    mean_fReq=round(float(np.mean([x["cfm_W4_600"]["first_req_in_window_rate"] for x in items])), 4),
                    mean_f1=round(float(np.mean([x["cfm_W4_600"]["first_open_late_hit_rate"] for x in items])), 4),
                    mean_f12=round(float(np.mean([x["cfm_W4_600"]["first_two_open_late_hit_rate"] for x in items])), 4),
                    mean_ex1=round(float(np.mean([x["cfm_W4_600"]["exact_one_open_hit_rate"] for x in items])), 4),
                    mean_opL=round(float(np.mean([x["cfm_W4_600"]["opens_per_late"] for x in items])), 3),
                    mean_false=round(float(np.mean([x["cfm_W4_600"]["empty_false_open"] for x in items])), 4),
                    mean_w4_480_net=round(float(np.mean([x["cfm_W4_480"]["solo_net"] for x in items])), 4),
                    mean_w4_720_net=round(float(np.mean([x["cfm_W4_720"]["solo_net"] for x in items])), 4),
                    mean_gap_net=round(float(np.mean([x["gap_W4_600"]["solo_net"] for x in items])), 4),
                )
            out["by_rep"][str(rep)] = rep_sum

    out["seconds"] = round(time.perf_counter() - tic, 2)
    atomic_text(ROOT / "diagA_probes.json", out)
    csv_path = ROOT / "diagA_probes.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(csv_rows)
    print(f"\nDONE Part 1 Frozen Readout Probes in {out['seconds']}s -> {ROOT / 'diagA_probes.json'}", flush=True)


if __name__ == "__main__":
    main()
