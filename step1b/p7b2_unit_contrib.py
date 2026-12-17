"""Read-only per-unit temporal contribution audit on all 9 g=256 W4 Late seats (GPT §48.3 #3).

Decomposes Chrono-GRU8's pre-tanh head activation y_j(t) = y_direct_j(t) + sum_k W_mk * h_k(t)
and computes each hidden unit k's (k=0..7) runtime z_k median, post-900Hz trajectory h_k(t),
and exact ablation effect (zeroing direct x-path vs zeroing each recurrent unit k) on:
  - score(t) at 0.24s, 0.80s, 1.40s after 900 Hz onset;
  - W4 first_open_late_hit_rate, late_recall, opens_per_late, solo_net on confirm stream seed(rep,21,4,256).
"""
from concurrent.futures import ThreadPoolExecutor
import json
import time
import numpy as np
import torch

from p4_gru import forward as gru_fwd
from p6b_evolve import frozen, load, atomic_text
from p7b2_world import BIOMES, seed
from p7b2_evolve import ROOT
from p7b2_exams import build_mode_sound
from p7b2_step1_scan import discover_nine_seats, eval_regime_with_order, summarize_rows, row_dict
from pilot4 import w


@torch.inference_mode()
def decompose_seat(g_row: np.ndarray, latent: torch.Tensor, ev_onsets: np.ndarray, outcomes: np.ndarray):
    """Return exact score(t), direct-only score(t), recurrent-only score(t), per-unit h_k(t) & z_k, and unit-ablated scores."""
    p = torch.as_tensor(g_row, device=latent.device, dtype=torch.float32)  # (1, 1089)
    L, T, _ = latent.shape
    sc_full, m = gru_fwd(g_row, latent)  # sc_full: (1, L, T), m: (1, L, T, 8)
    x = latent  # (L, T, 24)
    w_in = p[0, :192].view(8, 24)
    b_in = p[0, 192:200]
    w_out = p[0, 200:208]
    b_out = p[0, 208]
    w_mem = p[0, 209:273].view(8, 8)

    y_direct = x @ w_in.T + b_in               # (L, T, 8)
    y_mem = m[0] @ w_mem.T                     # (L, T, 8)
    sc_direct = (y_direct.tanh() * w_out).sum(-1) + b_out
    sc_mem_only = ((b_in + y_mem).tanh() * w_out).sum(-1) + b_out

    # Exact runtime z_t gates using PyTorch GRU weights (matching p4_gru.py layout)
    w_ih = p[0, 273:849].view(24, 24)
    w_hh = p[0, 849:1041].view(24, 8)
    b_ih = p[0, 1041:1065]
    b_hh = p[0, 1065:]
    # z gate is indices [8:16] of the 24-dim pre-activation!
    m_prev = torch.cat([torch.zeros_like(m[0, :, :1, :]), m[0, :, :-1, :]], dim=1)
    z_pre = (x @ w_ih[8:16].T + b_ih[8:16]) + (m_prev @ w_hh[8:16].T + b_hh[8:16])
    z_val = torch.sigmoid(z_pre)  # (L, T, 8)
    z_med = np.median(z_val.reshape(-1, 8).cpu().numpy(), axis=0)

    # Exact per-unit leave-one-out ablation scores (zeroing unit k in m[0])
    sc_no_direct = ((b_in + y_mem).tanh() * w_out).sum(-1) + b_out  # zeroing x@w_in
    sc_abl_units = []
    for k in range(8):
        m_abl = m[0].clone()
        m_abl[:, :, k] = 0.0
        y_abl = y_direct + m_abl @ w_mem.T
        sc_abl_units.append(((y_abl.tanh() * w_out).sum(-1) + b_out).cpu().numpy())

    # Collect post-900Hz trajectories (lags 0..50 frames = 0.00s..2.00s) on Late vs Empty trials
    sc_np = sc_full[0].cpu().numpy()
    scd_np = sc_direct.cpu().numpy()
    scm_np = sc_mem_only.cpu().numpy()
    m_np = m[0].cpu().numpy()  # (L, T, 8)
    # First-order linearized contribution of each unit k to score(t):
    # dy_j/dm_k = w_mem[j, k], dscore/dy_j = w_out[j] * (1 - tanh(y_j)^2)
    y_tot = y_direct + y_mem
    ds_dy = w_out * (1.0 - torch.tanh(y_tot) ** 2)  # (L, T, 8)
    # dscore/dm_k = sum_j ds_dy[j] * w_mem[j, k]
    ds_dm = ds_dy @ w_mem  # (L, T, 8)
    contrib_k = (ds_dm * m[0]).cpu().numpy()  # (L, T, 8)

    late_sc, late_scd, late_scm, late_m, late_ck = [], [], [], [], []
    emp_sc, emp_m = [], []
    for l in range(L):
        for j in range(outcomes.shape[1]):
            st = j * 160 + int(ev_onsets[l, j])
            if st + 50 <= T:
                if outcomes[l, j] == 1:
                    late_sc.append(sc_np[l, st:st + 50])
                    late_scd.append(scd_np[l, st:st + 50])
                    late_scm.append(scm_np[l, st:st + 50])
                    late_m.append(m_np[l, st:st + 50])
                    late_ck.append(contrib_k[l, st:st + 50])
                elif outcomes[l, j] == 2:
                    emp_sc.append(sc_np[l, st:st + 50])
                    emp_m.append(m_np[l, st:st + 50])

    return dict(
        z_med=z_med,
        late_sc=np.mean(late_sc, axis=0),
        late_scd=np.mean(late_scd, axis=0),
        late_scm=np.mean(late_scm, axis=0),
        emp_sc=np.mean(emp_sc, axis=0),
        late_m_diff=np.mean(late_m, axis=0) - np.mean(emp_m, axis=0),  # (50, 8): Late - Empty hidden response!
        late_ck=np.mean(late_ck, axis=0),                              # (50, 8): approx score contrib
        sc_no_direct=sc_no_direct.cpu().numpy(),
        sc_abl_units=sc_abl_units,
    )


def main():
    tic = time.perf_counter()
    seats_9 = discover_nine_seats()
    base, _ = frozen()
    out = {"seats": {}}

    with ThreadPoolExecutor(4) as pool:
        for rep in (0, 1, 2):
            rep_seats = [x for x in seats_9 if x[0] == rep]
            biome_w4 = BIOMES["Flat-80"][4]
            snd_cfm, _, _ = build_mode_sound(base, pool, seed(rep, 21, 4, 256), biome_w4, "West", "clued", n_lives=8, rounds=100)
            pops, _ = load(ROOT / f"r{rep}", 256)

            for _, arm, key, slot in rep_seats:
                g = pops[key].genes[slot - 1:slot]
                d = decompose_seat(g, snd_cfm.latent, snd_cfm.onsets, snd_cfm.outcomes)

                # Evaluate W4 settlement for full, no-direct-x, and each single-unit ablation
                # Stack: [full, no_direct, abl_u0..abl_u7] -> (10, L, T)
                sc_full = gru_fwd(g, snd_cfm.latent)[0][0].cpu().numpy()
                all_req = np.stack([sc_full > 0, d["sc_no_direct"] > 0] + [u > 0 for u in d["sc_abl_units"]], axis=0)
                rows = eval_regime_with_order(
                    all_req, snd_cfm.outcomes, snd_cfm.releases,
                    240 * w.MS, 540 * w.MS, 20000, 160, w.HOP, w.READY,
                )
                summ = summarize_rows(rows, snd_cfm.outcomes)

                # Peak timing of |Late - Empty| for each of the 8 GRU units!
                units_info = []
                for k in range(8):
                    curve = d["late_m_diff"][:, k]
                    pk_f = int(np.argmax(np.abs(curve)))
                    pk_ms = pk_f * 40
                    ck = d["late_ck"][:, k]
                    units_info.append(dict(
                        unit=k,
                        z_med=round(float(d["z_med"][k]), 4),
                        peak_lag_ms=pk_ms,
                        diff_024s=round(float(curve[6]), 4),
                        diff_060s=round(float(curve[15]), 4),
                        diff_140s=round(float(curve[35]), 4),
                        contrib_024s=round(float(ck[6]), 4),
                        contrib_060s=round(float(ck[15]), 4),
                        contrib_140s=round(float(ck[35]), 4),
                        ablate_W4=row_dict(summ, 2 + k),
                    ))

                seat_tag = f"r{rep}_{key}_s{slot}"
                out["seats"][seat_tag] = dict(
                    full_W4=row_dict(summ, 0),
                    no_direct_x_W4=row_dict(summ, 1),
                    score_curve_late={f"{f*0.04:.2f}s": round(float(d["late_sc"][f]), 4) for f in (0, 6, 10, 15, 20, 25, 30, 35, 38, 45)},
                    direct_only_late={f"{f*0.04:.2f}s": round(float(d["late_scd"][f]), 4) for f in (0, 6, 10, 15, 20, 25, 30, 35, 38, 45)},
                    mem_only_late={f"{f*0.04:.2f}s": round(float(d["late_scm"][f]), 4) for f in (0, 6, 10, 15, 20, 25, 30, 35, 38, 45)},
                    units=units_info,
                )
                print(
                    f"{seat_tag:16} full[net={summ['solo_net'][0]:+.3f},L={summ['late_recall'][0]*100:.1f}%,f1={summ['first_open_late_hit_rate'][0]*100:.1f}%,opL={summ['opens_per_late'][0]:.2f}] | "
                    f"no_dirX[net={summ['solo_net'][1]:+.3f},L={summ['late_recall'][1]*100:.1f}%,f1={summ['first_open_late_hit_rate'][1]*100:.1f}%,opL={summ['opens_per_late'][1]:.2f}] | "
                    f"dir@0.24s={d['late_scd'][6]:+.3f} mem@0.24s={d['late_scm'][6]:+.3f} mem@1.40s={d['late_scm'][35]:+.3f}",
                    flush=True,
                )
                # Print top 3 units by |contrib_024s| or |contrib_140s|
                for u in sorted(units_info, key=lambda x: -(abs(x["contrib_024s"]) + abs(x["contrib_140s"])))[:4]:
                    ab = u["ablate_W4"]
                    print(
                        f"    u{u['unit']}(z={u['z_med']:.3f},pk={u['peak_lag_ms']:4d}ms) "
                        f"c(0.24/0.60/1.40)=({u['contrib_024s']:+.3f}/{u['contrib_060s']:+.3f}/{u['contrib_140s']:+.3f}) | "
                        f"abl->W4={ab['solo_net']:+.3f},L={ab['late_recall']*100:.1f}%,f1={ab['first_open_late_hit_rate']*100:.1f}%,opL={ab['opens_per_late']:.2f}",
                        flush=True,
                    )

    out["seconds"] = round(time.perf_counter() - tic, 2)
    atomic_text(ROOT / "unit_contrib.json", out)
    print(f"Saved -> {ROOT / 'unit_contrib.json'} ({out['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
