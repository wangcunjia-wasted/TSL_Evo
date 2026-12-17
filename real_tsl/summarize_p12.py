"""Extract detailed Path 1 (2x2, gain CF, mode diag, same-head 5C) and Path 2 (band selection) tables."""
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent / "runs" / "phase0_v1_audit"
p1 = json.loads((BASE / "path1_2x2_diag_audit.json").read_text(encoding="utf-8"))
p2 = json.loads((BASE / "path2_band_selection_audit.json").read_text(encoding="utf-8"))

print("=== PATH 1: DEMAND 10-LOO 60s PER-SOURCE (pre15_eq, vis_eq, 5C_eq_pre15, gain0.5x CF) ===")
for r in p1["demand_10fold_loo_60s"]["per_source"]:
    pe = r["cells"]["pre15_eq"]
    re = r["cells"]["raw_eq"]
    ve = r["cells"]["vis_eq"]
    fc = r["fivec_eq_pre15"]
    # Gain 0.5x flip & dnet across 3 seeds
    rg_fl = np.mean([x["gain05_long_flip"] for x in re["per_seed"]])
    rg_dn = np.mean([x["gain05_long_dnet"] for x in re["per_seed"]])
    pg_fl = np.mean([x["gain05_long_flip"] for x in pe["per_seed"]])
    pg_dn = np.mean([x["gain05_long_dnet"] for x in pe["per_seed"]])
    # Start/stop recall for pre15_eq long vs raw_adv long
    ra_sr = [x["long_start_recall"] for x in r["cells"]["raw_adv"]["per_seed"] if x["long_start_recall"] is not None]
    pe_sr = [x["long_start_recall"] for x in pe["per_seed"] if x["long_start_recall"] is not None]
    pe_st = [x["long_stop_recall"] for x in pe["per_seed"] if x["long_stop_recall"] is not None]
    print(
        f"  {r['source']:16s} | pre15_eq sh={pe['short']['net']:+6.1f} lg={pe['long']['net']:+6.1f} dLS={pe['dLS']:+6.1f} str={pe['dL_strip']:+5.1f} "
        f"| vis_eq sh={ve['short']['net']:+6.1f} lg={ve['long']['net']:+6.1f} dLS={ve['dLS']:+6.1f} str={ve['dL_strip']:+5.1f} "
        f"| 5C off={fc['off_native']['net']:+6.1f} on={fc['on_native_unpaid']['net']:+6.1f} paid={fc['on_native_paid']['net']:+6.1f} "
        f"shOn={fc['d_sameHead_onTrained_onMinusOff']:+5.1f} shOff={fc['d_sameHead_offTrained_onMinusOff']:+5.1f} "
        f"| g05 raw_fl={rg_fl:.3f}({rg_dn:+.1f}) pre15_fl={pg_fl:.3f}({pg_dn:+.1f}) "
        f"| stRec:{np.mean(ra_sr) if ra_sr else -1:.2f}->{np.mean(pe_sr) if pe_sr else -1:.2f}"
    )

print("\n=== PATH 1: GAIN 0.5x COUNTERFACTUAL SUMMARY (DEMAND 10-LOO 60s) ===")
for cname in ("raw_eq", "pre15_eq"):
    sfl = [np.mean([x["gain05_short_flip"] for x in r["cells"][cname]["per_seed"]]) for r in p1["demand_10fold_loo_60s"]["per_source"]]
    lfl = [np.mean([x["gain05_long_flip"] for x in r["cells"][cname]["per_seed"]]) for r in p1["demand_10fold_loo_60s"]["per_source"]]
    sdn = [np.mean([x["gain05_short_dnet"] for x in r["cells"][cname]["per_seed"]]) for r in p1["demand_10fold_loo_60s"]["per_source"]]
    ldn = [np.mean([x["gain05_long_dnet"] for x in r["cells"][cname]["per_seed"]]) for r in p1["demand_10fold_loo_60s"]["per_source"]]
    print(f"  {cname:10s}: short flip={np.mean(sfl):.4f} (dnet={np.mean(sdn):+.2f}, max|dnet|={np.max(np.abs(sdn)):.2f}) | "
          f"long flip={np.mean(lfl):.4f} (dnet={np.mean(ldn):+.2f}, max|dnet|={np.max(np.abs(ldn)):.2f})")

print("\n=== PATH 1: MODE START/STOP RECALL SUMMARY (DEMAND 10-LOO 60s) ===")
for cname in ("raw_adv", "raw_eq", "pre15_adv", "pre15_eq", "vis_adv", "vis_eq"):
    srs, sts = [], []
    for r in p1["demand_10fold_loo_60s"]["per_source"]:
        for x in r["cells"][cname]["per_seed"]:
            if x["long_start_recall"] is not None:
                srs.append(x["long_start_recall"])
            if x["long_stop_recall"] is not None:
                sts.append(x["long_stop_recall"])
    print(f"  {cname:10s}: long_start_recall={np.mean(srs):.4f}, long_stop_recall={np.mean(sts) if sts else -1:.4f}")

print("\n=== PATH 2: PER-SOURCE B8_raw_linear & B8_train_equalized ===")
for key in ("B8_raw_linear", "B8_train_equalized", "B4_train_equalized"):
    print(f"--- {key} ---")
    for dom in ("music_dev_60s", "demand_10_loo_60s"):
        print(f"  [{dom}]")
        for r in p2["results"][key][dom]["per_source"]:
            a = r["active"]
            print(f"    {r['source']:16s} dMSE={r['mse_gain_pct']:+5.1f}% | on={a['5c_on']['share']:.4f} off={a['5c_off']['share']:.4f} pers={a['persist_cur']['share']:.4f} fix={a['train_fixed']['share']:.4f} "
                  f"| d(on-off)={a['delta_share_on_minus_off']:+.4f} d(on-pers)={a['delta_share_on_minus_persist']:+.4f} top1:{a['5c_off']['top1_acc']:.3f}->{a['5c_on']['top1_acc']:.3f}")
