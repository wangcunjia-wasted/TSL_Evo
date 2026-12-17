"""Extract all exact per-source & per-seed tables from Phase 0 v1 JSON audits for Section 62."""
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent / "runs" / "phase0_v1_audit"
t1 = json.loads((BASE / "table1_world_audit.json").read_text(encoding="utf-8"))
t23 = json.loads((BASE / "tables23_audit.json").read_text(encoding="utf-8"))
w1 = json.loads((BASE / "wiring_v1_audit.json").read_text(encoding="utf-8"))

print("=== CODE DIGESTS ===")
print("wiring:", w1["code_sha256_prefix"])
print("table1:", t1["code_sha256_prefix"])
print("t23   :", t23["code_sha256_prefix"])
print("consistency:", t1["consistency_with_wiring_v1"])
print("nontrivial_dp:", t1["nontrivial_dp_verification"])

print("\n=== GAIN SENSITIVITY (0.5x vs 1.0x) ===")
for r in t1["gain_sensitivity_0.5x_vs_1.0x"]:
    a, b = r["v0_orig"], r["v1b_ema_quiet"]
    print(f"  {r['source']:16s} | v0: 1x={a['mean_sup_1x']:.3f} 0.5x={a['mean_sup_0.5x']:.3f} d={a['sup_diff_0.5x_minus_1x']:+.3f} flr={a['floor_rate_1x']:.2f}/{a['floor_rate_0.5x']:.2f} "
          f"| v1b: 1x={b['mean_sup_1x']:.3f} 0.5x={b['mean_sup_0.5x']:.3f} d={b['sup_diff_0.5x_minus_1x']:+.3f} flr={b['floor_rate_1x']:.2f}/{b['floor_rate_0.5x']:.2f} q={b['quiet_le_1e-7_1x']:.2f}/{b['quiet_le_1e-7_0.5x']:.2f} g={b['mean_gate_quiet_1x']:.3f}/{b['mean_gate_quiet_0.5x']:.3f}")

print("\n=== TABLE 1: W20 v1c PER-SOURCE (60s + FULL ENDURANCE) ===")
w20_v1c = t1["ladder_by_warmup"]["W20"]["v1c_final_price"]
print("Music dev 60s (c_run =", w20_v1c["music_config"]["c_run"], "bk =", w20_v1c["music_breakeven_active_frames"], "):")
for r, rf in zip(w20_v1c["music_dev_60s_per_source"], w20_v1c["music_dev_full_endurance_per_source"]):
    print(f"  {r['source']:10s} 60s: rest={r['always_rest']['net']:+6.2f} on={r['always_on']['net']:+6.2f}(u={r['always_on']['full_unclipped_net']:+6.1f}) loud={r['current_loudness_raw']['net']:+6.2f} dp={r['approx_dp_ref']['net']:+6.2f} "
          f"| full({rf['frames']*0.04:.0f}s): rest={rf['always_rest']['net']:+6.1f}({rf['always_rest']['alive_sec']:.0f}s) on={rf['always_on']['net']:+6.1f}({rf['always_on']['alive_sec']:.0f}s,u={rf['always_on']['full_unclipped_net']:+6.1f}) dp={rf['approx_dp_ref']['net']:+6.1f}")

print("DEMAND 10 src 60s + 300s endurance:")
for r, rf in zip(w20_v1c["demand_10src_60s_per_source"], w20_v1c["demand_10src_300s_endurance_per_source"]):
    fp = w20_v1c["demand_loo_fold_prices"][r["source"]]
    print(f"  {r['source']:16s} c={fp['c_run']:.3f}(bk={fp['breakeven_active_frames']:2d}) 60s: rest={r['always_rest']['net']:+6.2f} on={r['always_on']['net']:+6.2f}(u={r['always_on']['full_unclipped_net']:+6.1f}) loud={r['current_loudness_raw']['net']:+6.2f} dp={r['approx_dp_ref']['net']:+6.2f} flr={r['floor_trigger_rate']:.3f} gq={r['mean_gate_quiet']:.3f} "
          f"| 300s: rest={rf['always_rest']['net']:+5.1f}({rf['always_rest']['alive_sec']:.0f}s,u={rf['always_rest']['full_unclipped_net']:+5.1f}) on={rf['always_on']['net']:+6.1f}({rf['always_on']['alive_sec']:.0f}s,u={rf['always_on']['full_unclipped_net']:+6.1f}) dp={rf['approx_dp_ref']['net']:+6.1f}")

print("\n=== TABLE 2 & TABLE 3: W20 MUSIC DEV 60s PER-SOURCE & PER-SEED ===")
m20 = t23["by_warmup"]["W20"]["music_dev"]
for r in m20["per_source_60s"]:
    di = r["decision_info_5c"]
    op = r["fivec_ops"]
    sd_str = " ".join([f"s{x['seed']}:{x['delta_L_minus_S']:+.1f}/{x['delta_5c_unpaid']:+.1f}" for x in r["per_seed_source_mean"]])
    print(f"  {r['source']:10s} sh10={r['short_10f']['net']:+6.2f} long={r['long_raw']['net']:+6.2f} dLS={r['delta_long_minus_short']:+6.2f}(ex5={r['delta_long_minus_short_excl5s']:+5.2f}) strip={r['delta_long_minus_stripped']:+6.2f} vis_dLS={r['delta_vis_long_minus_short']:+6.2f} "
          f"| 5C off={r['fivec_off']['net']:+6.2f} on={r['fivec_on_unpaid']['net']:+6.2f} paid={r['fivec_on_paid']['net']:+6.2f} dMSE={op['mse_gain_pct']:+5.1f}% W={op['writes']:.0f} PF={op['preview_fits']:.0f} R2={di['off']['probe_1.64s_r2']:+.3f}->{di['on']['probe_1.64s_r2']:+.3f} r={di['off']['probe_1.64s_pearson_r']:+.3f}->{di['on']['probe_1.64s_pearson_r']:+.3f} | {sd_str}")
print("  [Music dev mean all 5]:", m20["summary_dev_60s"]["delta_long_minus_short"], "excl12:", m20["summary_dev_60s_excl12"]["delta_long_minus_short"],
      "5C d_unpaid all/excl12:", m20["summary_dev_60s"]["delta_5c_unpaid_minus_off"], "/", m20["summary_dev_60s_excl12"]["delta_5c_unpaid_minus_off"])
print("  [Music dev full endurance]:", {k: m20["summary_dev_full_endurance"][k]["net"] for k in ("always_rest", "always_on", "short_10f", "long_raw", "fivec_off", "fivec_on_unpaid", "fivec_on_paid", "approx_dp_ref")})

print("\n=== TABLE 2 & TABLE 3: W20 DEMAND 10-FOLD LOO 60s PER-SOURCE & PER-SEED ===")
d20 = t23["by_warmup"]["W20"]["demand_10fold_loo"]
for r in d20["per_source_60s"]:
    di = r["decision_info_5c"]
    op = r["fivec_ops"]
    sd_str = " ".join([f"s{x['seed']}:{x['delta_L_minus_S']:+.1f}/{x['delta_5c_unpaid']:+.1f}" for x in r["per_seed_source_mean"]])
    print(f"  {r['source']:16s} sh10={r['short_10f']['net']:+7.2f} long={r['long_raw']['net']:+7.2f} dLS={r['delta_long_minus_short']:+7.2f}(ex5={r['delta_long_minus_short_excl5s']:+6.2f}) strip={r['delta_long_minus_stripped']:+6.2f} vis_dLS={r['delta_vis_long_minus_short']:+6.2f} "
          f"| 5C off={r['fivec_off']['net']:+7.2f} on={r['fivec_on_unpaid']['net']:+7.2f} paid={r['fivec_on_paid']['net']:+7.2f} dMSE={op['mse_gain_pct']:+5.1f}% W={op['writes']:.1f} PF={op['preview_fits']:.1f} bkFee={r['breakeven_fee_per_op']:+.4f} R2={di['off']['probe_1.64s_r2']:+.2f}->{di['on']['probe_1.64s_r2']:+.2f} r={di['off']['probe_1.64s_pearson_r']:+.3f}->{di['on']['probe_1.64s_pearson_r']:+.3f} | {sd_str}")

print("\n=== W20 DEMAND 300s ENDURANCE SUMMARY ===")
e300 = d20["summary_300s_endurance"]
for k in ("always_rest", "always_on", "current_loudness_raw", "short_10f", "long_raw", "fivec_off", "fivec_on_unpaid", "fivec_on_paid", "approx_dp_ref"):
    v = e300[k]
    print(f"  {k:22s}: net={v['net']:+7.2f} alive={v['alive']:.2f} alive_sec={v['alive_sec']:5.1f}s surv={v['surv_frac']:.3f} full_unclip={v['full_unclipped_net']:+8.2f}")

print("\n=== W10 / W30 TABLE 1 LADDER SUMMARY ===")
for wk in ("W10", "W30"):
    for col in ("v0_orig", "v1a_ema_only", "v1b_ema_quiet", "v1c_final_price"):
        c = t1["ladder_by_warmup"][wk][col]
        dm = c["music_dev_60s_mean"]
        df = c["demand_10src_60s_mean"]
        print(f"  [{wk} {col:15s}] M(c={c['music_config']['c_run']:.3f}): rest={dm['always_rest']['net']:+6.2f} on={dm['always_on']['net']:+6.2f} loud={dm['current_loudness_raw']['net']:+6.2f} dp={dm['approx_dp_ref']['net']:+6.2f} | "
              f"D10: rest={df['always_rest']['net']:+6.2f} on={df['always_on']['net']:+6.2f} loud={df['current_loudness_raw']['net']:+6.2f} dp={df['approx_dp_ref']['net']:+6.2f}")
