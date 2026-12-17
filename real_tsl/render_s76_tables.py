"""Auto-generate and cross-verify all Section 76 Markdown tables directly from s75_blind_selector_audit.json."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
V1 = ROOT / "runs" / "phase0_v1_audit"
AUDIT_PATH = V1 / "s75_blind_selector_audit.json"
MANIFEST_PATH = ROOT / "data" / "s75_blind_source_manifest.json"
MLP_SEEDS = (2026, 2027, 2028, 2029, 2030)


def verify_blind_audit(d: dict) -> None:
    for dom_key, blk in d["results"].items():
        combos = blk["per_combo"]
        sm = blk["summary"]
        for pname, pblk in sm.items():
            for wn in ("primary_0_2s", "full_target", "full_life"):
                if pname == "MLP8_Risk2x_5seed_mean":
                    gs = [float(np.mean([c["policies"][f"MLP8_Risk2x_s{s}"]["windows"][wn]["G_seen"] for s in MLP_SEEDS])) for c in combos]
                    gu = [float(np.mean([c["policies"][f"MLP8_Risk2x_s{s}"]["windows"][wn]["G_unseen"] for s in MLP_SEEDS])) for c in combos]
                else:
                    gs = [c["policies"][pname]["windows"][wn]["G_seen"] for c in combos]
                    gu = [c["policies"][pname]["windows"][wn]["G_unseen"] for c in combos]
                w = pblk["windows"][wn]
                assert abs(w["G_seen"] - float(np.mean(gs))) < 2e-5
                assert abs(w["G_unseen"] - float(np.mean(gu))) < 2e-5
                assert abs((w["G_seen"] - w["G_unseen"]) - w["DiD"]) < 2e-5
    print("[CHECK PASSED] All Section 76 blind tables match per-combo records & algebraic identities (<2e-5).")


def main() -> None:
    d = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    verify_blind_audit(d)

    print("\n=== SOURCES VERIFICATION ===")
    print("Music orig_sr min/max:", min(e["orig_sample_rate"] for e in man["music_sources"]), max(e["orig_sample_rate"] for e in man["music_sources"]))
    print("Env   orig_sr min/max:", min(e["orig_sample_rate"] for e in man["env_sources"]), max(e["orig_sample_rate"] for e in man["env_sources"]))

    for dom_key in ("env_blind_4combos", "music_blind_4combos"):
        blk = d["results"][dom_key]
        sm = blk["summary"]
        print(f"\n==================== {dom_key} ({blk['direction']}, N={blk['n_disjoint_combos']} disjoint 4-tuples) ====================")

        print("\n--- Q1: SAME-CANDIDATE, SAME-COUNT TIMING INCREMENT (full_target primary + 3 sub-windows) ---")
        print("| 策略 | `full_target` 参与组数 | 可比帧数 | 逐组正/零/负 | 合计择时增量 | 去最大组后增量 | 逐组明细 | `p02` / `mid` / `steady` 合计增量 |")
        print("|---|---:|---:|---:|---:|---:|---|---:|")
        for pname in ("W10_snaps", "W10_plus_saved", "Lin15_Neutral_tau0", "Lin15_Risk2x_tau0", "MLP8_Risk2x_5seed_mean"):
            ft = sm[pname]["timing"]["full_target"]
            p02 = sm[pname]["timing"]["primary_0_2s"]["total_timing_inc"]
            mid = sm[pname]["timing"]["mid_2_5s"]["total_timing_inc"]
            st = sm[pname]["timing"]["steady_5_20s"]["total_timing_inc"]
            print(
                f"| `{pname}` | `{ft['participating_combos']}/{ft['total_combos']}` | `{ft['comparable_frames']:.0f}` | "
                f"`{ft['pos_zero_neg']}` | `{ft['total_timing_inc']:+.4f}` | `{ft['leave_max_out_total_inc']:+.4f}` | "
                f"`{ft['per_combo_inc']}` | `{p02:+.3f} / {mid:+.3f} / {st:+.3f}` |"
            )

        print("\n--- Q2: GAIN & MISUSE COST vs W10_plus_saved (B=15s) ---")
        print("| 策略 | 头2秒 `G_seen`（胜/平/负） | 相对 `W10+saved` 增量（胜/平/负；去最大） | 头2秒 `G_unseen` / `DiD` | 头2秒总误用亏损（每调用帧） | 整个目标段 `G_seen`（相对`W10+`） | 全程 `G_seen` / `G_unseen`（全程总亏损） |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for pname in ("W10_snaps", "W10_plus_saved", "Lin15_Neutral_tau0", "Lin15_Risk2x_tau0", "MLP8_Risk2x_5seed_mean"):
            p02 = sm[pname]["windows"]["primary_0_2s"]
            ft = sm[pname]["windows"]["full_target"]
            lf = sm[pname]["windows"]["full_life"]
            print(
                f"| `{pname}` | `{p02['G_seen']:+.5f}` ({p02['G_seen_wtl']}) | "
                f"`{p02['delta_vs_W10plus']:+.5f}` ({p02['delta_vs_W10plus_wtl']}; lmo `{p02['delta_vs_W10plus_lmo']:+.5f}`) | "
                f"`{p02['G_unseen']:+.5f}` / `{p02['DiD']:+.5f}` | "
                f"`-{p02['tot_misuse_loss_both']:.3f}` (`{p02['misuse_loss_per_invoked_frame']:.5f}` on `{p02['tot_invoked_frames_both']:.0f}f`) | "
                f"`{ft['G_seen']:+.5f}` (`{ft['delta_vs_W10plus']:+.5f}`) | "
                f"`{lf['G_seen']:+.5f}` / `{lf['G_unseen']:+.5f}` (`-{lf['tot_misuse_loss_both']:.2f}`) |"
            )

        print("\n--- 5 INDIVIDUAL MLP8 SEEDS (2026..2030) ---")
        print("| 种子 | 头2秒 `G_seen` | 相对 `W10+saved` | 头2秒总误用亏损（调用帧） | 整个目标段 `G_seen` | 全程 `G_seen` | `full_target` 择时增量（正/零/负） |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for sd in MLP_SEEDS:
            sn = f"MLP8_Risk2x_s{sd}"
            p02 = sm[sn]["windows"]["primary_0_2s"]
            ft = sm[sn]["windows"]["full_target"]
            lf = sm[sn]["windows"]["full_life"]
            tm = sm[sn]["timing"]["full_target"]
            print(
                f"| `{sd}` | `{p02['G_seen']:+.5f}` | `{p02['delta_vs_W10plus']:+.5f}` ({p02['delta_vs_W10plus_wtl']}) | "
                f"`-{p02['tot_misuse_loss_both']:.3f}` (`{p02['tot_invoked_frames_both']:.0f}f`) | "
                f"`{ft['G_seen']:+.5f}` | `{lf['G_seen']:+.5f}` | `{tm['total_timing_inc']:+.4f}` ({tm['pos_zero_neg']}) |"
            )

        print("\n--- PER-COMBO BREAKDOWN (W10+saved vs MLP8 5-seed mean vs Lin15_Risk2x) ---")
        for c in blk["per_combo"]:
            w_p = c["policies"]["W10_plus_saved"]["windows"]["primary_0_2s"]
            l_p = c["policies"]["Lin15_Risk2x_tau0"]["windows"]["primary_0_2s"]
            m_gs = float(np.mean([c["policies"][f"MLP8_Risk2x_s{s}"]["windows"]["primary_0_2s"]["G_seen"] for s in MLP_SEEDS]))
            m_loss = float(np.mean([c["policies"][f"MLP8_Risk2x_s{s}"]["windows"]["primary_0_2s"]["misuse_loss_both"] for s in MLP_SEEDS]))
            m_tm = float(np.mean([c["policies"][f"MLP8_Risk2x_s{s}"]["timing"]["full_target"]["timing_inc"] for s in MLP_SEEDS]))
            w_tm = c["policies"]["W10_plus_saved"]["timing"]["full_target"]["timing_inc"]
            l_tm = c["policies"]["Lin15_Risk2x_tau0"]["timing"]["full_target"]["timing_inc"]
            print(
                f"  {c['combo_id']} (A={c['A']}, C={c['C']}, P={c['P']}, B={c['B']}): "
                f"p02 Gs W10+={w_p['G_seen']:+.5f}(loss={w_p['misuse_loss_both']:.3f}) | "
                f"MLP8={m_gs:+.5f}(loss={m_loss:.3f}) | Lin2x={l_p['G_seen']:+.5f}(loss={l_p['misuse_loss_both']:.3f}) "
                f"| TIM(tgt) W10+={w_tm:+.4f} MLP8={m_tm:+.4f} Lin2x={l_tm:+.4f}"
            )


if __name__ == "__main__":
    main()
