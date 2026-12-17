"""Auto-generate and cross-verify all Section 80 Markdown tables from s79_online_rls_blind_audit.json."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
V1 = ROOT / "runs" / "phase0_v1_audit"
AUDIT_PATH = V1 / "s79_online_rls_blind_audit.json"
MANIFEST_PATH = ROOT / "data" / "s79_blind_source_manifest.json"


def verify_all(d: dict) -> None:
    for dom_key, blk in d["results"].items():
        combos = blk["per_combo"]
        sm = blk["summary"]["policies"]
        for pk, pblk in sm.items():
            for wn in ("post_fork", "primary_0_2s", "post_p02", "full_target", "full_life"):
                eq = [c["policies"][pk]["windows"][wn]["G_eq"] for c in combos]
                gs = [c["policies"][pk]["windows"][wn]["G_seen"] for c in combos]
                gu = [c["policies"][pk]["windows"][wn]["G_unseen"] for c in combos]
                w = pblk["windows"][wn]
                assert abs(w["G_eq_mean"] - float(np.mean(eq))) < 2e-5
                assert abs(w["G_seen_mean"] - float(np.mean(gs))) < 2e-5
                assert abs(w["G_unseen_mean"] - float(np.mean(gu))) < 2e-5
                assert abs(0.5 * (w["G_seen_mean"] + w["G_unseen_mean"]) - w["G_eq_mean"]) < 2e-5
        mc = blk["summary"]["mech_post_fork_C_vs_F"]
        assert abs((mc["gate_contrib_mean"] + mc["rank_contrib_mean"]) - mc["total_delta_mean"]) < 2e-5
        assert abs((mc["only_F_invoked_delta_mean"] + mc["only_C_invoked_delta_mean"] + mc["both_diff_cand_delta_mean"]) - mc["total_delta_mean"]) < 2e-5
    print("[CHECK PASSED] All Section 80 tables match raw per-combo values & V(X,Y) / 3-way identities (<2e-5).")


def main() -> None:
    d = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    verify_all(d)

    print("Old-dev §79.2 verify:", d["old_dev_s79_2_verify"])
    print("Music orig_sr min/max:", min(e["orig_sample_rate"] for e in man["music_sources"]), max(e["orig_sample_rate"] for e in man["music_sources"]))
    print("Env   orig_sr min/max:", min(e["orig_sample_rate"] for e in man["env_sources"]), max(e["orig_sample_rate"] for e in man["env_sources"]))

    pols = ("W10_plus_saved", "Lin15_Neutral_frozen", "OnlineConst_Continue", "OnlineRLS_Frozen30s", "OnlineRLS_InterceptOnly30s", "OnlineRLS_Continue")

    for dom_key in ("music_blind_5combos", "env_blind_5combos"):
        blk = d["results"][dom_key]
        sm = blk["summary"]
        ps = sm["policies"]
        mc = sm["mech_post_fork_C_vs_F"]
        print(f"\n==================== {dom_key} | REPLICATED={sm['primary_replicated_s79_3']} ====================")
        print("fork_diagnostics:", sm["fork_diagnostics"])

        print("\n--- TABLE A: PRIMARY (post_fork t>=30s) & SUB-WINDOWS (4-stream equal-weighted, N=5 disjoint combos) ---")
        print("| 策略 | `post_fork` 均值(中位;去最大) | 相对 `Frozen30s` (胜/平/负;中位;去最大) | 相对 `Intercept30s` (胜/平/负;去最大) | 相对 `W10+saved` (胜/平/负) | `p02` 等权 | `post_p02` 等权 | `full_target` 等权 | `full_life` 等权 | 均值切换 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for pk in pols:
            pf = ps[pk]["windows"]["post_fork"]
            p02 = ps[pk]["windows"]["primary_0_2s"]
            pp2 = ps[pk]["windows"]["post_p02"]
            ft = ps[pk]["windows"]["full_target"]
            lf = ps[pk]["windows"]["full_life"]
            print(
                f"| `{pk}` | `{pf['G_eq_mean']:+.5f}` (`{pf['G_eq_median']:+.5f}`; `{pf['G_eq_lmo']:+.5f}`) | "
                f"`{pf['delta_vs_Frozen30s_mean']:+.5f}` ({pf['delta_vs_Frozen30s_wtl']}; `{pf['delta_vs_Frozen30s_median']:+.5f}`; `{pf['delta_vs_Frozen30s_lmo']:+.5f}`) | "
                f"`{pf['delta_vs_Intercept30s_mean']:+.5f}` ({pf['delta_vs_Intercept30s_wtl']}; `{pf['delta_vs_Intercept30s_lmo']:+.5f}`) | "
                f"`{pf['delta_vs_W10plus_mean']:+.5f}` ({pf['delta_vs_W10plus_wtl']}) | "
                f"`{p02['G_eq_mean']:+.5f}` | `{pp2['G_eq_mean']:+.5f}` | `{ft['G_eq_mean']:+.5f}` | `{lf['G_eq_mean']:+.5f}` | "
                f"`{ps[pk]['mean_switches_all4']:.1f}` |"
            )

        print("\n--- TABLE B: MECHANISM DIAGNOSTICS — V(X,Y) GATE vs RANK + 3-WAY DISAGREEMENT (Continue vs Frozen30s, post_fork) ---")
        print(
            f"  total={mc['total_delta_mean']:+.6f} | GATE={mc['gate_contrib_mean']:+.6f} (lmo={mc['gate_contrib_lmo']:+.6f}, {mc['gate_contrib_wtl']}) "
            f"| RANK={mc['rank_contrib_mean']:+.6f} (lmo={mc['rank_contrib_lmo']:+.6f}, {mc['rank_contrib_wtl']})"
        )
        print(
            f"  3-way: only_F={mc['only_F_invoked_delta_mean']:+.6f} ({mc['only_F_invoked_frames']}f) "
            f"| only_C={mc['only_C_invoked_delta_mean']:+.6f} ({mc['only_C_invoked_frames']}f) "
            f"| both_diff={mc['both_diff_cand_delta_mean']:+.6f} ({mc['both_diff_cand_frames']}f)"
        )

        print("\n--- TABLE C: SEPARATE SEEN & UNSEEN TIMING INCREMENT (post_fork & full_target) ---")
        print("| 策略 | `post_fork` 真流择时(正/零/负;去最大;帧) | `post_fork` 假流择时(正/零/负;去最大;帧) | `full_target` 真/假择时 | `post_fork` 真/假均值收益 | `post_fork` 4流总正/负收益 |")
        print("|---|---:|---:|---:|---:|---:|")
        for pk in pols:
            ts = ps[pk]["timing"]["post_fork_seen"]
            tu = ps[pk]["timing"]["post_fork_unseen"]
            fts = ps[pk]["timing"]["full_target_seen"]
            ftu = ps[pk]["timing"]["full_target_unseen"]
            pf = ps[pk]["windows"]["post_fork"]
            print(
                f"| `{pk}` | `{ts['total_inc']:+.3f}` ({ts['wtl']}; `{ts['lmo_total_inc']:+.3f}`; `{ts['comparable_frames']}f`) | "
                f"`{tu['total_inc']:+.3f}` ({tu['wtl']}; `{tu['lmo_total_inc']:+.3f}`; `{tu['comparable_frames']}f`) | "
                f"`{fts['total_inc']:+.3f} ({fts['wtl']}) / {ftu['total_inc']:+.3f} ({ftu['wtl']})` | "
                f"`{pf['G_seen_mean']:+.5f} / {pf['G_unseen_mean']:+.5f}` | "
                f"`+{pf['tot_pos_gain_all4']:.2f} / -{pf['tot_neg_loss_all4']:.2f}` |"
            )

        print("\n--- TABLE D: PER-COMBO BREAKDOWN (post_fork, N=5 disjoint 4-tuples) ---")
        for c in blk["per_combo"]:
            gc = c["policies"]["OnlineRLS_Continue"]["windows"]["post_fork"]["G_eq"]
            gf = c["policies"]["OnlineRLS_Frozen30s"]["windows"]["post_fork"]["G_eq"]
            gi = c["policies"]["OnlineRLS_InterceptOnly30s"]["windows"]["post_fork"]["G_eq"]
            gw = c["policies"]["W10_plus_saved"]["windows"]["post_fork"]["G_eq"]
            m = c["mech_post_fork"]
            print(
                f"  {c['combo_id']} ({c['A']},{c['C']},{c['P']},{c['B']}) upd={c['mean_updates_pre_fork']:.0f}/{c['mean_updates_post_fork']:.0f} div={m['disagree_frames_all4']:3d}f "
                f"| Cont={gc:+.5f} Froz={gf:+.5f} (dF={gc-gf:+.5f}, dI={gc-gi:+.5f}) W10+={gw:+.5f} "
                f"| gate={m['gate_contrib']:+.5f} rank={m['rank_contrib']:+.5f}"
            )


if __name__ == "__main__":
    main()
