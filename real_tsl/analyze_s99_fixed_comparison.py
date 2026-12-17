"""Section 99 Branch-1 fixed single-change comparison on old dev (from saved per-frame arrays).

Single pre-specified change (chosen from the §97.2 wrong-call diagnosis, NOT tuned):
    Raise the call margin from `best_score > 0` to `best_score > 0.05` (predicted relative 5-frame
    gain must exceed 5% of the local error scale). Everything else frozen: Deploy_C(0.999) theta_0,
    gamma=0.999, same candidate pool, same selection rule (argmax score among ready candidates).
Only removes / keeps already-selected calls; exact deterministic replay from s99 native npz arrays.
Also emits a threshold sensitivity curve as diagnostic only (not used to select a value).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from wiring_v1 import V1_OUT_DIR

ROOT = Path(__file__).resolve().parent
NPZ = V1_OUT_DIR / "s99_branch1_frames_native.npz"
NATIVE_JSON = V1_OUT_DIR / "s99_branch1_selection_diag_native.json"
OUT = V1_OUT_DIR / "s99_branch1_fixed_comparison.json"
TAU_PRIMARY = 0.05
TIE_EPS = 1e-9


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def domain_metrics(z, ks, tau: float) -> dict:
    called = np.concatenate([z[f"{k}__called"] for k in ks])
    sc = np.concatenate([z[f"{k}__best_sc"] for k in ks])
    g = np.concatenate([z[f"{k}__g"] for k in ks])
    U = np.concatenate([z[f"{k}__U"] for k in ks])
    n = int(len(called))
    if tau is None:
        c2 = called.copy()
    else:
        c2 = called & (sc > tau)
    G2 = np.where(c2, g, 0.0)
    r = U - G2
    out = {
        "n_life": n,
        "n_called": int(c2.sum()),
        "call_rate_all": float(c2.sum()) / n,
        "G_mean": float(G2.sum()) / n,
        "regret_mean": float(r.sum()) / n,
        "missed_mean": float(U[~c2].sum()) / n,
        "wrong_mean": float(r[c2 & (G2 < 0)].sum()) / n,
        "subopt_mean": float(r[c2 & (G2 >= 0)].sum()) / n,
        "U_mean": float(U.sum()) / n,
    }
    assert abs(out["missed_mean"] + out["wrong_mean"] + out["subopt_mean"] - out["regret_mean"]) < 1e-9
    return out


def main() -> None:
    z = np.load(NPZ)
    d = json.loads(NATIVE_JSON.read_text(encoding="utf-8"))
    dom_map = {r["stream_id"]: r["domain"] for r in d["result"]["per_stream"]}
    keys = sorted({k.split("__")[0] for k in z.files})
    res: dict = {
        "analysis_version": "s99_branch1_fixed_comparison_v1",
        "npz_sha256_prefix": sha16(NPZ),
        "native_json_sha256_prefix": sha16(NATIVE_JSON),
        "primary_change": {
            "description": "raise call threshold from best_score>0 to best_score>0.05; theta_0 / gamma=0.999 / pool / ranking unchanged",
            "tau": TAU_PRIMARY,
        },
        "domains": {},
        "sensitivity_diagnostic_only": {},
    }
    for dom in ("music_dev", "demand"):
        ks = [k for k in keys if dom_map[k] == dom]
        base = domain_metrics(z, ks, None)
        var = domain_metrics(z, ks, TAU_PRIMARY)
        res["domains"][dom] = {
            "baseline": base,
            "variant_tau005": var,
            "delta_regret_mean": var["regret_mean"] - base["regret_mean"],
            "delta_G_mean": var["G_mean"] - base["G_mean"],
            "delta_wrong_mean": var["wrong_mean"] - base["wrong_mean"],
            "delta_missed_mean": var["missed_mean"] - base["missed_mean"],
            "delta_calls": var["n_called"] - base["n_called"],
        }
        sens = {}
        for tau in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
            sens[str(tau)] = domain_metrics(z, ks, tau)["regret_mean"]
        res["sensitivity_diagnostic_only"][dom] = {"baseline_regret_mean": base["regret_mean"], "tau_to_regret_mean": sens}

    # equal-domain averages of per-frame means
    def eq(field: str, arm: str) -> float:
        return 0.5 * (res["domains"]["music_dev"][arm][field] + res["domains"]["demand"][arm][field])

    res["equal_domain"] = {
        "baseline": {k: eq(k, "baseline") for k in ("G_mean", "U_mean", "regret_mean", "missed_mean", "wrong_mean", "subopt_mean")},
        "variant_tau005": {k: eq(k, "variant_tau005") for k in ("G_mean", "U_mean", "regret_mean", "missed_mean", "wrong_mean", "subopt_mean")},
    }
    res["equal_domain"]["delta_regret_mean"] = res["equal_domain"]["variant_tau005"]["regret_mean"] - res["equal_domain"]["baseline"]["regret_mean"]
    res["equal_domain"]["relative_change_pct"] = 100.0 * res["equal_domain"]["delta_regret_mean"] / res["equal_domain"]["baseline"]["regret_mean"]

    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[WROTE]", OUT)
    print(json.dumps(res["equal_domain"], indent=2))
    for dom in ("music_dev", "demand"):
        x = res["domains"][dom]
        print(dom, "base regret", round(x["baseline"]["regret_mean"], 6), "-> var", round(x["variant_tau005"]["regret_mean"], 6),
              "diff", round(x["delta_regret_mean"], 6), "| wrong", round(x["baseline"]["wrong_mean"], 6), "->", round(x["variant_tau005"]["wrong_mean"], 6),
              "| missed", round(x["baseline"]["missed_mean"], 6), "->", round(x["variant_tau005"]["missed_mean"], 6))


if __name__ == "__main__":
    main()
