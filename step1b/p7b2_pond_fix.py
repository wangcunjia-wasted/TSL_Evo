"""Recompute corrected upstream (W1..W3) pond ledgers for Pilot 7B-2 without altering original exam_*.json files.

Addresses GPT §48.2: original `exam_*.json` called `p6b_exams.pond` which hard-coded cost=2.0.
This script re-evaluates exact parameterized `pond_biome(t, y, biome.cost, energy)` on the exact same
`seed(rep, 8, z, g)` streams across all 3 reps x 3 arms x 5 checkpoints (0, 80, 160, 240, 256) x W1..W3,
verifies max error < 1e-12 vs solo on all 720 E_pool=80 upstream seat rows, and writes separate corrected tables:
  - runs/pilot7b2/upstream_pond_corrected.json
  - runs/pilot7b2/upstream_pond_corrected.csv
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import time
import numpy as np

from p6_physics import trace
from p6b_evolve import frozen, load, atomic_text, scores
from p7b2_world import ARMS, BIOMES, RES, seed
from p7b2_evolve import ROOT, POINTS
from p7b2_exams import build_mode_sound, pond_biome
from pilot4 import Sound


def main():
    tic = time.perf_counter()
    base, _ = frozen()
    out = {"reps": {}, "verification": {}}
    csv_rows = []
    max_err_80 = 0.0
    alive_mismatch_80 = 0
    count_80 = 0
    flipped_neg_to_pos_80 = 0

    with ThreadPoolExecutor(4) as pool:
        for rep in (0, 1, 2):
            rdir = ROOT / f"r{rep}"
            out["reps"][str(rep)] = {}
            for g in POINTS:
                pops, _ = load(rdir, g)
                ex = json.loads((rdir / f"exam_{g}.json").read_text(encoding="utf-8"))
                cache = {}
                g_out = {}
                for arm in ARMS:
                    for z in (1, 2, 3):
                        k = f"{arm}_W{z}"
                        biome = BIOMES[arm][z]
                        energy = RES[arm][z]
                        key_loc = seed(rep, 8, z, g)
                        ckey = (key_loc, biome.early_s, biome.late_s)
                        if ckey in cache:
                            sc = cache[ckey]
                            s = Sound(sc.latent, sc.outcomes, sc.releases, sc.onsets, biome)
                        else:
                            s, _, _ = build_mode_sound(base, pool, key_loc, biome, "West", "clued", n_lives=8, rounds=100)
                            cache[ckey] = s

                        req = (scores(pops[k].genes, s.latent) > 0).cpu().numpy()
                        t = trace(req, s, biome)
                        p_corr = pond_biome(t, s.outcomes, biome.cost, energy)
                        old_seats = ex["zones"][k]["seats"]

                        # Cross-verify against original exam solo metrics & record diffs
                        seat_records = []
                        for i in range(8):
                            solo_net = float(old_seats[i]["clued"]["net"])
                            solo_alive = int(old_seats[i]["clued"]["survival"])
                            old_pond_net = float(old_seats[i]["pond_net"])
                            old_pond_alive = int(old_seats[i]["pond_alive"])
                            new_pond_net = float(p_corr["net_seats"][i])
                            new_pond_alive = int(p_corr["by_seat"][i])
                            # Formula check from GPT §48.2:
                            formula_net = old_pond_net + (2.0 - biome.cost) * float(old_seats[i]["clued"]["opens"]) / 100.0
                            assert abs(new_pond_net - formula_net) < 1e-9, f"Formula mismatch {k} s{i+1}: {new_pond_net} vs {formula_net}"
                            if energy == 80:
                                count_80 += 1
                                err = abs(new_pond_net - solo_net)
                                max_err_80 = max(max_err_80, err)
                                assert err < 1e-12, f"80-pool != solo net on {k} s{i+1}: {err}"
                                if new_pond_alive != solo_alive:
                                    alive_mismatch_80 += 1
                                if old_pond_net < 0 and new_pond_net > 0:
                                    flipped_neg_to_pos_80 += 1
                            seat_records.append(dict(
                                slot=i + 1,
                                solo_net=round(solo_net, 6),
                                solo_alive=solo_alive,
                                old_pond_net=round(old_pond_net, 6),
                                old_pond_alive=old_pond_alive,
                                corr_pond_net=round(new_pond_net, 6),
                                corr_pond_alive=new_pond_alive,
                            ))
                            csv_rows.append(dict(
                                rep=rep, g=g, arm=arm, zone=f"W{z}", price=biome.cost, energy=energy,
                                slot=i + 1, solo_net=f"{solo_net:.6f}", solo_alive=solo_alive,
                                old_pond_net=f"{old_pond_net:.6f}", old_pond_alive=old_pond_alive,
                                corr_pond_net=f"{new_pond_net:.6f}", corr_pond_alive=new_pond_alive,
                            ))
                        g_out[k] = dict(
                            price=biome.cost,
                            energy=energy,
                            corr_pond_mean_net=round(float(p_corr["net"]), 6),
                            corr_pond_alive_64=int(p_corr["alive"]),
                            corr_pond_extinct_8=int(p_corr["extinct"]),
                            seats=seat_records,
                        )
                out["reps"][str(rep)][str(g)] = g_out
            print(f"Corrected upstream pond rep={rep} done ({time.perf_counter() - tic:.1f}s)", flush=True)

    assert count_80 == 720 and alive_mismatch_80 == 0 and max_err_80 < 1e-12
    out["verification"] = dict(
        rows_80_checked=count_80,
        max_abs_err_80_vs_solo=max_err_80,
        alive_mismatch_80_vs_solo=alive_mismatch_80,
        flipped_neg_to_pos_80=flipped_neg_to_pos_80,
        seconds=round(time.perf_counter() - tic, 2),
    )
    atomic_text(ROOT / "upstream_pond_corrected.json", out)
    csv_path = ROOT / "upstream_pond_corrected.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(csv_rows)
    print("Verification:", out["verification"], flush=True)


if __name__ == "__main__":
    main()
