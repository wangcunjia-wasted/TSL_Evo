"""Comprehensive unit tests for Pilot 7B-2 enforcing all GPT §45 & §46 hard constraints."""
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import unittest
import numpy as np

from pilot4 import w
from p3_core import accounts
from p6_physics import UNIT, trace, net
from p6b_evolve import frozen, load
from p7b2_world import (
    ARMS, BIOMES, RES, COSTS, WINDOWS, seed,
    render_biome_life, render_paired_zone_life, build_paired_zone_sounds,
)
from p7b2_evolve import ROOT, birth_zone, evolve
from p7b2_exams import replay_events_biome, run_exams_for_rep


class TestPilot7B2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, _ = frozen()

    def test_cross_arm_audio_pairing(self):
        """W4 bit-exact identical across all 3 arms; W0..W3 differ ONLY in Late release chime."""
        for z in range(5):
            rf, ef, rb, eb = render_paired_zone_life(seed(0, 1, z, 5), 0, z, rounds=20)
            np.testing.assert_array_equal(ef[:, 1], eb[:, 1])  # identical outcomes
            np.testing.assert_array_equal(ef[:, 3], eb[:, 3])  # identical onsets
            non_late = ef[:, 1] != 1
            np.testing.assert_array_equal(ef[non_late, 2], eb[non_late, 2])
            if z == 4:
                np.testing.assert_array_equal(rf, rb)
                np.testing.assert_array_equal(ef, eb)
            else:
                late_trials = np.flatnonzero(ef[:, 1] == 1)
                self.assertGreater(len(late_trials), 0)
                self.assertFalse(np.array_equal(ef[late_trials, 2], eb[late_trials, 2]))
                # Verify Early and Empty trial frames (before release diff) are identical
                for tr in np.flatnonzero(ef[:, 1] == 2)[:3]:
                    np.testing.assert_array_equal(rf[tr * 160:(tr + 1) * 160], rb[tr * 160:(tr + 1) * 160])

    def test_five_independent_births_and_arm_equivalence(self):
        """W0..W4 must have 5 distinct birth streams (no W3/W4 reuse!), zero readout init."""
        with ThreadPoolExecutor(2) as pool:
            cal = build_paired_zone_sounds(self.base, pool, 0, 0, n_lives=2, rounds=10, kind=0)
        births = [birth_zone(0, z, arm_sounds["Flat-80"].latent) for z, arm_sounds in cal]
        for z in range(5):
            self.assertFalse(births[z][:, 209:273].any())
            for z2 in range(z + 1, 5):
                self.assertFalse(np.array_equal(births[z], births[z2]), f"Zones W{z} and W{z2} reused birth!")

    def test_uniform_pitch_controls(self):
        """pitch_900 and pitch_2200 replace ALL cues including Empty while preserving onset/bg/release."""
        b = BIOMES["Flat-80"][4]
        k = seed(0, 8, 4, 0)
        r_cl, ev_cl = render_biome_life(k, 0, b, "West", exam_mode="clued", rounds=16)
        r_900, ev_900 = render_biome_life(k, 0, b, "West", exam_mode="pitch_900", rounds=16)
        r_2200, ev_2200 = render_biome_life(k, 0, b, "West", exam_mode="pitch_2200", rounds=16)
        np.testing.assert_array_equal(ev_cl, ev_900)
        np.testing.assert_array_equal(ev_cl, ev_2200)
        # On a Late trial (outcome==1, cue is already 900Hz), pitch_900 must match clued on that trial's frames
        late_tr = int(np.flatnonzero(ev_cl[:, 1] == 1)[0])
        np.testing.assert_array_equal(r_cl[late_tr * 160 + 2:(late_tr + 1) * 160], r_900[late_tr * 160 + 2:(late_tr + 1) * 160])
        # On an Empty trial (outcome==2, cue is 2200Hz), pitch_2200 matches clued, while pitch_900 differs during cue!
        emp_tr = int(np.flatnonzero(ev_cl[:, 1] == 2)[0])
        np.testing.assert_array_equal(r_cl[emp_tr * 160 + 2:(emp_tr + 1) * 160], r_2200[emp_tr * 160 + 2:(emp_tr + 1) * 160])
        self.assertFalse(np.array_equal(r_cl[emp_tr * 160:(emp_tr + 1) * 160], r_900[emp_tr * 160:(emp_tr + 1) * 160]))

    def test_per_zone_settlement_no_b3_hardcoding(self):
        """Verify replay_events_biome and accounts/trace use each zone's OWN (warm_ms, end_ms, cost)."""
        for z in range(5):
            b = BIOMES["Flat-80"][z]
            # Construct 2 synthetic rounds: round 0 has release at sample 32000 (frame 50); round 1 Empty
            events = np.array([[160, 1, 32000, 10], [160, 2, -1, 10]], dtype=np.int64)
            # Fire strictly inside biome's valid window, near its outer (end_ms) boundary!
            # Trigger at frame f -> sample u = (f+1)*640; lag = 32000 - u
            # Use ceil division so lag_actual <= b.end_ms*MS strictly while staying near outer edge!
            target_lag_ms = b.end_ms - 40  # e.g., 640ms for W0 (100ms OUTSIDE B3's 540ms!)
            u_frame = (32000 - target_lag_ms * w.MS) // w.HOP - 1
            fire = np.zeros(320, dtype=bool)
            fire[u_frame] = True
            lag_actual = 32000 - (u_frame + 1) * w.HOP
            assert b.warm_ms * w.MS <= lag_actual <= b.end_ms * w.MS

            row = replay_events_biome(fire, events, b)
            expected_gain = 100000 - int(round(b.cost * 10000)) - 20000  # 1 hit, 1 open, 2 rounds BMR
            self.assertEqual(int(row[0]), expected_gain, f"Zone W{z} cost/window mismatch!")
            self.assertEqual(int(row[5]), 1, f"Zone W{z} failed to credit hit inside its own window!")

            # Also verify accounts() matches replay_events_biome() identically
            acc = accounts(
                fire[None, None, :],
                events[None, :, 1],
                events[None, :, 2],
                int(b.warm_ms) * w.MS,
                int(b.end_ms) * w.MS,
                int(round(b.cost * 10000)),
                160, w.HOP, w.READY,
            )[0, 0]
            np.testing.assert_array_equal(row[:7], acc[:7])

            # Confirm W0's 660ms hit would NOT be credited under W4's narrower 540ms window!
            if z == 0:
                row_as_w4 = replay_events_biome(fire, events, BIOMES["Flat-80"][4])
                self.assertEqual(int(row_as_w4[5]), 0, "W0 outer-window trigger wrongly hit under W4!")

    def test_smoke_evolve_no_multihop_and_transplant(self):
        """Full smoke run checking Gen-0 equivalence, zero same-gen multi-hop, and W2->W3 transplant."""
        smoke_dir = ROOT / "smoke"
        if smoke_dir.exists():
            shutil.rmtree(smoke_dir)
        evolve(self.base, 0, smoke=True)

        # 1) Gen-0 bit-exact identical across all 3 arms for every zone W0..W4
        p0, _ = load(smoke_dir, 0)
        for z in range(5):
            np.testing.assert_array_equal(p0[f"Flat-36_W{z}"].genes, p0[f"Flat-80_W{z}"].genes)
            np.testing.assert_array_equal(p0[f"Flat-80_W{z}"].genes, p0[f"Bridge-80_W{z}"].genes)

        # 2) Zero same-gen multi-hop: on migration gens (g=4, g=8), every incoming donor id must be from gen < g!
        for mg in (4, 8):
            _, log = load(smoke_dir, mg)
            for arm in ARMS:
                for z in range(1, 5):
                    inc = log["records"][f"{arm}_W{z}"]["incoming"]
                    self.assertEqual(len(inc), 4)
                    for donor_id in inc.values():
                        donor_gen = int(donor_id.split("/")[1])
                        self.assertLess(donor_gen, mg, f"Same-gen multi-hop detected: {donor_id} at g={mg}!")

        # 3) Run smoke exams & verify W2->W3 transplant outputs exist and satisfy 36 <-> 80 counterfactual rule
        run_exams_for_rep(self.base, 0, smoke=True)
        ex8 = json.loads((smoke_dir / "exam_8.json").read_text(encoding="utf-8"))
        for arm in ARMS:
            tr = ex8["transplants"][arm]
            self.assertEqual(len(tr), 2)
            for item in tr:
                self.assertEqual(item["arm_energy"], RES[arm][2])
                self.assertEqual(item["alt_energy"], 80 if RES[arm][2] == 36 else 36)
                for key_f in ("W2_orig", "only_price", "only_sharing", "only_window", "only_delay", "full_W3"):
                    self.assertIn(key_f, item)
                # For Flat-36 & Flat-80 (W2 and W3 have identical delay 1.84s), only_delay must equal W2_orig!
                if arm != "Bridge-80":
                    self.assertEqual(item["only_delay"], item["W2_orig"])
        # Clean up smoke directory
        shutil.rmtree(smoke_dir)

    def test_pond_biome_80_matches_solo_all_zones(self):
        """Regression test (§48.2): E_pool=80 pond net & survival must match solo accounts across all 5 zones W0..W4."""
        from p6_physics import trace, UNIT
        from p3_core import accounts
        from p7b2_exams import pond_biome
        from pilot4 import Sound, w

        rng = np.random.default_rng(777)
        for z in range(5):
            b = BIOMES["Flat-80"][z]
            L, R = 4, 20
            y = rng.choice([0, 1, 2], size=(L, R), p=[0.2, 0.4, 0.4]).astype(np.int64)
            onsets = np.full((L, R), 15, dtype=np.int64)
            releases = np.full((L, R), -1, dtype=np.int64)
            for l in range(L):
                for r in range(R):
                    if y[l, r] == 0:
                        releases[l, r] = onsets[l, r] * w.HOP + int(round(w.SR * b.early_s))
                    elif y[l, r] == 1:
                        releases[l, r] = onsets[l, r] * w.HOP + int(round(w.SR * b.late_s))
            req = (rng.random((8, L, R * 160)) < 0.015)
            snd = Sound(None, y, releases, onsets, b)
            tr = trace(req, snd, b)
            p_info = pond_biome(tr, y, b.cost, 80)
            solo_rows = accounts(
                req, y, releases,
                int(b.warm_ms) * w.MS, int(b.end_ms) * w.MS, int(round(b.cost * 10000)),
                160, w.HOP, w.READY,
            )
            solo_net_seats = solo_rows[:, :, 0].mean(1) / (10000 * R)
            solo_alive_seats = (solo_rows[:, :, 1] < 0).sum(1)
            np.testing.assert_allclose(p_info["net_seats"], solo_net_seats, atol=1e-12)
            np.testing.assert_array_equal(p_info["by_seat"], solo_alive_seats)

    def test_pond_biome_36_hand_calculated_death_and_sharing(self):
        """Hand-calculated E_pool=36 regression test covering sharing, pre-release death exclusion, and post-release death."""
        from p6_physics import Trace, UNIT
        from p7b2_exams import pond_biome

        # 8 seats, 1 life, 3 rounds (all Late y=1), price=0.45 (378/840), energy=36 (30240/840), start cash=20.0
        # Round 0:
        #   Seats 0..4 hit with pre=1, post=0 -> 5 live hitters -> share = 36/5 = 7.2 each!
        #     cash after r0 = 20 - 1 - 0.45 + 7.2 = 25.75
        #   Seat 5 has pre=43, hit=1, post=0 -> before release: 20 - 1 - 43*0.45 = -0.35 <= 0 (DIES before release -> EXCLUDED from sharing!)
        #     Notice if seat 5 had been wrongly included, n would be 6 (share 6.0 instead of 7.2)!
        #   Seat 6 has pre=1, hit=0, post=42 -> before release: 18.55 > 0; after post: 18.55 - 42*0.45 = -0.35 <= 0 (DIES on post -> death=1!)
        #   Seat 7 silent (pre=0, hit=0, post=0) -> cash = 19.0
        # Round 1:
        #   Seats 0..3 hit with pre=1, post=0 -> 4 live hitters -> share = 36/4 = 9.0 each!
        #     cash = 25.75 - 1 - 0.45 + 9.0 = 33.30
        #   Seat 4 silent -> cash = 25.75 - 1 = 24.75
        #   Seat 7 silent -> cash = 18.0
        # Round 2:
        #   Seats 0..1 hit with pre=1, post=0 -> 2 live hitters -> share = min(10, 36/2) = 10.0 each!
        #   All other live seats silent.
        L, R = 1, 3
        y = np.ones((L, R), dtype=np.int64)
        hit = np.zeros((8, L, R), dtype=np.int8)
        pre = np.zeros((8, L, R), dtype=np.int16)
        post = np.zeros((8, L, R), dtype=np.int16)

        # Round 0
        hit[0:5, 0, 0] = 1
        pre[0:5, 0, 0] = 1
        hit[5, 0, 0] = 1
        pre[5, 0, 0] = 43   # dies BEFORE release!
        pre[6, 0, 0] = 1
        post[6, 0, 0] = 42  # dies AFTER release!
        # Round 1
        hit[0:4, 0, 1] = 1
        pre[0:4, 0, 1] = 1
        # Round 2
        hit[0:2, 0, 2] = 1
        pre[0:2, 0, 2] = 1

        tr = Trace(fired=None, hit=hit, pre=pre, post=post)
        res = pond_biome(tr, y, 0.45, 36)

        # Verify exact live-recipient counts across the 3 rounds: 5 (not 6!), 4, 2!
        self.assertEqual(res["late"]["events"], 3)
        self.assertEqual(res["late"]["histogram"][5], 1)
        self.assertEqual(res["late"]["histogram"][4], 1)
        self.assertEqual(res["late"]["histogram"][2], 1)
        self.assertEqual(res["late"]["histogram"][6], 0)
        # Unused energy: round 0 = 36-36=0, round 1 = 36-36=0, round 2 = 36-20=16!
        self.assertAlmostEqual(res["late"]["unused"], 16.0, places=9)
        # Verify exact death rounds: seats 0..4 & 7 alive (-1), seats 5 & 6 died in round 1 (1-indexed)!
        self.assertEqual(res["deaths"], [[-1], [-1], [-1], [-1], [-1], [1], [1], [-1]])
        self.assertEqual(res["alive"], 6)
        # Verify counterfactual full-horizon net_seats (remember `net()` counts all hits incl. seat 5 in round 0 -> n_cf=6 -> share=6.0!)
        # Seat 0 counterfactual: r0(-1-0.45+6.0=+4.55) + r1(-1-0.45+9.0=+7.55) + r2(-1-0.45+10.0=+8.55) = +20.65 / 3
        self.assertAlmostEqual(res["net_seats"][0], (4.55 + 7.55 + 8.55) / 3.0, places=9)
        # Seat 7 counterfactual: 3 silent rounds = -3.0 / 3 = -1.0
        self.assertAlmostEqual(res["net_seats"][7], -1.0, places=9)


if __name__ == "__main__":
    unittest.main()
