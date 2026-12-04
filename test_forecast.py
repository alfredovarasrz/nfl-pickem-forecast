import json
import unittest
from pathlib import Path

import numpy as np
from forecast import (
    agreement_probability,
    fit_dependence,
    game_draw,
    posterior,
    forecast,
    simulate,
)
from scipy.special import ndtri


class ForecastTests(unittest.TestCase):
    def test_exact_posterior(self):
        for w, l, mean, var, above, ci in [
            (84, 64, 0.52385, 0.000594636, 0.81672, [129, 155]),
            (94, 54, 0.54784, 0.000595885, 0.97021, [136, 162]),
        ]:
            a = posterior(w, l, 272)
            self.assertAlmostEqual(sum(a["mass"]), 1)
            self.assertAlmostEqual(a["mean"], mean, places=5)
            self.assertAlmostEqual(a["variance"], var, places=8)
            self.assertAlmostEqual(a["aboveHalf"], above, places=5)
            np.testing.assert_allclose(np.array(a["interval"]) * 272, ci)
            self.assertEqual((a["mass"][0], a["mass"][-1]), (0, 0))
        np.testing.assert_allclose(posterior(0, 0, 2)["mass"], [0.25, 0.5, 0.25])
        self.assertAlmostEqual(posterior(0, 0, 272)["variance"], 0.25 / 272)
        self.assertGreater(posterior(1, 0, 4)["mass"][-1], 0)
        self.assertGreater(posterior(0, 1, 4)["mass"][0], 0)

    def test_dependence_and_fixed_ability_marginals(self):
        p = np.array([0.39, 0.56, 0.67])
        history = np.array([[1, 1, 0], [0, 0, 1], [0, 1, 0], [-1, 0, 1]] * 20)
        pairs, fallback = fit_dependence(history, p, 10)
        self.assertFalse(fallback)
        self.assertEqual(pairs["common"][0][1], 60)
        self.assertEqual(pairs["matches"][0][1], 40)
        corr = np.array(pairs["correlation"])
        np.testing.assert_allclose(corr, corr.T)
        np.testing.assert_allclose(corr.diagonal(), 1)
        self.assertGreater(np.linalg.eigvalsh(corr)[0], 0)
        rng = np.random.default_rng(4)
        for independent in (True, False):
            t = np.tile(ndtri(p), (80000, 1))
            side, picks = game_draw(
                rng, t, np.array([-1, -1, -1]), corr, np.linalg.cholesky(corr), independent
            )
            correct = picks == side[:, None]
            np.testing.assert_allclose(correct.mean(axis=0), p, atol=0.006)
            self.assertAlmostEqual(side.mean(), 0.5, delta=0.006)
            for i, j in [(0, 1), (1, 2)]:
                self.assertTrue(
                    np.array_equal(correct[:, i] == correct[:, j], picks[:, i] == picks[:, j])
                )
                target = agreement_probability(p[i], p[j], 0 if independent else corr[i, j])
                self.assertAlmostEqual((picks[:, i] == picks[:, j]).mean(), target, delta=0.006)

    def test_conditioned_game_against_direct_rejection(self):
        rng = np.random.default_rng(32)
        p = np.array([0.62, 0.44, 0.56])
        corr = np.array([[1, 0.45, -0.2], [0.45, 1, 0.1], [-0.2, 0.1, 1]])
        factor = np.linalg.cholesky(corr)
        t = np.tile(ndtri(p), (180000, 1))
        side, picks = game_draw(rng, t, np.full(3, -1), corr, factor, False)
        for known in ([1, -1, -1], [1, 0, -1], [1, 1, 1]):
            known = np.array(known)
            mask = known >= 0
            match = (picks[:, mask] == known[mask]).all(axis=1)
            s, draws = game_draw(rng, t[:12000], known, corr, factor, False)
            self.assertTrue((draws[:, mask] == known[mask]).all())
            self.assertAlmostEqual(s.mean(), side[match].mean(), delta=0.02)
            np.testing.assert_allclose(
                (draws == s[:, None]).mean(axis=0),
                (picks[match] == side[match, None]).mean(axis=0),
                atol=0.02,
            )
        s, draws = game_draw(rng, t[:30000], np.array([1, 0, -1]), corr, factor, True)
        self.assertAlmostEqual(
            s.mean(), p[0] * (1 - p[1]) / (p[0] * (1 - p[1]) + (1 - p[0]) * p[1]), delta=0.012
        )

    def test_grouped_checkpoints_and_ties(self):
        a = [posterior(0, 0, 272)] * 2
        week = np.zeros((19, 2), int)
        # Both players back the same side on every game. No outright lead is possible.
        game = (1, "kickoff", np.array([1, 1]), True)
        args = (a, np.eye(2), week, np.zeros(2, int), np.zeros(2, int), [game], [1000], 3, True)
        r = simulate(*args)["1000"]
        self.assertEqual(simulate(*args)["1000"], r)
        self.assertEqual(r["outright"], [0, 0])
        self.assertEqual(r["everSole"], [0, 0])
        self.assertEqual(r["everFirst"], [1, 1])
        self.assertEqual(r["rank"]["mean"], [1.5, 1.5])
        self.assertEqual(r["catch"][0][1], 1)
        self.assertEqual(r["overtake"][0][1], 0)
        self.assertAlmostEqual(sum(r["prize"]), 1)
        np.testing.assert_allclose(np.array(r["ahead"]) + np.array(r["ahead"]).T + r["tie"], 1)
        # No intermediate lead at the same kickoff: two deterministic, opposite results.
        from unittest.mock import patch

        with patch(
            "forecast.game_draw",
            side_effect=[(np.array([1]), np.array([[1, 0]])), (np.array([0]), np.array([[1, 0]]))],
        ):
            r = simulate(
                a, np.eye(2), week, np.zeros(2, int), np.zeros(2, int), [game, game], [1], 1, True
            )["1"]
        self.assertEqual(r["everSole"], [0, 0])

    def test_finished_season_and_single_player(self):
        week = np.zeros((19, 1), int)
        week[1, 0] = 8
        r = simulate(
            [posterior(8, 2, 272)],
            np.eye(1),
            week,
            np.array([1]),
            np.array([1]),
            [],
            [20, 100],
            12,
            False,
        )["100"]
        self.assertEqual(r["wins"]["mean"], [8])
        self.assertEqual(r["outright"], [1])
        self.assertEqual(r["rank"]["mean"], [1])

    def test_synthetic_pool(self):
        example = Path(__file__).parent / "examples" / "pool.json"
        pool = json.loads(example.read_text())
        result = forecast(pool, runs=[100], seed=7)
        self.assertEqual((result["completed"], result["remaining"]), (9, 3))
        self.assertEqual(sum(result["abilities"][0][k] for k in ("wins", "losses")), 8)
        self.assertFalse(result["fallback"])
        for model in result["models"].values():
            self.assertAlmostEqual(sum(model["100"]["prize"]), 1)


if __name__ == "__main__":
    unittest.main()
