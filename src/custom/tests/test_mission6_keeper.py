"""Mission 6 goalkeeper timing from LiDAR (custom/mission_6/keeper.py)."""
import math
import unittest

import numpy as np

from custom.mission_6 import keeper as k


def keeper_x(t, period=3.0):
    """The 12/4 keeper as measured (diagnostics only; tests stand in for it)."""
    return 9.255 + 2.205 * math.sin(2 * math.pi * t / period)


def box_face(centre, y=2.94, rng=None):
    """LiDAR returns from the keeper's north face plus floor and a post."""
    rng = rng or np.random.default_rng(0)
    xs = np.linspace(centre - k.HALF_WIDTH, centre + k.HALF_WIDTH, 11)
    zs = np.linspace(.4, 1.4, 6)
    face = np.array([(x, y + rng.normal(0, .02), z) for x in xs for z in zs])
    floor = np.column_stack((rng.uniform(6, 12, 50), rng.uniform(2, 4, 50), np.zeros(50)))
    post = np.array([(6.82, 2.13, z) for z in np.linspace(.3, 1.9, 8)])
    ball = np.array([(9.0, 3.05, .11)])
    return np.vstack((face, floor, post, ball))


class KeeperCentreTests(unittest.TestCase):
    def test_centre_of_the_visible_face(self):
        for centre in (7.05, 8.4, 9.255, 11.46):
            self.assertAlmostEqual(k.keeper_centre(box_face(centre)), centre, delta=.03)

    def test_nothing_in_the_band(self):
        self.assertIsNone(k.keeper_centre(np.empty((0, 3))))
        far = box_face(9.0, y=5.0)
        self.assertIsNone(k.keeper_centre(far))

    def test_a_post_alone_is_not_the_keeper(self):
        post = np.array([(6.82, 2.2, z) for z in np.linspace(.3, 1.9, 12)])
        self.assertIsNone(k.keeper_centre(post))


class FitTests(unittest.TestCase):
    def samples(self, start, seconds, period=3.0, noise=.04, drop=0.):
        rng = np.random.default_rng(1)
        t = np.arange(start, start + seconds, .1)
        t = t[rng.uniform(size=len(t)) >= drop]
        x = np.array([keeper_x(v, period) for v in t]) + rng.normal(0, noise, len(t))
        x[::17] += .6                               # a few bad clusters
        return t, x

    def test_recovers_period_and_phase_late_in_a_run(self):
        t, x = self.samples(140., 6.)
        fit = k.fit_sine(t, x)
        self.assertTrue(fit.good(), fit.describe())
        self.assertAlmostEqual(fit.period, 3.0, delta=.05)
        future = np.arange(146., 150., .05)
        error = np.abs(fit(future) - [keeper_x(v) for v in future])
        self.assertLess(error.max(), .25)

    def test_other_periods(self):
        for period in (2.0, 4.0):
            t, x = self.samples(30., 6., period=period, drop=.3)
            fit = k.fit_sine(t, x)
            self.assertAlmostEqual(fit.period, period, delta=.08)

    def test_too_short_is_not_good(self):
        t, x = self.samples(10., 1.5)
        fit = k.fit_sine(t, x)
        self.assertFalse(fit.good())

    def test_few_tight_samples_are_good(self):
        # 12/16 east-v1: n=9 over 4.9 s at rms 0.035 was the keeper, but rejected.
        rng = np.random.default_rng(3)
        t = np.sort(rng.uniform(200., 204.9, 9))
        x = np.array([keeper_x(v) for v in t]) + rng.normal(0, .02, len(t))
        fit = k.fit_sine(t, x)
        self.assertTrue(fit.good(), fit.describe())
        self.assertAlmostEqual(fit.period, 3.0, delta=.1)

    def test_wrong_clusters_among_the_keeper_samples(self):
        # 12/16 east-v1 at pelvis y ~3.3: fits of rms 1.0-1.5.
        rng = np.random.default_rng(4)
        t = np.arange(300., 305.5, .2)
        x = np.array([keeper_x(v) for v in t]) + rng.normal(0, .03, len(t))
        wrong = rng.uniform(size=len(t)) < .35
        x[wrong] = rng.uniform(9.5, 11.5, wrong.sum())
        fit = k.fit_sine(t, x)
        self.assertTrue(fit.good(), fit.describe())
        self.assertAlmostEqual(fit.period, 3.0, delta=.05)
        future = np.arange(305.5, 308., .05)
        self.assertLess(np.abs(fit(future) - [keeper_x(v) for v in future]).max(), .25)

    def test_scattered_clusters_are_not_good(self):
        rng = np.random.default_rng(5)
        for seed in range(5):
            t = np.arange(0., 5.5, .2)
            x = np.random.default_rng(seed).uniform(7., 11.5, len(t))
            fit = k.fit_sine(t, x)
            self.assertFalse(fit.good(), fit.describe())


class PlanTests(unittest.TestCase):
    def truth_fit(self):
        t = np.arange(100., 106., .1)
        return k.fit_sine(t, [keeper_x(v) for v in t])

    def test_planned_kick_misses_the_keeper(self):
        fit = self.truth_fit()
        origin, heading = np.array([9.3, 6.8]), math.radians(-88)
        for now in np.arange(106., 109., .37):
            delay, margin = k.plan_fire(fit, now, origin, heading)
            self.assertLessEqual(delay, k.MAX_WAIT_S)
            self.assertGreater(margin, .3)
            self.assertFalse(k.collides(fit, origin, heading, now + delay))

    def test_some_firing_times_collide(self):
        fit = self.truth_fit()
        origin, heading = np.array([9.3, 6.8]), math.radians(-88)
        hits = [k.collides(fit, origin, heading, f) for f in np.arange(106., 109., .05)]
        self.assertTrue(any(hits))
        self.assertFalse(all(hits))

    def test_kick_wide_of_the_keeper_fires_at_once(self):
        fit = self.truth_fit()
        self.assertEqual(k.plan_fire(fit, 106., np.array([9.3, 6.8]), math.radians(0)), (0., math.inf))

    def test_kick_next_to_the_band_also_keeps_the_keeper_off_the_body(self):
        fit = self.truth_fit()
        origin, heading, pelvis = np.array([9.0, 3.1]), math.radians(-80), (9.26, 3.27)
        for now in np.arange(106., 109., .41):
            delay, margin = k.plan_fire(fit, now, origin, heading, pelvis=pelvis)
            self.assertGreater(margin, .1)
            self.assertFalse(k.body_collides(fit, pelvis, now + delay))
            self.assertFalse(k.collides(fit, origin, heading, now + delay))

    def test_body_check_only_next_to_the_band(self):
        fit = self.truth_fit()
        self.assertFalse(k.body_collides(fit, (9.25, 6.0), 106.))
        hits = [k.body_collides(fit, (9.25, 3.3), f) for f in np.arange(106., 109., .1)]
        self.assertTrue(any(hits))
        self.assertFalse(all(hits))

    def test_goal_bound(self):
        self.assertTrue(k.goal_bound(np.array([9.3, 6.8]), math.radians(-80)))
        self.assertFalse(k.goal_bound(np.array([9.3, 6.8]), math.radians(-10)))
        self.assertFalse(k.goal_bound(np.array([9.3, 2.5]), math.radians(-90)))


if __name__ == '__main__':
    unittest.main()
