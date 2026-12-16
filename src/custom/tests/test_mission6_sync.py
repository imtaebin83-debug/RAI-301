import unittest
from types import SimpleNamespace as NS

import numpy as np

from custom.mission_6.sync_rgbd import SoccerRGBD, body_xy, match_images


class StampTests(unittest.TestCase):
    def test_pair_selects_latest_covered_depth_and_nearest_color(self):
        colors = [(910_000_000, "previous color", 1.), (1_010_000_000, "new color", 1.)]
        depths = [(900_000_000, "covered", 1.), (1_000_000_000, "new depth", 1.)]
        self.assertEqual(match_images(colors, depths, 950_000_000, 1.1),
                         ("previous color", "covered"))
        self.assertEqual(match_images(colors, depths, 1_000_000_000, 1.1),
                         ("new color", "new depth"))
        self.assertEqual(match_images(colors, depths, 1_000_000_000, 1.9), (None, None))
        self.assertEqual(match_images(colors[:1], depths[1:], 1_000_000_000, 1.1), (None, None))

    def test_uses_depth_stamp_for_both_transforms_and_relative_pose(self):
        sensor = SoccerRGBD.__new__(SoccerRGBD)
        calls = []

        def lookup(target, source, instant):
            calls.append((target, source, instant.nanoseconds))
            translation = NS(x=3., y=4., z=0.) if target == "map" else NS(x=.5, y=0., z=0.)
            return NS(transform=NS(translation=translation, rotation=NS(x=0., y=0., z=0., w=1.)))

        sensor.tf = NS(lookup_transform=lookup)
        header = NS(stamp=NS(sec=3, nanosec=15), frame_id="optical")
        world, = sensor._project_depth(np.array([[1., 0., 0.]]), header, header)
        np.testing.assert_allclose(world, [4.5, 4., 0.])
        self.assertEqual(calls, [("map", "pelvis", 3_000_000_015),
                                 ("pelvis", "optical", 3_000_000_015)])
        self.assertEqual(body_xy(world, sensor.observation_pose((30., 40., 0.))), (1.5, 0.))


if __name__ == "__main__":
    unittest.main()


class GoalNetMaskTests(unittest.TestCase):
    def test_back_net_points_are_removed_but_balls_are_kept(self):
        from custom.mission_6.sync_rgbd import goal_net_mask
        world = np.array([[[9.8, .60, .1],     # back net floor behind a ball in the goal
                           [9.8, .78, .1],     # near face of a ball resting against the net
                           [12.8, .60, .1],    # beside the goal: the corner ball is kept
                           [9.25, 4.0, .1],    # pitch
                           [np.nan, np.nan, np.nan]]])
        np.testing.assert_array_equal(goal_net_mask(world)[0], [True, False, False, False, False])
