"""Localizer hold for the Mission 6 kick: no registration during the hold,
then a gyro reanchor if the first scan after it cannot be registered.

Same tests as test_localizer_hold.py, run against the m4_* copies that
bringup.launch.py starts by default (custom.m4_localizer_node)."""
from types import SimpleNamespace as S
import math
import time
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from custom import m4_localization as localization
from custom.m4_icp_registration import GuardedKissICP, RegistrationRejected
from custom.m4_localization import Localizer


class RejectingICP(GuardedKissICP):
    def __init__(self):
        self.last_pose = np.eye(4)
        self.metrics = {}
        self.calls = []

    def register_frame(self, points, timestamps, **kw):
        self.calls.append(kw)
        raise RegistrationRejected('ICP support=0.10 rmse=0.300m')


class TurnedICP(GuardedKissICP):
    """Registers the scan at a 120 deg turn from the map origin."""
    def __init__(self):
        self.last_pose = np.eye(4)
        self.metrics = {}
        self.quality = .9

    def register_frame(self, points, timestamps, **kw):
        self.last_pose = np.eye(4)
        self.last_pose[:3, :3] = Rotation.from_euler('z', 120., degrees=True).as_matrix()


class FreshMap:
    def __init__(self):
        self.last_pose = np.eye(4)

    def register_frame(self, points, timestamps, **kw):
        pass


def make_localizer(stamp_sec, *, turn_deg=120.):
    scan = S(header=S(stamp=S(sec=stamp_sec, nanosec=0), frame_id='lidar_link'))
    logs = []
    mission = S(respawn_count=0, latest=lambda *a, **kw: scan, log=logs.append)
    loc = object.__new__(Localizer)
    loc.mission = mission
    loc.logs = logs
    loc._last_respawn_count = 0
    loc._recovery_blocked = False
    loc._stamp = (10, 0)
    loc._attempt_stamp = (10, 0)
    loc._pose = (3., 4., math.radians(30.))
    loc._last_transform = np.eye(4)
    loc._last_transform[:3, :3] = Rotation.from_euler('z', 30., degrees=True).as_matrix()
    loc._last_transform[:3, 3] = [3., 4., .75]
    loc._world_lidar0 = np.eye(4)
    loc._map_offset = np.eye(4)
    loc._odom = RejectingICP()
    loc._new_odometry = FreshMap
    loc._pelvis_lidar = lambda stamp: np.eye(4)
    loc._scan_rotation = lambda stamp: Rotation.from_euler('z', turn_deg, degrees=True).as_matrix()
    loc.map_matcher = None
    loc.quality = 1.
    loc.recovery_count = 0
    loc.rejected_scans = 0
    loc.metrics = {}
    loc.last_error = ''
    loc._last_received = time.monotonic()
    return loc


@patch.object(localization, 'cloud_xyz', lambda message: np.zeros((500, 3)))
class HoldTests(unittest.TestCase):
    def test_no_registration_during_hold(self):
        loc = make_localizer(13)
        loc.hold(3.)
        self.assertEqual(loc.update(), (3., 4., math.radians(30.)))
        self.assertEqual(loc._odom.calls, [])
        self.assertEqual(loc.quality, 0.)
        self.assertFalse(loc._recovery_blocked)

    def test_rejected_scan_after_hold_reanchors_with_gyro_turn(self):
        loc = make_localizer(13)
        loc.hold(0.)
        x, y, yaw = loc.update()
        self.assertEqual(loc._odom.__class__, FreshMap)
        self.assertAlmostEqual(math.degrees(yaw), 150.)
        self.assertAlmostEqual(x, 3.)
        self.assertAlmostEqual(y, 4.)
        self.assertFalse(loc._recovery_blocked)
        self.assertEqual(loc.measurement_stamp, (13, 0))
        self.assertGreaterEqual(loc.quality, .2)
        self.assertFalse(loc._post_hold)

    def test_registered_scan_after_hold_restarts_the_map(self):
        loc = make_localizer(13)
        loc._world_lidar0 = loc._last_transform.copy()
        loc._odom = TurnedICP()
        loc.hold(0.)
        x, y, yaw = loc.update()
        self.assertIsInstance(loc._odom, FreshMap)
        self.assertAlmostEqual(math.degrees(yaw), 150.)
        self.assertAlmostEqual(x, 3.)
        self.assertEqual(loc.measurement_stamp, (13, 0))
        self.assertFalse(loc._post_hold)
        np.testing.assert_allclose(loc._world_lidar0 @ loc._odom.last_pose, loc._last_transform)

    def test_first_scan_after_hold_may_span_the_gap(self):
        loc = make_localizer(13)
        odom = loc._odom
        loc._new_odometry = lambda: odom      # keep the rejecting map: no reanchor
        loc.hold(0.)
        loc.update()
        self.assertGreater(odom.calls[0]['max_dt'], 3.)
        self.assertTrue(odom.calls[0]['search'])

    def test_late_scan_after_a_hold_restart_is_not_a_stop(self):
        # 12/16 wall-west-low-g1: the start search delayed the next scan by
        # 1.5 s and the 1 s gap check stopped a correctly restarted localizer.
        loc = make_localizer(13)
        loc._world_lidar0 = loc._last_transform.copy()
        loc._odom = TurnedICP()
        loc.hold(0.)
        loc.update()
        self.assertIsInstance(loc._odom, FreshMap)
        loc._odom = odom = RejectingICP()
        loc.mission.latest().header.stamp.sec = 15
        loc.update()
        self.assertFalse(loc._recovery_blocked)
        self.assertGreater(odom.calls[0]['max_dt'], 3.)
        self.assertFalse(odom.calls[0]['search'])

    def test_without_hold_a_long_gap_still_stops(self):
        loc = make_localizer(13)
        loc.update()
        self.assertTrue(loc._recovery_blocked)
        self.assertEqual(loc._odom.calls[0]['max_dt'], 1.)
        self.assertFalse(loc._odom.calls[0]['search'])

    def test_hold_is_bounded_and_ignores_bad_values(self):
        loc = make_localizer(13)
        loc.hold(float('nan'))
        loc.hold(-1.)
        self.assertFalse(hasattr(loc, '_hold_until'))
        loc.hold(60.)
        self.assertLessEqual(loc._hold_until - time.monotonic(), localization.HOLD_MAX_S)


if __name__ == '__main__':
    unittest.main()
