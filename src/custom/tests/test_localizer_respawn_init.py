"""After a respawn, a first scan with little floor support (taken during the
respawn, e.g. still lying down) must not start the map; a later scan does.
Startup initialization (no respawn) keeps accepting any floor support."""
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch

import numpy as np

from custom import localization, m4_localization
from custom.icp_registration import RegistrationRejected as Rejected
from custom.m4_icp_registration import RegistrationRejected as M4Rejected


def imu():
    return S(header=S(stamp=S(sec=1, nanosec=0), frame_id='pelvis'),
             linear_acceleration=S(x=0., y=0., z=9.81))


def make(module, retries):
    loc = object.__new__(module.Localizer)
    logs = []
    loc.mission = S(latest=lambda *a, **kw: imu(), log=logs.append)
    loc.logs = logs
    loc.backend = 'test'
    loc._anchor = {'pos': [16., 11.], 'yaw_deg': 0.}
    loc._world_lidar0 = None
    if retries is not None:
        loc._respawn_init_retries = retries
    return loc


class RespawnInitTests(unittest.TestCase):
    def check(self, module, rejected):
        points = np.zeros((10, 3))
        with patch.object(module, 'floor_height', return_value=(.72, .07)):
            loc = make(module, module.RESPAWN_INIT_RETRIES)
            with self.assertRaises(rejected):
                loc._initialize(np.eye(4), points)
            self.assertIsNone(loc._world_lidar0)
            # Startup (never respawned) still accepts it.
            start = make(module, None)
            start._initialize(np.eye(4), points)
            self.assertIsNotNone(start._world_lidar0)
            # The retries are bounded: then the low scan is accepted.
            loc._respawn_init_retries = 1
            with self.assertRaises(rejected):
                loc._initialize(np.eye(4), points)
            loc._initialize(np.eye(4), points)
            self.assertAlmostEqual(loc._world_lidar0[2, 3], .72)
        with patch.object(module, 'floor_height', return_value=(.78, .77)):
            loc = make(module, module.RESPAWN_INIT_RETRIES)
            loc._initialize(np.eye(4), points)
            self.assertAlmostEqual(loc._world_lidar0[2, 3], .78)
            self.assertEqual(loc._respawn_init_retries, 0)
            self.assertEqual(loc.floor_quality, .77)

    def test_localization(self):
        self.check(localization, Rejected)

    def test_m4_localization(self):
        self.check(m4_localization, M4Rejected)



class RespawnSkipTests(unittest.TestCase):
    """The first RESPAWN_SKIP_SCANS new scans after a respawn never start the
    map (12/16: inits during the teleport were off by up to 0.32 m / 4.2 deg)."""

    def check(self, module):
        scan = S(header=S(stamp=S(sec=40, nanosec=0), frame_id='lidar_link'))
        loc = object.__new__(module.Localizer)
        loc.mission = S(respawn_count=1, latest=lambda *a, **kw: scan, log=lambda text: None)
        loc._last_respawn_count = 1
        loc._recovery_blocked = False
        loc._world_lidar0 = None
        loc._stamp = None
        loc._attempt_stamp = None
        loc._pose = (16., 11., 0.)
        loc._respawn_skip_scans = module.RESPAWN_SKIP_SCANS
        loc._odom = None
        started = []
        loc._pelvis_lidar = lambda stamp: np.eye(4)

        def initialize(*a):
            started.append(scan.header.stamp.sec)
            raise RuntimeError('stop after the init call')
        loc._initialize = initialize
        loc.quality = 0.
        loc.last_error = ''
        with patch.object(module, 'cloud_xyz', lambda message: np.zeros((500, 3))):
            for sec in range(40, 40 + module.RESPAWN_SKIP_SCANS + 1):
                scan.header.stamp.sec = sec
                loc.update()
                loc.update()          # the same scan again: no extra skip
        self.assertEqual(set(started), {40 + module.RESPAWN_SKIP_SCANS})

    def test_localization(self):
        self.check(localization)

    def test_m4_localization(self):
        self.check(m4_localization)


if __name__ == '__main__':
    unittest.main()
