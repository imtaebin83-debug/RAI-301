"""Exercise M3 stall decisions against a deterministic Navigator double."""
from pathlib import Path
import inspect
from types import SimpleNamespace
from custom.mission_3.mission_3 import Mission3
from custom import navigation
from custom import localization

for obj in (Mission3, navigation, localization):
    source = Path(inspect.getfile(obj)).resolve()
    assert source.is_relative_to(Path.cwd()), source
    print(source)

class Nav:
    def __init__(self, poses, results, mission):
        self.poses = iter(poses)
        self.results = iter(results)
        self.mission = mission
        self.last_failure = ""
        self.timeouts = []

    def pose(self):
        p = next(self.poses, None)
        if p is None:
            raise RuntimeError("Stale localization")
        return (p, 0, 0)

    def stop(self):
        pass

    def goto(self, x, y, *, timeout, **_):
        self.timeouts.append(timeout)
        self.last_failure = next(self.results)
        if self.last_failure == "lost":
            raise RuntimeError("Stale localization: sensor gap")
        if self.last_failure == "respawn":
            self.mission.respawn_count += 1
            self.last_failure = "stalled"
        return self.last_failure == "success"

def check(poses, results, expected, calls, timeout=30, pose_wait=.25):
    mission = SimpleNamespace(respawn_count=0, log=lambda _: None,
                              WAYPOINT_RETRIES=2, MIN_RETRY_PROGRESS_M=.10, POSE_RECOVERY_S=pose_wait,
                              _observed_distance=Mission3._observed_distance)
    nav = Nav(poses, results, mission)
    mission._wait_for_observed_distance = Mission3._wait_for_observed_distance.__get__(mission, type(mission))
    try:
        outcome = Mission3._goto_with_recovery(mission, nav, 0, 0,
                                                tolerance=.12, timeout=timeout, speed=.28)
    except RuntimeError as exc:
        assert str(exc).startswith("Stale localization:")
        outcome = "lost"
    assert outcome is expected and len(nav.timeouts) == calls, nav.timeouts
    assert all(0 < t <= timeout for t in nav.timeouts)
    assert nav.timeouts == sorted(nav.timeouts, reverse=True)

check([1.8], ["success"], True, 1)
check([1.8, 1.02], ["stalled", "success"], True, 2)
check([1.8, 1.0, .5], ["stalled", "stalled", "stalled"], False, 3)
check([1.8, 1.77], ["stalled"], False, 1)
check([1.8, 1.9], ["stalled"], False, 1)
check([1.8, None], ["stalled"], False, 1)
check([None], ["stalled"], False, 1)
check([1.8], ["timeout"], False, 1)
check([1.8], ["respawn"], False, 1)
check([1.8], [], False, 0, timeout=0)
check([1.8, 1.55], ["lost", "success"], True, 2)
check([1.8, None, 1.55], ["lost", "success"], True, 2)
check([1.8, None], ["lost"], "lost", 1, pose_wait=.01)
check([1.8, 1.6, 1.4], ["lost", "lost", "lost"], "lost", 3)
print("14 M3 recovery checks passed")
