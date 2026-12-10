"""Exercise the M3 exit transition with deterministic public poses."""
from types import SimpleNamespace
from custom.mission_3.mission_3 import Mission3

class Nav:
    def __init__(self, mission, turns):
        self.mission = mission
        self.turns = iter(turns)
        self.calls = []

    def face(self, yaw, *, timeout):
        self.calls.append("face")
        assert yaw == 0 and timeout > 0
        event = next(self.turns)
        if event == "lost":
            raise RuntimeError("Stale localization: test gap")
        if event == "respawn":
            self.mission.respawn_count += 1
        return event != "timeout"

    def pose(self):
        self.calls.append("pose")
        return (6.075, 11.375, 0.)

    def stop(self):
        self.calls.append("stop")

def check(turns, observed_stamps, expected, forwards, timeout=30.):
    stamps = iter(observed_stamps)
    mission = SimpleNamespace(respawn_count=0, WAYPOINT_RETRIES=2, POSE_RECOVERY_S=.02,
                              EXIT_ALIGN_TIMEOUT_S=60., EXIT_HEADING=0., log=lambda _: None,
                              _pose_stamp=lambda: next(stamps, (1, 0)),
                              _observed_distance=Mission3._observed_distance)
    mission._wait_for_observed_distance = Mission3._wait_for_observed_distance.__get__(mission, type(mission))
    nav = Nav(mission, turns)

    def forward(navigator, x, y, *, tolerance, timeout, speed):
        assert navigator is nav and x == 13.65 and y == 11.375 and timeout > 0 and speed == .34
        nav.calls.append("forward")
        return True

    mission._goto_with_recovery = forward
    try:
        result = Mission3._goto_exit(mission, nav, 13.65, 11.375, tolerance=.12, timeout=timeout, speed=.34)
    except RuntimeError as exc:
        assert str(exc).startswith("Stale localization:")
        result = "lost"
    assert result is expected and nav.calls.count("forward") == forwards, nav.calls
    if forwards:
        assert nav.calls[-3:] == ["stop", "pose", "forward"], nav.calls

check(["ok"], [(1, 0), (2, 0)], True, 1)
check(["ok"], [(1, 0), (1, 0)], False, 0)
check(["ok"], [(2, 0), (1, 0)], False, 0)
check(["lost", "ok"], [(1, 0), (2, 0), (2, 0), (3, 0)], True, 1)
check(["lost"], [(1, 0)], "lost", 0)
check(["respawn"], [(1, 0), (2, 0)], False, 0)
check(["timeout"], [], False, 0)
check([], [], False, 0, timeout=0)
print("8 M3 exit guard checks passed")
