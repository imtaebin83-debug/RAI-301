#!/usr/bin/env python3

from __future__ import annotations

import sys
import time
from pathlib import Path

from rosgraph_msgs.msg import Clock

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.sensor_mission import Mission
from mission_api import MissionResult, run_standalone  # noqa: E402
from custom.navigation import Navigator


class Mission3(Mission):
    MISSION = 3

    ENTRY = (14.0, 20.125)

    # Public floor bounds: north edge y=20.75 m, each strip is 1.15 m wide.
    # The five published widths can appear in any order. Select the middle
    # of the overlap of each interior strip across every possible prefix.
    # These centers are fixed before a scenario is drawn.
    COURSE = (
        (12.4, 20.125),
        (6.075, 20.125),
        (6.075, 18.425),
        (12.425, 18.425),
        (12.425, 16.650),
        (6.075, 16.650),
        (6.075, 14.850),
        (12.425, 14.850),
        (12.425, 13.075),
        (6.075, 13.075),
        (6.075, 11.375),
        (13.65, 11.375),
    )
    ENTRY_SPEED = .38
    STRAIGHT_SPEED = .28
    CONNECTOR_SPEED = .28
    WAYPOINT_TIMEOUT_S = 300.0

    def _sim_seconds(self):
        clock = self.latest("/clock", Clock, timeout=0.)
        if clock is None:
            return None
        return clock.clock.sec + clock.clock.nanosec * 1e-9

    def _drive_segment(self, timings, move, kind, target, speed, timeout):
        started = time.monotonic()
        sim_started = self._sim_seconds()
        phase = {"kind": kind, "target": target, "speed_limit_mps": speed, "reached": False}
        timings.append(phase)
        try:
            phase["reached"] = move(*target, tolerance=.12, timeout=timeout, speed=speed)
            return phase["reached"]
        finally:
            sim_finished = self._sim_seconds()
            phase["wall_s"] = round(time.monotonic() - started, 3)
            if sim_started is not None and sim_finished is not None:
                phase["sim_s"] = round(sim_finished - sim_started, 3)
            self.log(
                f"[mission3] {kind} to {target} took {phase['wall_s']:.2f}s wall; "
                f"reached={phase['reached']}"
            )

    def run(self) -> MissionResult:
        deadline = time.monotonic() + 600
        timings = []
        try:
            self.begin_mission(3, timeout=15.)
            nav = Navigator(self, None)
            falls = self.gap_falls
            completed = 0
            last_target = None
            failure_reason = ""

            # Other missions may end in the cone or classroom: first traverse
            # public doors instead of drawing a straight line through a wall.
            if not self._drive_segment(
                timings, nav.route_to, "entry", self.ENTRY, self.ENTRY_SPEED,
                min(140., deadline - time.monotonic()),
            ):
                raise RuntimeError("Could not reach cliff entry through public doors")

            previous = self.ENTRY
            for last_target in self.COURSE:
                if self.gap_falls != falls:
                    failure_reason = "public respawn observed"
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    failure_reason = "mission deadline reached"
                    break
                kind = "strip" if previous[1] == last_target[1] else "connector"
                speed = self.STRAIGHT_SPEED if kind == "strip" else self.CONNECTOR_SPEED
                if not self._drive_segment(
                    timings, nav.goto, kind, last_target, speed, min(self.WAYPOINT_TIMEOUT_S, remaining),
                ):
                    failure_reason = f"waypoint not reached ({last_target[0]:.2f}, {last_target[1]:.2f})"
                    break
                completed += 1
                previous = last_target

            reached = not failure_reason
            self.log(
                f"[mission3] route {'complete' if reached else 'stopped'}; "
                f"waypoints={completed}; last_target={last_target}; reason={failure_reason or 'none'}"
            )
            return self.result(
                controller_reached=reached,
                route_waypoints_completed=completed,
                last_target=last_target,
                failure_reason=failure_reason,
                gap_falls=self.gap_falls,
                segment_timings=timings,
            )
        except Exception as exc:
            return self.result(error=str(exc), gap_falls=self.gap_falls, segment_timings=timings)
        finally:
            self.stop()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission3))
