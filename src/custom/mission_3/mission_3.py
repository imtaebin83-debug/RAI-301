#!/usr/bin/env python3

from __future__ import annotations

import math
import os
import sys
import time
from functools import partial
from pathlib import Path

from geometry_msgs.msg import PoseStamped
from rosgraph_msgs.msg import Clock

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.sensor_mission import Mission
from mission_api import MissionResult, run_standalone  # noqa: E402
from custom.navigation import Navigator
from custom.mission_3.command_calibration import MotionCalibration, mid_straight_vx


class Mission3(Mission):
    MISSION = 3

    ENTRY = (14.0, 20.125)
    EXIT = (13.65, 11.375)
    EXIT_HEADING = 0.0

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
        EXIT,
    )
    ENTRY_SPEED = .38
    ENTRY_TIMEOUT_S = 300.0
    STRAIGHT_SPEED = .34
    LONG_STRAIGHT_SPEED = 0.40
    MID_STRAIGHT_SPEED = .44
    LONG_STRAIGHT_MIN_M = 6.0
    COMMAND_HOLD_S = .5
    CONNECTOR_SPEED = .28
    WAYPOINT_TIMEOUT_S = 300.0
    WAYPOINT_RETRIES = 2
    POSE_RECOVERY_S = 4.0
    EXIT_ALIGN_TIMEOUT_S = 60.0
    MIN_RETRY_PROGRESS_M = .10
    RUN_BUDGET_S = 30 * 60
    JUDGE_RESERVE_S = 5.0

    def _course_deadline(self, started):
        deadline_file = os.environ.get("HAIC_RUN_DEADLINE_FILE")
        deadline = started + self.RUN_BUDGET_S
        if deadline_file:
            run_deadline = float(Path(deadline_file).read_text().strip())
            if not math.isfinite(run_deadline):
                raise ValueError("Run deadline must be a finite monotonic time")
            deadline = min(deadline, run_deadline - self.JUDGE_RESERVE_S)
        return deadline

    def _sim_seconds(self):
        clock = self.latest("/clock", Clock, timeout=0.)
        if clock is None:
            return None
        return clock.clock.sec + clock.clock.nanosec * 1e-9

    @staticmethod
    def _observed_distance(nav, target):
        try:
            return math.dist(nav.pose()[:2], target)
        except RuntimeError:
            # Navigator has already stopped on an invalid or stale estimate.
            return None

    def _pose_stamp(self):
        msg = self.latest("/custom/estimated_pose", PoseStamped, timeout=0.)
        if msg is None:
            return (-1, -1)
        stamp = msg.header.stamp
        return stamp.sec, stamp.nanosec

    def _wait_for_observed_distance(self, nav, target, deadline, respawns, *, after_stamp=None):
        nav.stop()
        while self.respawn_count == respawns:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if after_stamp is None or self._pose_stamp() > after_stamp:
                observed = self._observed_distance(nav, target)
                if observed is not None:
                    return observed
            time.sleep(min(.1, remaining))
        return None

    def _goto_with_recovery(self, nav, x, y, *, tolerance, timeout, speed):
        """Bound retries on a healthy advancing pose or a recovered sensor pose."""
        target = (x, y)
        deadline = time.monotonic() + timeout
        respawns = self.respawn_count
        distance = self._observed_distance(nav, target)
        for attempt in range(self.WAYPOINT_RETRIES + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0 or self.respawn_count != respawns:
                return False
            try:
                reached = nav.goto(x, y, tolerance=tolerance, timeout=remaining, speed=speed)
            except RuntimeError as exc:
                if (not str(exc).startswith("Stale localization:")
                        or attempt == self.WAYPOINT_RETRIES
                        or self.respawn_count != respawns):
                    raise
                self.log(f"[mission3] waiting stopped for sensor pose at target {target}")
                until = min(deadline, time.monotonic() + self.POSE_RECOVERY_S)
                distance = self._wait_for_observed_distance(nav, target, until, respawns)
                if distance is None:
                    raise
                self.log(f"[mission3] localization retry {attempt + 1}/{self.WAYPOINT_RETRIES} to {target}")
                continue
            if reached:
                return self.respawn_count == respawns
            if (nav.last_failure != "stalled" or attempt == self.WAYPOINT_RETRIES
                    or self.respawn_count != respawns or distance is None):
                return False
            observed = self._observed_distance(nav, target)
            if observed is None or distance - observed < self.MIN_RETRY_PROGRESS_M:
                return False
            self.log(f"[mission3] stall retry {attempt + 1}/{self.WAYPOINT_RETRIES} to {target}; "
                     f"sensor goal distance {distance:.2f}m -> {observed:.2f}m")
            distance = observed
        return False

    def _goto_exit(self, nav, x, y, *, tolerance, timeout, speed):
        """Finish the corner before following the last floor strip east."""
        target = (x, y)
        started = time.monotonic()
        deadline = started + timeout
        turn_deadline = min(deadline, started + self.EXIT_ALIGN_TIMEOUT_S)
        respawns = self.respawn_count
        for attempt in range(self.WAYPOINT_RETRIES + 1):
            remaining = turn_deadline - time.monotonic()
            if remaining <= 0 or self.respawn_count != respawns:
                return False
            try:
                if not nav.face(self.EXIT_HEADING, timeout=remaining):
                    return False
            except RuntimeError as exc:
                if not str(exc).startswith("Stale localization:") or attempt == self.WAYPOINT_RETRIES:
                    raise
                self.log("[mission3] waiting stopped for fresh pose during exit alignment")
                until = min(turn_deadline, time.monotonic() + self.POSE_RECOVERY_S)
                if self._wait_for_observed_distance(
                    nav, target, until, respawns, after_stamp=self._pose_stamp(),
                ) is None:
                    raise
            else:
                break

        until = min(deadline, time.monotonic() + self.POSE_RECOVERY_S)
        if self._wait_for_observed_distance(
            nav, target, until, respawns, after_stamp=self._pose_stamp(),
        ) is None:
            self.log("[mission3] exit alignment did not receive a newer valid pose")
            return False
        self.log(f"[mission3] exit aligned with a newer valid pose in {time.monotonic() - started:.2f}s")
        remaining = deadline - time.monotonic()
        if remaining <= 0 or self.respawn_count != respawns:
            return False
        return self._goto_with_recovery(nav, x, y, tolerance=tolerance, timeout=remaining, speed=speed)

    def _stamp_command(self, phase, category, now):
        previous, since = self._last_segment_command
        if previous is not None:
            phase[previous] += min(now - since, self.COMMAND_HOLD_S)
        self._last_segment_command = (category, now)

    def cmd_vel(self, vx=0., vy=0., wz=0.):
        phase = getattr(self, "_motion_phase", None)
        if phase is not None:
            category = None
            if vx or vy:
                category = "translation_command_s"
            elif wz:
                category = "turn_command_s"
            now = time.monotonic()
            vx, vy, wz = self._motion_calibration.apply(
                phase["kind"], phase["speed_limit_mps"], now, vx, vy, wz,
            )
            if self._straight_segment is not None and .38 <= vx <= self.LONG_STRAIGHT_SPEED:
                pose = self.latest("/custom/estimated_pose", PoseStamped, timeout=0.)
                clock_s = self._sim_seconds()
                if pose is not None and clock_s is not None and pose.header.frame_id.lstrip("/") == "map":
                    stamp = pose.header.stamp
                    position = pose.pose.position
                    adjusted_vx = mid_straight_vx(
                        vx, vy, wz, position=(position.x, position.y),
                        age_s=clock_s - (stamp.sec + stamp.nanosec * 1e-9),
                        segment=self._straight_segment, base=self.LONG_STRAIGHT_SPEED,
                        cap=self.MID_STRAIGHT_SPEED,
                    )
                    if adjusted_vx > vx:
                        phase["mid_straight_boost_commands"] += 1
                        phase["mid_straight_max_vx_mps"] = round(
                            max(phase["mid_straight_max_vx_mps"], adjusted_vx), 4,
                        )
                        vx = adjusted_vx
            self._stamp_command(phase, category, now)
        return super().cmd_vel(vx, vy, wz)

    def _drive_segment(self, timings, move, kind, target, speed, timeout, *, straight_start=None):
        started = time.monotonic()
        sim_started = self._sim_seconds()
        phase = {"kind": kind, "target": target, "speed_limit_mps": speed, "reached": False}
        timings.append(phase)
        phase.update(turn_command_s=0., translation_command_s=0.)
        self._straight_segment = None
        if straight_start is not None:
            self._straight_segment = (straight_start, *target)
            phase.update(mid_straight_limit_mps=self.MID_STRAIGHT_SPEED,
                         mid_straight_boost_commands=0, mid_straight_max_vx_mps=0.)
        self._last_segment_command = (None, started)
        self._motion_calibration = MotionCalibration()
        self._motion_phase = phase
        try:
            phase["reached"] = move(*target, tolerance=.12, timeout=timeout, speed=speed)
            return phase["reached"]
        finally:
            self._stamp_command(phase, None, time.monotonic())
            self._motion_phase = None
            for category in ("turn_command_s", "translation_command_s"):
                phase[category] = round(phase[category], 3)
            sim_finished = self._sim_seconds()
            phase["wall_s"] = round(time.monotonic() - started, 3)
            if sim_started is not None and sim_finished is not None:
                phase["sim_s"] = round(sim_finished - sim_started, 3)
            self.log(
                f"[mission3] {kind} to {target} took {phase['wall_s']:.2f}s wall; "
                f"reached={phase['reached']}"
            )

    def run(self) -> MissionResult:
        started = time.monotonic()
        timings = []
        try:
            deadline = self._course_deadline(started)
            budget = deadline - started
            if budget <= 0:
                raise TimeoutError("No run time remains for cliff crossing")
            self.log(f"[mission3] available wall time {budget:.2f}s")
            self.begin_mission(3, timeout=min(15., budget))
            nav = Navigator(self, None)
            falls = self.gap_falls
            completed = 0
            last_target = None
            failure_reason = ""

            # Other missions may end in the cone or classroom: first traverse
            # public doors instead of drawing a straight line through a wall.
            entry_budget = min(self.ENTRY_TIMEOUT_S, deadline - time.monotonic())
            if entry_budget <= 0:
                raise TimeoutError("Run deadline reached before cliff entry")
            if not self._drive_segment(
                timings, nav.route_to, "entry", self.ENTRY, self.ENTRY_SPEED, entry_budget,
            ):
                raise RuntimeError("Could not reach cliff entry through public doors")

            goto = partial(self._goto_with_recovery, nav)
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
                straight_start = None
                if kind == "strip" and abs(last_target[0] - previous[0]) >= self.LONG_STRAIGHT_MIN_M:
                    speed = self.LONG_STRAIGHT_SPEED
                    straight_start = previous[0]
                move = goto
                if last_target == self.EXIT:
                    kind = "exit"
                    move = partial(self._goto_exit, nav)
                if not self._drive_segment(
                    timings, move, kind, last_target, speed, min(self.WAYPOINT_TIMEOUT_S, remaining),
                    straight_start=straight_start,
                ):
                    failure_reason = (
                        "run deadline reached" if time.monotonic() >= deadline
                        else f"waypoint not reached ({last_target[0]:.2f}, {last_target[1]:.2f})"
                    )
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
                available_wall_seconds=round(budget, 3),
                segment_timings=timings,
            )
        except Exception as exc:
            return self.result(error=str(exc), gap_falls=self.gap_falls, segment_timings=timings)
        finally:
            self.stop()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission3))
