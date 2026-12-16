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
from custom.navigation import Navigator, wrap
from custom.mission_3.command_calibration import MotionCalibration, aligned_straight_vx
from custom.mission_3.rolling_corner import RollingCorner
from custom.mission_3.entry_approach import CONE_DOOR_X, CONE_DOOR_Y, entry_mode, limit_entry_velocity


class Mission3(Mission):
    MISSION = 3

    # Settle and turn in the public corridor before crossing the cliff entrance.
    ENTRY = (14.45, 20.125)
    EXIT = (13.65, 11.375)
    EXIT_HEADING = 0.0
    FIRST_STRIP_CHECKPOINT_X = 12.4

    # Public floor bounds: north edge y=20.75 m, each strip is 1.15 m wide.
    # The five published widths can appear in any order. Select the middle
    # of the overlap of each interior strip across every possible prefix.
    # These centers are fixed before a scenario is drawn.
    COURSE = (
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
    FAST_STRAIGHT_SPEED = .44
    ADAPTIVE_STRAIGHT_BRAKING = False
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

    def _roll_corner(self, nav, corner, x, y, *, tolerance, timeout, speed,
                     pose_reader=None, entry_alignment=False):
        deadline = time.monotonic() + timeout
        observe = nav.pose if pose_reader is None else pose_reader
        respawns = self.respawn_count
        phase = self._motion_phase
        phase.update(rolling_status="attempted", moving_turn_commands=0, corner_stop_commands=0)
        best = -math.inf
        best_entry_heading_error = math.inf
        progress_at = time.monotonic()
        while time.monotonic() < deadline and self.respawn_count == respawns:
            try:
                pose = observe()
            except RuntimeError:
                reason = "localization interrupted"
                break
            along, reason, command = corner.command(*pose, speed)
            now = time.monotonic()
            if reason == "complete":
                phase["rolling_status"] = "blended"
                return True
            if command is None:
                break
            vx, vy, wz = command
            if along > best + .05:
                best, progress_at = along, now
            if entry_alignment and not (vx or vy) and wz:
                # The cone-room approach starts facing away from the entrance.
                # A reducing yaw error is progress even while XY is stationary.
                heading_error = abs(wrap(pose[2] - corner.in_heading))
                if heading_error < best_entry_heading_error - .05:
                    best_entry_heading_error, progress_at = heading_error, now
            if now - progress_at > 3.5:
                reason = "insufficient corner progress"
                break
            if reason == "arc":
                if vx > .02 and abs(wz) > .10:
                    phase["moving_turn_commands"] += 1
                if not (vx or vy or wz):
                    phase["corner_stop_commands"] += 1
            self.cmd_vel(vx, vy, wz)
            time.sleep(.06)
        else:
            nav.stop()
            return False

        nav.stop()
        phase["rolling_status"] = "fallback"
        phase["rolling_reason"] = reason
        self.log(f"[mission3] rolling corner fallback at {(x, y)}: {reason}")
        remaining = deadline - time.monotonic()
        if remaining <= 0. or self.respawn_count != respawns:
            return False
        return self._goto_with_recovery(nav, x, y, tolerance=tolerance, timeout=remaining, speed=speed)

    def _entry_corner_pose(self, nav, target, deadline, respawns):
        try:
            return nav.pose()
        except RuntimeError:
            phase = self._motion_phase
            if phase["entry_pose_reobservations"] >= 2:
                raise
            phase["entry_pose_reobservations"] += 1
            until = min(deadline, time.monotonic() + .85)
            if self._wait_for_observed_distance(
                nav, target, until, respawns, after_stamp=self._pose_stamp(),
            ) is None:
                raise
            return nav.pose()

    def _approach_entry(self, nav, x, y, *, tolerance, timeout, speed):
        deadline = time.monotonic() + timeout
        goal = (x, y)
        respawns = self.respawn_count
        phase = self._motion_phase
        phase.update(entry_peak_forward_mps=0., entry_internal_stop_commands=0,
                     entry_door_crossing=None, entry_pose_reobservations=0)
        try:
            pose = nav.pose()
        except RuntimeError:
            pose = None
        mode = entry_mode(*pose[:2]) if pose is not None else "public_door_fallback"
        phase["entry_route"] = mode
        phase["entry_stage"] = mode

        if mode == "cone_door":
            # One continuous southbound leg through the published opening, then west.
            corner_xy = (CONE_DOOR_X, y)
            corner = RollingCorner((CONE_DOOR_X, pose[1]), corner_xy, goal)
            reached_corner = self._roll_corner(
                nav, corner, *corner_xy, tolerance=tolerance,
                timeout=min(30., max(0., deadline-time.monotonic())), speed=speed,
                pose_reader=partial(self._entry_corner_pose, nav, corner_xy, deadline, respawns),
                entry_alignment=True,
            )
            phase["entry_corner_status"] = phase.pop("rolling_status")
            phase["entry_stage"] = "direct_corridor" if reached_corner else "public_door_fallback"

        remaining = deadline - time.monotonic()
        if remaining <= 0. or self.respawn_count != respawns:
            self.stop()
            return False
        if phase["entry_stage"] == "direct_corridor":
            if self._goto_with_recovery(nav, *goal, tolerance=tolerance, timeout=remaining, speed=speed):
                return True

        phase["entry_stage"] = "public_door_fallback"
        remaining = deadline - time.monotonic()
        if remaining <= 0. or self.respawn_count != respawns:
            self.stop()
            return False
        if mode != "public_door_fallback":
            phase["entry_route_fallback"] = True
        return nav.route_to(*goal, tolerance=tolerance, timeout=remaining, speed=self.ENTRY_SPEED)

    def _entry_command(self, phase, vx, vy, wz):
        pose = self.latest("/custom/estimated_pose", PoseStamped, timeout=0.)
        clock_s = self._sim_seconds()
        xy = None
        if pose is not None and clock_s is not None and pose.header.frame_id.lstrip("/") == "map":
            stamp = pose.header.stamp
            age = clock_s - (stamp.sec + stamp.nanosec * 1e-9)
            position = pose.pose.position
            if 0. <= age <= .50 and math.isfinite(position.x) and math.isfinite(position.y):
                xy = (position.x, position.y)
        through_door = phase["entry_stage"] == "cone_door"
        vx, vy = limit_entry_velocity(
            vx, vy, wz, xy=xy, goal=phase["target"], crossing_cone_door=through_door,
            base=self.ENTRY_SPEED, cap=self.FAST_STRAIGHT_SPEED,
        )
        phase["entry_peak_forward_mps"] = round(max(phase["entry_peak_forward_mps"], vx), 4)
        if xy is not None:
            if through_door and phase["entry_door_crossing"] is None and xy[1] <= CONE_DOOR_Y and vx > 0.:
                phase["entry_door_crossing"] = {"estimated_xy": [round(v, 3) for v in xy],
                                                "forward_command_mps": round(vx, 4)}
            if not (vx or vy or wz) and math.dist(xy, phase["target"]) > .24:
                phase["entry_internal_stop_commands"] += 1
        return vx, vy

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

    def _stamp_command(self, phase, category, now, *, near_cap=False):
        previous, was_near_cap, since = self._last_segment_command
        held = min(now - since, self.COMMAND_HOLD_S)
        if previous is not None:
            phase[previous] += held
        if was_near_cap:
            phase["near_cap_command_s"] += held
        self._last_segment_command = (category, near_cap, now)

    def _straight_command(self, phase, vx, vy, wz):
        pose = self.latest("/custom/estimated_pose", PoseStamped, timeout=0.)
        clock_s = self._sim_seconds()
        if pose is None or clock_s is None or pose.header.frame_id.lstrip("/") != "map":
            return vx
        stamp = pose.header.stamp
        if not 0. <= clock_s - (stamp.sec + stamp.nanosec * 1e-9) <= .50:
            return vx
        p, q = pose.pose.position, pose.pose.orientation
        if not all(math.isfinite(v) for v in (p.x, p.y, q.x, q.y, q.z, q.w)):
            return vx
        start_x, end_x, center_y = self._straight_segment
        direction = 1. if end_x > start_x else -1.
        along = direction * (p.x - start_x)
        lateral = p.y - center_y
        yaw = math.atan2(2. * (q.w * q.z + q.x * q.y), 1. - 2. * (q.y * q.y + q.z * q.z))
        yaw_error = wrap(yaw - (0. if direction > 0. else math.pi))
        adjusted_vx = aligned_straight_vx(
            vx, vy, wz, along=along, length=abs(end_x - start_x),
            lateral=lateral, yaw_error=yaw_error, base=self.LONG_STRAIGHT_SPEED,
            cap=self.FAST_STRAIGHT_SPEED, adaptive=phase["adaptive_braking"],
        )
        if adjusted_vx >= self.FAST_STRAIGHT_SPEED - .005:
            phase["last_near_cap_remaining_m"] = round(abs(end_x - start_x) - along, 3)
        if adjusted_vx > vx:
            phase["fast_straight_commands"] += 1
            key = "alignment_peak_vx_mps" if along < 1. else "middle_peak_vx_mps"
            phase[key] = round(max(phase[key], adjusted_vx), 4)
        checkpoint = phase.get("pass_through_x_m")
        if checkpoint is not None and abs(lateral) <= .20:
            if abs(p.x - checkpoint) <= .25 and not (vx or vy or wz):
                phase["checkpoint_stop_commands"] += 1
            if phase["pass_through"] is None and direction * (p.x - checkpoint) >= 0. and vx > 0.:
                phase["pass_through"] = {"estimated_xy": [round(p.x, 3), round(p.y, 3)],
                                         "forward_command_mps": round(adjusted_vx, 4)}
        return adjusted_vx

    def cmd_vel(self, vx=0., vy=0., wz=0.):
        phase = getattr(self, "_motion_phase", None)
        if phase is not None:
            category = "translation_command_s" if vx or vy else "turn_command_s" if wz else None
            now = time.monotonic()
            straight = self._straight_segment is not None
            vx, vy, wz = self._motion_calibration.apply(
                phase["kind"], phase["speed_limit_mps"], now, vx, vy, wz, restart=not straight,
            )
            if straight:
                vx = self._straight_command(phase, vx, vy, wz)
            elif phase.get("entry_stage") in ("cone_door", "direct_corridor"):
                vx, vy = self._entry_command(phase, vx, vy, wz)
            self._stamp_command(
                phase, category, now, near_cap=straight and vx >= self.FAST_STRAIGHT_SPEED - .005,
            )
        return super().cmd_vel(vx, vy, wz)

    def _align_at_waypoint(self, nav, previous, target, deadline):
        heading = math.atan2(target[1] - previous[1], target[0] - previous[0])
        until = min(deadline, time.monotonic() + 24.)
        try:
            while time.monotonic() < until:
                px, py, yaw = nav._observed_pose(until)
                error = wrap(heading - yaw)
                dx, dy = previous[0] - px, previous[1] - py
                distance = math.hypot(dx, dy)
                if abs(error) <= .14 and distance <= .16:
                    self.stop()
                    time.sleep(.25)
                    return True
                if distance > .22 or abs(error) <= .14:
                    # Recenter on the strip before continuing the turn.
                    vx = math.cos(yaw) * dx + math.sin(yaw) * dy
                    vy = -math.sin(yaw) * dx + math.cos(yaw) * dy
                    self.cmd_vel(max(-.12, min(.12, vx)), max(-.12, min(.12, vy)), 0.)
                else:
                    self.cmd_vel(0., 0., max(-.22, min(.22, .9 * error)))
                time.sleep(.06)
            return False
        finally:
            self.stop()

    def _drive_segment(self, timings, move, kind, target, speed, timeout, *,
                       straight_start=None, checkpoint=None):
        started = time.monotonic()
        sim_started = self._sim_seconds()
        phase = {"kind": kind, "target": target, "speed_limit_mps": speed, "reached": False}
        timings.append(phase)
        phase.update(turn_command_s=0., translation_command_s=0.)
        self._straight_segment = None
        if straight_start is not None:
            self._straight_segment = (straight_start, *target)
            phase.update(fast_straight_limit_mps=self.FAST_STRAIGHT_SPEED,
                         fast_straight_commands=0, alignment_peak_vx_mps=0., middle_peak_vx_mps=0.,
                         near_cap_command_s=0., last_near_cap_remaining_m=None,
                         adaptive_braking=self.ADAPTIVE_STRAIGHT_BRAKING and kind == "strip")
        if checkpoint is not None:
            phase.update(pass_through_x_m=checkpoint, pass_through=None, checkpoint_stop_commands=0)
        self._last_segment_command = (None, False, started)
        self._motion_calibration = MotionCalibration()
        self._motion_phase = phase
        try:
            phase["reached"] = move(*target, tolerance=.12, timeout=timeout, speed=speed)
            if checkpoint is not None and phase["pass_through"] is None:
                self.log("[mission3] first strip checkpoint was not observed under a forward command")
                phase["reached"] = False
            return phase["reached"]
        finally:
            self._stamp_command(phase, None, time.monotonic())
            self._motion_phase = None
            for category in ("turn_command_s", "translation_command_s"):
                phase[category] = round(phase[category], 3)
            if straight_start is not None:
                phase["near_cap_command_s"] = round(phase["near_cap_command_s"], 3)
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
                timings, partial(self._approach_entry, nav), "entry", self.ENTRY,
                self.FAST_STRAIGHT_SPEED, entry_budget,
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
                if not self._align_at_waypoint(nav, previous, last_target, deadline):
                    failure_reason = f"could not turn inside the waypoint at {previous}"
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
                # Settle at each strip end before turning across the next
                # connector. The sensor gait has a different stop transient.
                if not self._drive_segment(
                    timings, move, kind, last_target, speed, min(self.WAYPOINT_TIMEOUT_S, remaining),
                    straight_start=straight_start,
                    checkpoint=self.FIRST_STRIP_CHECKPOINT_X if previous == self.ENTRY else None,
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
            self.log(f'[mission3] incomplete: {exc}')
            return self.result(error=str(exc), gap_falls=self.gap_falls, segment_timings=timings)
        finally:
            self.stop()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission3))
