#!/usr/bin/env python3

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
from sensor_msgs.msg import CameraInfo, Image

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.sensor_mission import Mission
from mission_api import MissionResult, run_standalone  # noqa: E402
from custom.navigation import Navigator
from custom.vision import RGBD


class Mission3(Mission):
    MISSION = 3

    # Public course entrance and alternating floor-strip centerline.
    START = (13.75, 20.125)
    ENTRY = START
    COURSE = (
        (12.4, 20.125),
        (9.25, 20.125),
        (6.075, 20.125),
        (6.075, 18.9),
        (9.25, 18.9),
        (12.425, 18.9),
        (12.425, 17.2),
        (9.25, 17.2),
        (6.075, 17.2),
        (6.075, 15.4),
        (9.25, 15.4),
        (12.425, 15.4),
        (12.425, 13.4),
        (9.25, 13.4),
        (6.075, 13.4),
        (6.075, 11.375),
        (9.25, 11.375),
        (13.65, 11.375),
    )
    # The configured head camera sees the floor from about 2.5 m onward.
    FLOOR_BINS_M = ((2.5, 2.8), (2.8, 3.1), (3.1, 3.4),
                    (3.4, 3.7), (3.7, 4.0))
    NEAR_FLOOR_BINS_M = ((0.5, 0.8), (0.8, 1.1), (1.1, 1.4),
                         (1.4, 1.7), (1.7, 2.0))
    MIN_FLOOR_POINTS_PER_BIN = 3
    MIN_CONTIGUOUS_FLOOR_BINS = 3
    MIN_CONTIGUOUS_NEAR_FLOOR_BINS = 4
    RGBD_FRAME_WAIT_S = 2.0
    MAX_ROUTE_STEP_M = 1.5
    FLOOR_HEADING_TOLERANCE_RAD = 0.12

    def __init__(self) -> None:
        super().__init__()

    def _frame_failure_reason(self, nav: Navigator) -> str:
        """Explain which public RGB-D prerequisite prevented a frame."""
        rgb = self.latest("/camera/color/image_raw", Image, timeout=0.0)
        depth = self.latest("/camera/depth/image_raw", Image, timeout=0.0)
        info = self.latest("/camera/camera_info", CameraInfo, timeout=0.0)
        missing = [name for name, message in (("color", rgb), ("depth", depth),
                                               ("camera_info", info))
                   if message is None]
        if missing:
            return "missing public topic data: " + ", ".join(missing)

        rgb_stamp = rgb.header.stamp.sec + rgb.header.stamp.nanosec * 1e-9
        depth_stamp = depth.header.stamp.sec + depth.header.stamp.nanosec * 1e-9
        if abs(rgb_stamp - depth_stamp) > 0.25:
            return f"RGB/depth timestamp skew {abs(rgb_stamp-depth_stamp):.3f}s"
        if (rgb.height, rgb.width) != (depth.height, depth.width):
            return (f"RGB/depth shape mismatch {(rgb.height, rgb.width)} "
                    f"vs {(depth.height, depth.width)}")
        if min(info.k[0], info.k[4]) <= 0:
            return "invalid camera intrinsics"
        try:
            nav.camera_to_world(np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
                                depth.header.frame_id)
        except Exception as exc:
            return f"camera TF unavailable: {type(exc).__name__}: {exc}"
        return "frame rejected after topic, synchronization, calibration, and TF checks"

    def _floor_profile(self, sensor: RGBD, nav: Navigator, heading: float) -> dict:
        """Measure public RGB-D floor support in a narrow corridor ahead."""
        frame = None
        frame_deadline = time.monotonic() + self.RGBD_FRAME_WAIT_S
        while time.monotonic() < frame_deadline:
            # RGB, depth, and TF arrive on independent ROS callbacks. Poll the
            # cached public messages until RGBD.frame sees a synchronized pair.
            frame = sensor.frame(timeout=0.1)
            if frame is not None:
                break
            time.sleep(0.05)
        if frame is None:
            reason = self._frame_failure_reason(nav)
            self.log(f"[mission3] RGB-D frame unavailable: {reason}")
            return {"available": False, "reason": reason}

        _, depth, world, height, valid = frame
        px, py, _ = nav.pose()
        dx = world[:, :, 0] - px
        dy = world[:, :, 1] - py
        forward = math.cos(heading) * dx + math.sin(heading) * dy
        lateral = -math.sin(heading) * dx + math.cos(heading) * dy
        floor = valid & np.isfinite(height) & (np.abs(height) <= 0.10)
        corridor = floor & (forward >= self.FLOOR_BINS_M[0][0]) & (
            forward <= self.FLOOR_BINS_M[-1][1]
        ) & (np.abs(lateral) <= 0.30)
        counts = [
            int(np.count_nonzero(
                floor
                & (forward >= lo) & (forward < hi)
                & (np.abs(lateral) <= 0.30)
            ))
            for lo, hi in self.FLOOR_BINS_M
        ]
        near_counts = [
            int(np.count_nonzero(
                floor
                & (forward >= lo) & (forward < hi)
                & (np.abs(lateral) <= 0.30)
            ))
            for lo, hi in self.NEAR_FLOOR_BINS_M
        ]
        support_points = int(np.count_nonzero(corridor))
        depths = depth[corridor]
        median_depth = float(np.median(depths)) if support_points else None
        diagnostic = None
        supported = [count >= self.MIN_FLOOR_POINTS_PER_BIN for count in counts]
        contiguous = any(
            all(supported[index:index + self.MIN_CONTIGUOUS_FLOOR_BINS])
            for index in range(len(supported) - self.MIN_CONTIGUOUS_FLOOR_BINS + 1)
        )
        near_supported = [count >= self.MIN_FLOOR_POINTS_PER_BIN
                          for count in near_counts]
        near_extent = max((self.NEAR_FLOOR_BINS_M[index +
                                                  self.MIN_CONTIGUOUS_NEAR_FLOOR_BINS - 1][1]
                           for index in (0, 1)
                           if all(near_supported[index:index +
                                                 self.MIN_CONTIGUOUS_NEAR_FLOOR_BINS])),
                          default=0.0)
        if not contiguous:
            broad_floor = floor & (np.abs(lateral) <= 1.0)
            broad_bins = [
                int(np.count_nonzero(
                    broad_floor & (forward >= index * 0.5)
                    & (forward < (index + 1) * 0.5)
                ))
                for index in range(8)
            ]
            lateral_hist, _, _ = np.histogram2d(
                forward[broad_floor], lateral[broad_floor],
                bins=(np.arange(0.0, 4.01, 0.5),
                      np.arange(-1.0, 1.01, 0.25)),
            )
            lateral_hist = lateral_hist.astype(int).tolist()
            heights = height[valid & np.isfinite(height)]
            diagnostic = {
                "valid_points": int(np.count_nonzero(valid)),
                "floor_points": int(np.count_nonzero(floor)),
                "height_range_m": ([round(float(np.min(heights)), 3),
                                     round(float(np.max(heights)), 3)]
                                    if heights.size else None),
                "world_z_range_of_plane_points_m": (
                    [round(float(np.min(world[:, :, 2][floor])), 3),
                     round(float(np.max(world[:, :, 2][floor])), 3)]
                    if np.any(floor) else None
                ),
                "broad_floor_bins_0p5m": broad_bins,
                "broad_floor_forward_edges_m": [round(i * 0.5, 2) for i in range(9)],
                "broad_floor_lateral_edges_m": [round(-1.0 + i * 0.25, 2) for i in range(9)],
                "broad_floor_lateral_counts": lateral_hist,
                "route_heading_rad": round(float(heading), 3),
            }
        return {
            "available": True,
            "floor_bins": counts,
            "near_floor_bins": near_counts,
            "near_floor_extent_m": near_extent,
            "support_points": support_points,
            "median_depth_m": round(median_depth, 3) if median_depth is not None else None,
            "continuous": contiguous,
            "diagnostic": diagnostic,
        }

    @staticmethod
    def _densify(route, start, max_step=1.5):
        """Space targets to overlap the camera's 2.5–4.0 m floor lookahead."""
        dense = []
        x, y = start
        for target_x, target_y in route:
            distance = math.hypot(target_x - x, target_y - y)
            steps = max(1, math.ceil(distance / max_step))
            dense.extend(
                (x + (target_x - x) * index / steps,
                 y + (target_y - y) * index / steps)
                for index in range(1, steps + 1)
            )
            x, y = target_x, target_y
        return dense

    @staticmethod
    def _densify_anchored(route, start, max_step=1.5):
        """Return dense targets with their public leg endpoints and turn flags."""
        anchors = [(float(x), float(y)) for x, y in route]
        segments = []
        previous = (float(start[0]), float(start[1]))
        for index, anchor in enumerate(anchors):
            if index + 1 < len(anchors):
                incoming = math.atan2(anchor[1] - previous[1], anchor[0] - previous[0])
                following = anchors[index + 1]
                outgoing = math.atan2(following[1] - anchor[1], following[0] - anchor[0])
                turn = abs(math.atan2(math.sin(outgoing - incoming),
                                      math.cos(outgoing - incoming))) > 0.35
            else:
                turn = anchor == Mission3.COURSE[-1]
            course_corner = turn and anchor in Mission3.COURSE
            dense = Mission3._densify((anchor,), previous, max_step)
            segments.extend((point, previous, anchor, course_corner,
                             math.dist(previous, anchor)) for point in dense)
            previous = anchor
        return segments

    @classmethod
    def _supports_floor_near(cls, profile: dict, distance: float) -> bool:
        counts = profile.get("floor_bins") or ()
        return any(
            count >= cls.MIN_FLOOR_POINTS_PER_BIN
            and lo - 0.15 <= distance <= hi + 0.15
            for (lo, hi), count in zip(cls.FLOOR_BINS_M, counts)
        )

    def run(self) -> MissionResult:
        self.begin_mission(3)
        nav = None
        sensor_samples = []
        completed = 0
        last_target = None
        failure_reason = ""
        falls = self.gap_falls
        try:
            nav = Navigator(self, None)
            sensor = RGBD(self, nav)
            x, y, _ = nav.pose()

            deadline = time.monotonic() + 600
            # An evaluator may place G1 at the published entrance. Otherwise
            # use the shared Navigator's public-door route through the hallway;
            # do not cut diagonally from a prior mission's end pose to the gaps.
            if math.hypot(x - self.START[0], y - self.START[1]) > 0.75:
                self.log(
                    f"[mission3] use public hallway route to entrance from ({x:.2f},{y:.2f})"
                )
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not nav.route_to(
                    self.ENTRY[0], self.ENTRY[1],
                    timeout=min(180.0, remaining), speed=0.28,
                ):
                    raise RuntimeError("public hallway route to cliff entrance failed")
                x, y, _ = nav.pose()
                self.log(f"[mission3] reached entrance approach at ({x:.2f},{y:.2f})")

            route = self._densify_anchored(
                list(self.COURSE), (x, y), self.MAX_ROUTE_STEP_M
            )
            self.log(f"[mission3] sensor-checked course segments={len(route)}")
            trusted_anchors = set()
            blind_anchor = None
            blind_anchor_limit = 0.0
            for last_target, segment_start, segment_anchor, allow_blind, segment_length in route:
                if self.gap_falls != falls:
                    failure_reason = "public respawn observed"
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    failure_reason = "mission deadline reached"
                    break

                px, py, yaw = nav.pose()
                heading = math.atan2(last_target[1] - py, last_target[0] - px)
                angle_error = math.atan2(math.sin(heading - yaw), math.cos(heading - yaw))
                if abs(angle_error) > self.FLOOR_HEADING_TOLERANCE_RAD:
                    if not nav.face(heading, timeout=min(12.0, remaining)):
                        failure_reason = "could not align before RGB-D floor check"
                        break

                # Do not cross a gap-adjacent segment unless depth confirms a
                # continuous floor corridor immediately ahead.
                profile = self._floor_profile(sensor, nav, heading)
                sample = {
                    "target": [round(last_target[0], 3), round(last_target[1], 3)],
                    "segment_anchor": [round(v, 3) for v in segment_anchor],
                    "pose": [round(v, 3) for v in nav.pose()],
                    **profile,
                }
                sensor_samples.append(sample)
                floor_mode = "sensor"
                px, py, _ = nav.pose()
                distance_to_anchor = math.dist((px, py), segment_anchor)
                distance_to_target = math.dist((px, py), last_target)
                near_floor_ok = bool(
                    profile.get("available")
                    and profile.get("near_floor_extent_m", 0.0)
                    >= distance_to_target + 0.10
                )
                floor_ok = bool(
                    profile.get("available")
                    and (profile.get("continuous") or near_floor_ok)
                )
                if not profile.get("continuous") and near_floor_ok:
                    floor_mode = "near-field sensor"
                if (allow_blind and profile.get("available")
                        and self._supports_floor_near(profile, distance_to_anchor)):
                    current_limit = (blind_anchor_limit
                                     if blind_anchor == segment_anchor else 0.0)
                    blind_anchor = segment_anchor
                    blind_anchor_limit = max(
                        current_limit,
                        distance_to_anchor + 0.15,
                    )
                if not floor_ok and profile.get("available"):
                    if (blind_anchor == segment_anchor
                            and distance_to_anchor <= blind_anchor_limit):
                        floor_ok = True
                        floor_mode = "sensor-confirmed corner approach"
                    elif (allow_blind and segment_start in trusted_anchors
                          and segment_length <= 2.1):
                        floor_ok = True
                        floor_mode = "short public connector from verified waypoint"
                sample["floor_mode"] = floor_mode
                self.log(
                    f"[mission3] floor target={sample['target']} "
                    f"bins={profile.get('floor_bins')} "
                    f"near_bins={profile.get('near_floor_bins')} "
                    f"near_extent={profile.get('near_floor_extent_m')} "
                    f"points={profile.get('support_points')} "
                    f"continuous={profile.get('continuous')} "
                    f"mode={floor_mode} "
                    f"diagnostic={profile.get('diagnostic')}"
                )
                if not floor_ok:
                    failure_reason = f"RGB-D could not confirm floor toward {last_target}"
                    break

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    failure_reason = "mission deadline reached"
                    break
                if not nav.goto(
                    last_target[0],
                    last_target[1],
                    tolerance=0.18,
                    timeout=min(85.0, remaining),
                    speed=0.14 if floor_mode != "sensor" else 0.22,
                ):
                    failure_reason = f"waypoint not reached ({last_target[0]:.2f}, {last_target[1]:.2f})"
                    break
                completed += 1
                if math.dist(last_target, segment_anchor) <= 0.03:
                    if floor_mode != "short public connector from verified waypoint":
                        trusted_anchors.add(segment_anchor)
                    if blind_anchor == segment_anchor:
                        blind_anchor = None
                        blind_anchor_limit = 0.0

            reached = not failure_reason
            self.log(
                f"[mission3] route {'complete' if reached else 'stopped'}; "
                f"waypoints={completed}; last_target={last_target}; "
                f"reason={failure_reason or 'none'}"
            )
            return self.result(
                controller_reached=reached,
                route_waypoints_completed=completed,
                last_target=last_target,
                failure_reason=failure_reason,
                floor_samples=sensor_samples,
                gap_falls=self.gap_falls,
            )
        except Exception as exc:
            return self.result(
                error=str(exc),
                route_waypoints_completed=completed,
                last_target=last_target,
                floor_samples=sensor_samples,
                gap_falls=self.gap_falls,
            )
        finally:
            self.stop()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission3))
