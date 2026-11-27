#!/usr/bin/env python3

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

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
    ENTRY = (14.0, 20.125)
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
    FLOOR_BINS_M = ((0.25, 0.55), (0.55, 0.85), (0.85, 1.15),
                    (1.15, 1.45), (1.45, 1.75))
    MIN_FLOOR_POINTS_PER_BIN = 3

    def __init__(self) -> None:
        super().__init__()

    def _floor_profile(self, sensor: RGBD, nav: Navigator, heading: float) -> dict:
        """Measure public RGB-D floor support in a narrow corridor ahead."""
        frame = sensor.frame(timeout=1.0)
        if frame is None:
            return {"available": False, "reason": "no fresh RGB-D frame"}

        _, depth, world, height, valid = frame
        px, py, _ = nav.pose()
        dx = world[:, :, 0] - px
        dy = world[:, :, 1] - py
        forward = math.cos(heading) * dx + math.sin(heading) * dy
        lateral = -math.sin(heading) * dx + math.cos(heading) * dy
        floor = valid & np.isfinite(height) & (np.abs(height) <= 0.10)
        corridor = floor & (forward >= self.FLOOR_BINS_M[0][0]) & (
            forward <= self.FLOOR_BINS_M[-1][1]
        ) & (np.abs(lateral) <= 0.38)
        counts = [
            int(np.count_nonzero(
                floor
                & (forward >= lo) & (forward < hi)
                & (np.abs(lateral) <= 0.38)
            ))
            for lo, hi in self.FLOOR_BINS_M
        ]
        support_points = int(np.count_nonzero(corridor))
        depths = depth[corridor]
        median_depth = float(np.median(depths)) if support_points else None
        return {
            "available": True,
            "floor_bins": counts,
            "support_points": support_points,
            "median_depth_m": round(median_depth, 3) if median_depth is not None else None,
            "continuous": all(count >= self.MIN_FLOOR_POINTS_PER_BIN for count in counts),
        }

    @staticmethod
    def _densify(route, start, max_step=0.75):
        """Keep RGB-D floor checks close enough to guard each route segment."""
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

            # If an evaluator placed G1 at the published entrance, start there.
            # Otherwise walk from the observed current pose to the entrance.
            route = list(self.COURSE)
            if math.hypot(x - self.START[0], y - self.START[1]) > 0.75:
                route.insert(0, self.ENTRY)
            route = self._densify(route, (x, y))
            self.log(f"[mission3] sensor-checked route segments={len(route)}")

            deadline = time.monotonic() + 600
            for last_target in route:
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
                if abs(angle_error) > 0.45:
                    if not nav.face(heading, timeout=min(12.0, remaining)):
                        failure_reason = "could not align before RGB-D floor check"
                        break

                # Do not cross a gap-adjacent segment unless depth confirms a
                # continuous floor corridor immediately ahead.
                profile = self._floor_profile(sensor, nav, heading)
                sample = {
                    "target": [round(last_target[0], 3), round(last_target[1], 3)],
                    "pose": [round(v, 3) for v in nav.pose()],
                    **profile,
                }
                sensor_samples.append(sample)
                self.log(
                    f"[mission3] floor target={sample['target']} "
                    f"bins={profile.get('floor_bins')} "
                    f"points={profile.get('support_points')} "
                    f"continuous={profile.get('continuous')}"
                )
                if not profile.get("available") or not profile.get("continuous"):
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
                    speed=0.22,
                ):
                    failure_reason = f"waypoint not reached ({last_target[0]:.2f}, {last_target[1]:.2f})"
                    break
                completed += 1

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
