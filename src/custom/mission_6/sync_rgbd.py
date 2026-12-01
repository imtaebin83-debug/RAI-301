"""Mission 6 observation timestamps and pose association."""

import json
import math
import os
from pathlib import Path
import time

import numpy as np

from custom.vision import RGBD


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def pose_xy_yaw(transform):
    return (float(transform[0, 3]), float(transform[1, 3]),
            math.atan2(transform[1, 0], transform[0, 0]))


def body_xy(ball, pose):
    x, y, yaw = pose
    dx, dy = ball[0] - x, ball[1] - y
    return math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy


class SoccerRGBD(RGBD):
    def __init__(self, mission, nav):
        super().__init__(mission, nav)
        self.trace_path = os.getenv("RAI_M6_SYNC_TRACE")
        self.rows = []
        self.projection = None

    def _project_depth(self, points, depth_header, rgb_header):
        world = super()._project_depth(points, depth_header, rgb_header)
        if self.trace_path:
            secs, nanos = self.nav.localizer._stamp
            self.projection = (
                stamp_ns(depth_header.stamp), stamp_ns(rgb_header.stamp),
                secs * 1_000_000_000 + nanos, pose_xy_yaw(self.nav.localizer.T_world_pelvis)
            )
        return world

    def event(self, kind, **values):
        if self.trace_path:
            self.rows.append({"kind": kind, "wall_monotonic": time.monotonic(), **values})

    def frame_event(self, pose, ball, relative, steady):
        if self.projection is None or not self.trace_path:
            return
        depth, rgb, projected_at, projected_pose = self.projection
        secs, nanos = self.nav.localizer._stamp
        sampled_at = secs * 1_000_000_000 + nanos
        reference = body_xy(ball, projected_pose) if ball is not None else None
        self.event("observation", depth_ns=depth, rgb_ns=rgb, projected_pose_ns=projected_at,
                   observed_pose_ns=sampled_at, projector_pose=projected_pose, current_pose=pose,
                   ball_xy=ball, relative=relative, same_pose_relative=reference, steady=steady)

    def flush(self):
        if self.trace_path:
            path = Path(self.trace_path)
            with path.open("w", encoding="utf-8") as stream:
                for row in self.rows:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
