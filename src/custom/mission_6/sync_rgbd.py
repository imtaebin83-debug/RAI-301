"""Mission 6 observation timestamps and pose association."""

from collections import deque
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from tf2_ros import TransformException

from custom.vision import RGBD

PAIR_NS = 80_000_000
FRAME_LAG_NS = 500_000_000
FRAME_WALL_AGE = .65
# Goal net back (README: y 0.66) inside the goal width. A ball resting in the
# net merged with the net's floor points into one 0.40-0.42 m blob and failed
# the 3d-size test (12/13 dev-centre capture: 1/67 in-goal frames detected;
# with the net points removed 66/67, field frames unchanged).
NET_BACK_CUT_Y = .70
NET_X = (6.6, 11.9)


def goal_net_mask(world):
    """Pixels whose world point lies on or behind the goal's back net."""
    x, y = world[..., 0], world[..., 1]
    return (x > NET_X[0]) & (x < NET_X[1]) & (y < NET_BACK_CUT_Y)


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def pose_xy_yaw(transform):
    return (float(transform[0, 3]), float(transform[1, 3]),
            math.atan2(transform[1, 0], transform[0, 0]))


def body_xy(ball, pose):
    x, y, yaw = pose
    dx, dy = ball[0] - x, ball[1] - y
    return math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy


def transform_matrix(transform):
    q, p = transform.rotation, transform.translation
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    matrix[:3, 3] = (p.x, p.y, p.z)
    return matrix


def match_images(colors, depths, pose_ns, now):
    """Pick the newest usable depth with a close RGB stamp and TF coverage."""
    if not colors or not depths:
        return None, None
    newest = depths[-1][0]
    for stamp, depth, received in reversed(depths):
        if stamp > pose_ns or newest - stamp > FRAME_LAG_NS or now - received > FRAME_WALL_AGE:
            continue
        rgb_stamp, rgb, _ = min(colors, key=lambda row: (abs(row[0] - stamp), row[0]))
        if abs(rgb_stamp - stamp) <= PAIR_NS:
            return rgb, depth
    return None, None


class SoccerRGBD(RGBD):
    def __init__(self, mission, nav):
        super().__init__(mission, nav)
        self.trace_path = os.getenv("RAI_M6_SYNC_TRACE")
        self.rows = []
        self.projection = None
        self.colors = deque(maxlen=12)
        self.depths = deque(maxlen=12)
        self.respawn_count = mission.respawn_count
        self.reset_ns = -1
        self.tf = mission._tf()
        self.last_missing_stamp = None

    def frame(self, timeout=4.):
        data = super().frame(timeout)
        if data is None:
            return None
        image, depth, world, height, valid = data
        with np.errstate(invalid='ignore'):
            return image, depth, world, height, valid & ~goal_net_mask(world)

    def _read_images(self, timeout):
        rgb, depth, info = super()._read_images(timeout)
        if rgb is None or depth is None or info is None:
            return None, None, info
        now = time.monotonic()
        if self.respawn_count != self.mission.respawn_count:
            self.respawn_count = self.mission.respawn_count
            self.colors.clear()
            self.depths.clear()
            self.projection = self._cache = self._stamp = None
            self.reset_ns = max(stamp_ns(rgb.header.stamp), stamp_ns(depth.header.stamp))
        for queue, frame in ((self.colors, rgb), (self.depths, depth)):
            stamp = stamp_ns(frame.header.stamp)
            if stamp > self.reset_ns and (not queue or stamp > queue[-1][0]):
                queue.append((stamp, frame, now))
        localizer = self.nav.localizer
        localizer.update()
        if localizer.stale or localizer._stamp is None:
            return None, None, info
        sec, nano = localizer._stamp
        rgb, depth = match_images(self.colors, self.depths, sec * 1_000_000_000 + nano, now)
        if depth is not None and self._stamp is not None:
            stamp = (depth.header.stamp.sec, depth.header.stamp.nanosec)
            if stamp < self._stamp:
                return None, None, info
        return rgb, depth, info

    def _project_depth(self, points, depth_header, rgb_header):
        depth = stamp_ns(depth_header.stamp)
        at = Time(nanoseconds=depth)
        try:
            map_pelvis = transform_matrix(self.tf.lookup_transform("map", "pelvis", at).transform)
            pelvis_camera = transform_matrix(
                self.tf.lookup_transform("pelvis", depth_header.frame_id, at).transform
            )
        except TransformException:
            if depth != self.last_missing_stamp:
                self.event("missing_capture_tf", depth_ns=depth)
                self.last_missing_stamp = depth
            raise
        self.projection = (depth, stamp_ns(rgb_header.stamp), depth, pose_xy_yaw(map_pelvis))
        world = map_pelvis @ pelvis_camera
        return np.asarray(points) @ world[:3, :3].T + world[:3, 3]

    def observation_pose(self, current):
        return current if self.projection is None else self.projection[3]

    def _viewer_xy(self):
        return None if self.projection is None else self.projection[3][:2]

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
                   ball_xy=ball, relative=relative, same_pose_relative=reference,
                   current_pose_relative=body_xy(ball, pose) if ball is not None else None, steady=steady)

    def flush(self):
        if self.trace_path:
            path = Path(self.trace_path)
            with path.open("w", encoding="utf-8") as stream:
                for row in self.rows:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
