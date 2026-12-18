"""Goalkeeper timing for Mission 6 kicks, from the public LiDAR only.

The 12/4 hidden rule added a goalkeeper sweeping the goal mouth. Mission
code may not read its simulator state, so it is tracked like any obstacle:
each LiDAR scan is put in the world frame with the localizer's pose for that
scan (/custom/estimated_pose carries the scan stamp), points inside the
keeper's band in front of the goal are clustered, and the cluster's x extent
gives the keeper's centre. A sinusoid (centre, amplitude, period, phase) is
fitted to the last seconds of centres; nothing about the motion is assumed
beyond it being periodic and smooth.

Before a goal-bound kick, plan_fire() picks the moment to start the kick so
that the ball's predicted pass through the keeper's band stays as far (in
time) as possible from any overlap with the keeper.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque

import numpy as np

# Keeper collision box seen in the 12/14 runs: y 2.25-2.94, z 0-1.47, x half
# width 0.35, centre sweeping x 7.05-11.46 in front of the goal (y < 3.0).
BAND_Y = (2.25, 2.94)
HALF_WIDTH = .35
BALL_R = .11
REGION_X = (6.2, 12.3)
REGION_Y = (2.15, 3.15)       # wider than the box: localizer error ~0.15 m
REGION_Z = (.30, 1.60)        # above the ball, below the crossbar (z 2.0)
MIN_POINTS = 4
MIN_WIDTH = .45               # a cluster narrower than this is not a whole face
MAX_WIDTH = 1.0
CLUSTER_GAP = .25

FIT_WINDOW_S = 6.
FIT_MIN_SAMPLES = 20
FIT_MIN_SPAN_S = 2.5
FIT_MAX_RMS = .15
FIT_MIN_AMPLITUDE = .5
PERIODS = np.arange(1.5, 8.0001, .01)
# Every keeper fit that matched the keeper (12/16: 28 of 28) had rms < 0.06,
# some with fewer than FIT_MIN_SAMPLES (n=9, n=19: rejected, and the kick
# was blocked). Such a tight fit is trusted from FIT_FEW_SAMPLES.
FIT_FEW_SAMPLES = 8
FIT_FEW_MAX_RMS = .06
# Close to the keeper band (pelvis y ~3.3) some fits had rms 1.0-1.5: wrong
# clusters among the keeper's. Then the sine with the most samples within
# INLIER_M is found from random 3-sample fits and refitted on those alone; it
# is trusted only if they are FIT_MIN_CONSENSUS and FIT_MIN_INLIERS of all.
RANSAC_TRIALS = 40
INLIER_M = .2
FIT_MIN_INLIERS = .6
FIT_MIN_CONSENSUS = 12      # 8-11 of 10-20 random x values fitted a sine 3% of the time

# Ball flight after a kick (truth, 12/14-15, fast kicks): s = V0 t - A t^2/2.
# Slow kicks (about 1 in 4, 3-4 m/s) arrive 0.5-1.5 s later; not modelled.
BALL_V0 = 6.0
BALL_DECEL = 1.5
# Kick start (KickPolicy.run) to foot contact, s of sim time: 0.18-0.27 s,
# mostly 0.25 (12/15 g1, 'kick start' log vs ball motion in the sim).
KICK_CONTACT_S = .25
CLEAR_MARGIN = .15            # extra x clearance between keeper box and ball
# A kick from just outside the band (pelvis y < BODY_NEAR_Y): the keeper must
# also stay clear of the kicking leg, which reaches towards the band around
# foot contact (KICK_CONTACT_S), for the first BODY_KICK_S of the kick.
BODY_NEAR_Y = 3.6
BODY_HALF_WIDTH = .35
BODY_KICK_S = .6
MAX_WAIT_S = 3.5


def keeper_centre(points: np.ndarray):
    """Keeper centre x from world points, or None. Only points inside the
    keeper's band are used; the widest cluster whose x extent looks like a
    whole box face (MIN_WIDTH..MAX_WIDTH) gives the centre."""
    if points is None or len(points) == 0:
        return None
    p = points[(points[:, 0] > REGION_X[0]) & (points[:, 0] < REGION_X[1])
               & (points[:, 1] > REGION_Y[0]) & (points[:, 1] < REGION_Y[1])
               & (points[:, 2] > REGION_Z[0]) & (points[:, 2] < REGION_Z[1])]
    if len(p) < MIN_POINTS:
        return None
    xs = np.sort(p[:, 0])
    breaks = np.flatnonzero(np.diff(xs) > CLUSTER_GAP)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [len(xs) - 1]))
    best = None
    for a, b in zip(starts, ends):
        width = xs[b] - xs[a]
        if b - a + 1 >= MIN_POINTS and MIN_WIDTH <= width <= MAX_WIDTH:
            if best is None or b - a > best[1] - best[0]:
                best = (a, b)
    if best is None:
        return None
    return float(.5 * (xs[best[0]] + xs[best[1]]))


class SineFit:
    """x(t) = centre + a sin(w t) + b cos(w t), t in sim seconds."""

    def __init__(self, centre, a, b, omega, rms, samples, span, t_ref=0., total=None):
        self.centre, self.a, self.b, self.omega = centre, a, b, omega
        self.t_ref = t_ref
        self.rms, self.samples, self.span = rms, samples, span
        self.total = samples if total is None else total     # samples before outlier removal

    @property
    def amplitude(self):
        return math.hypot(self.a, self.b)

    @property
    def period(self):
        return 2 * math.pi / self.omega

    def __call__(self, t):
        t = np.asarray(t, float) - self.t_ref
        return self.centre + self.a * np.sin(self.omega * t) + self.b * np.cos(self.omega * t)

    def good(self):
        tight = self.rms <= FIT_FEW_MAX_RMS
        enough = (self.samples >= FIT_MIN_SAMPLES and self.rms <= FIT_MAX_RMS
                  or tight and self.samples == self.total and self.samples >= FIT_FEW_SAMPLES
                  or tight and self.samples >= max(FIT_MIN_CONSENSUS, FIT_MIN_INLIERS * self.total))
        return enough and self.span >= FIT_MIN_SPAN_S and self.amplitude >= FIT_MIN_AMPLITUDE

    def describe(self):
        kept = f'/{self.total}' if self.total != self.samples else ''
        return (f'centre {self.centre:.2f} amplitude {self.amplitude:.2f} period {self.period:.2f}s '
                f'rms {self.rms:.3f} n={self.samples}{kept} span {self.span:.1f}s')


def _grid_fit(tt, xx, t_ref, total):
    """Least-squares sinusoid over the period grid (tt relative to t_ref)."""
    best = None
    for period in PERIODS:
        w = 2 * math.pi / period
        design = np.column_stack((np.ones_like(tt), np.sin(w * tt), np.cos(w * tt)))
        coef, *_ = np.linalg.lstsq(design, xx, rcond=None)
        rss = float(np.sum((design @ coef - xx) ** 2))
        if best is None or rss < best[0]:
            best = (rss, coef, w)
    rss, coef, w = best
    return SineFit(float(coef[0]), float(coef[1]), float(coef[2]), w, math.sqrt(rss / len(tt)),
                   int(len(tt)), float(tt.max() - tt.min()), t_ref, total)


def _design(t, omegas):
    phase = omegas.reshape((-1,) + (1,) * np.ndim(t)) * t
    return np.stack((np.ones_like(phase), np.sin(phase), np.cos(phase)), -1)


def _consensus(t, x, seed=7):
    """Samples within INLIER_M of the sine (over the period grid) through
    the random 3-sample set that has the most of them."""
    n = len(t)
    rng = np.random.default_rng(seed)
    sets = np.array([rng.choice(n, 3, replace=False) for _ in range(RANSAC_TRIALS)])
    omegas = 2 * math.pi / PERIODS
    a = _design(t[sets], omegas)                                # (P, K, 3, 3)
    b = np.broadcast_to(x[sets], a.shape[:-1])[..., None]       # (P, K, 3, 1)
    solvable = np.abs(np.linalg.det(a)) > 1e-6
    a = np.where(solvable[..., None, None], a, np.eye(3))
    coef = np.linalg.solve(a, b)[..., 0]                        # (P, K, 3)
    predicted = np.einsum('pnj,pkj->pkn', _design(t, omegas), coef)
    inliers = (np.abs(predicted - x) < INLIER_M) & solvable[..., None]
    p, k = np.unravel_index(np.argmax(inliers.sum(-1)), inliers.shape[:2])
    return inliers[p, k]


def fit_sine(t, x):
    """Least-squares sinusoid over a period grid; one refit without outliers.
    If that leaves a poor fit, a refit on the largest consensus set."""
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    if len(t) < 5:
        return None
    t_ref = float(t.max())
    t = t - t_ref
    keep = np.ones(len(t), bool)
    fit = None
    for _ in range(2):
        tt, xx = t[keep], x[keep]
        if len(tt) < 5:
            break
        fit = _grid_fit(tt, xx, t_ref, len(t))
        residual = np.abs(fit(t + t_ref) - x)
        new_keep = residual < max(.25, 3 * fit.rms)
        if new_keep.all() or new_keep.sum() == keep.sum():
            break
        keep = new_keep
    if fit is not None and fit.rms <= FIT_MAX_RMS:
        return fit
    keep = _consensus(t, x)
    if keep.sum() < 5:
        return fit
    robust = _grid_fit(t[keep], x[keep], t_ref, len(t))
    return robust if fit is None or robust.rms < fit.rms else fit


def ball_path(origin, heading, t):
    """Ball centre at times t (s after contact) for a fast kick."""
    t = np.maximum(np.asarray(t, float), 0.)
    stop = BALL_V0 / BALL_DECEL
    tc = np.minimum(t, stop)
    s = BALL_V0 * tc - .5 * BALL_DECEL * tc ** 2
    return (origin[0] + s * math.cos(heading), origin[1] + s * math.sin(heading))


def collides(fit, origin, heading, fire_t, contact_s=KICK_CONTACT_S, step=.02, horizon=4.):
    """Whether the fast-kick ball overlaps the keeper box when fired at fire_t."""
    t = np.arange(0., horizon, step)
    bx, by = ball_path(origin, heading, t)
    inside = (by < BAND_Y[1] + BALL_R) & (by > BAND_Y[0] - BALL_R)
    if not inside.any():
        return False
    kx = fit(fire_t + contact_s + t[inside])
    return bool((np.abs(bx[inside] - kx) < HALF_WIDTH + BALL_R + CLEAR_MARGIN).any())


def body_collides(fit, pelvis, fire_t, step=.05):
    """Whether the keeper comes near a robot kicking from just outside its band."""
    if pelvis is None or pelvis[1] >= BODY_NEAR_Y:
        return False
    t = np.arange(fire_t, fire_t + BODY_KICK_S, step)
    return bool((np.abs(fit(t) - pelvis[0]) < HALF_WIDTH + BODY_HALF_WIDTH).any())


def plan_fire(fit, now, origin, heading, contact_s=KICK_CONTACT_S, max_wait=MAX_WAIT_S, step=.02,
              pelvis=None):
    """(delay, robustness) for starting the kick: the delay in [0, max_wait]
    whose ball passage (and, near the band, the kicking body) is furthest in
    firing time from any collision. A robustness of inf means no firing time
    in the search range collides."""
    span = max_wait + 2.
    fires = np.arange(now - 1., now + span, step)
    hit = np.array([collides(fit, origin, heading, f, contact_s) or body_collides(fit, pelvis, f)
                    for f in fires])
    if not hit.any():
        return 0., math.inf
    hit_times = fires[hit]
    best = (0., -1.)
    for f in fires[(fires >= now) & (fires <= now + max_wait)]:
        margin = float(np.min(np.abs(hit_times - f)))
        if margin > best[1] + 1e-9:
            best = (float(f - now), margin)
    return best


def goal_bound(origin, heading):
    """The kick line reaches the keeper band heading into the goal."""
    return math.sin(heading) < -.3 and origin[1] > BAND_Y[1]


class KeeperTracker:
    """Background keeper samples from LiDAR scans paired with localizer poses."""

    def __init__(self, node):
        from geometry_msgs.msg import PoseStamped
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2
        from custom.m4_localization import cloud_xyz, transform_matrix

        self.node = node
        self._cloud_xyz = cloud_xyz
        self._transform_matrix = transform_matrix
        self._lock = threading.Lock()
        self._clouds = deque(maxlen=12)
        self.samples = deque(maxlen=400)       # (sim t, centre x)
        self.scans = self.misses = 0
        group = MutuallyExclusiveCallbackGroup()
        self._subs = [
            node.create_subscription(PointCloud2, '/lidar/points', self._on_cloud,
                                     qos_profile_sensor_data, callback_group=group),
            node.create_subscription(PoseStamped, '/custom/estimated_pose', self._on_pose, 10,
                                     callback_group=group),
        ]

    @staticmethod
    def _seconds(stamp):
        return stamp.sec + stamp.nanosec * 1e-9

    def _on_cloud(self, message):
        self._clouds.append(message)

    def _on_pose(self, message):
        try:
            stamp = (message.header.stamp.sec, message.header.stamp.nanosec)
            cloud = next((c for c in reversed(self._clouds)
                          if (c.header.stamp.sec, c.header.stamp.nanosec) == stamp), None)
            if cloud is None:
                return
            from rclpy.duration import Duration
            from rclpy.time import Time
            from scipy.spatial.transform import Rotation
            pelvis_lidar = self._transform_matrix(self.node._tf().lookup_transform(
                'pelvis', 'lidar_link', Time.from_msg(cloud.header.stamp),
                timeout=Duration(seconds=0.)))
            p, q = message.pose.position, message.pose.orientation
            world_pelvis = np.eye(4)
            world_pelvis[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            world_pelvis[:3, 3] = [p.x, p.y, p.z]
            world_lidar = world_pelvis @ pelvis_lidar
            points = self._cloud_xyz(cloud)
            world = points @ world_lidar[:3, :3].T + world_lidar[:3, 3]
            centre = keeper_centre(world)
            with self._lock:
                self.scans += 1
                if centre is None:
                    self.misses += 1
                else:
                    self.samples.append((self._seconds(message.header.stamp), centre))
        except Exception:      # a missing TF or odd scan must not stop the mission
            with self._lock:
                self.misses += 1

    def reset(self):
        with self._lock:
            self.samples.clear()

    def fit(self, now):
        with self._lock:
            data = [s for s in self.samples if now - FIT_WINDOW_S <= s[0] <= now + .5]
        if len(data) < 5:
            return None
        t = np.array([d[0] for d in data])
        return fit_sine(t, np.array([d[1] for d in data]))
