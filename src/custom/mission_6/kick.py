"""Learned standing kick for Mission 6 (custom/robot.yaml ``policies.kick``).

The policy was trained in MJLab with the official G1 model, PD gains and
physics (training code: custom/training/kick/). It runs at 50 Hz on
/joint_states and /imu, and drives all 29 joints through /g1/joint_command.
While commands arrive the walking policy is suspended (and its holding wrench
is off); 0.2 s (sim) after the last command it resumes from the current state.

Inputs are on-board only: the pelvis IMU has no orientation, so the gravity
direction starts from the at-rest accelerometer and integrates the gyro over
the 2.5 s kick. The ball offset comes from the camera before the blind
approach, corrected by the walked distance.
"""

from __future__ import annotations

import math
import threading
from collections import deque

import numpy as np

# Pinned from the official 29-DoF walking-policy loader (training/kick/contract.py).
JOINTS = ('left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint', 'left_knee_joint',
          'left_ankle_pitch_joint', 'left_ankle_roll_joint', 'right_hip_pitch_joint',
          'right_hip_roll_joint', 'right_hip_yaw_joint', 'right_knee_joint', 'right_ankle_pitch_joint',
          'right_ankle_roll_joint', 'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
          'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint',
          'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint',
          'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint',
          'right_elbow_joint', 'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint')
DEFAULT_POS = np.array([-0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0, 0, 0, 0, 0.35, 0.18, 0, 0.87,
                        0, 0, 0, 0.35, -0.18, 0, 0.87, 0, 0, 0], dtype=np.float32)
ACTION_SCALE = np.array([0.548, 0.351, 0.548, 0.351, 0.439, 0.439, 0.548, 0.351, 0.548, 0.351, 0.439,
                         0.439, 0.548, 0.439, 0.439, 0.439, 0.439, 0.439, 0.439, 0.439, 0.075, 0.075,
                         0.439, 0.439, 0.439, 0.439, 0.439, 0.075, 0.075], dtype=np.float32)
# Official walking-policy PD gains (training/kick/contract.py, pinned from the loader). The
# simulator keeps the last /g1/joint_gains for every later /g1/joint_command, so a collapse
# (zero kp) must send these back or the next kick would run limp.
KP = np.array([40.179, 99.098, 40.179, 99.098, 28.501, 28.501, 40.179, 99.098, 40.179, 99.098, 28.501,
               28.501, 40.179, 28.501, 28.501, 14.251, 14.251, 14.251, 14.251, 14.251, 16.778, 16.778,
               14.251, 14.251, 14.251, 14.251, 14.251, 16.778, 16.778])
KD = np.array([2.558, 6.309, 2.558, 6.309, 1.814, 1.814, 2.558, 6.309, 2.558, 6.309, 1.814, 1.814, 2.558,
               1.814, 1.814, 0.907, 0.907, 0.907, 0.907, 0.907, 1.068, 1.068, 0.907, 0.907, 0.907, 0.907,
               0.907, 1.068, 1.068])
COLLAPSE_S = 2.5                 # zero-stiffness joint commands; then the walking policy resumes
STEPS = 125                      # 2.5 s at 50 Hz (training EPISODE_S)
BALL_X = (.24, .42)              # trained ball box in the pelvis frame at the start
BALL_Y = (-.22, .22)
HOLD_AFTER_S = 1.0               # localizer pause after the last kick command


def heading_offset(x, y):
    """Ball heading relative to the pelvis heading for a ball at (x, y), rad.

    The policy ignores its direction command and kicks to the left; a linear
    fit over 40 official-physics trials (8 ms command delay, kick_policy run5
    iteration 2250): residual std 9 deg. 0.33 m ahead gives ~ +60 deg.
    """
    return math.radians(137. - 232.*x + 30.*y)


class KickPolicy:
    def __init__(self, node, path):
        import onnxruntime as ort
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Imu, JointState
        from std_msgs.msg import Float32

        self._JointState = JointState
        self.session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        self._cv = threading.Condition()
        self._index = None
        self._q = np.zeros(29, dtype=np.float32)
        self._dq = np.zeros(29, dtype=np.float32)
        self._joint_seq = 0
        self._gyro = np.zeros(3)
        self._accel = deque(maxlen=20)
        self._gravity = None
        self._imu_stamp = None
        # Own groups: camera callbacks in the node's default group must not
        # delay the 50 Hz control loop.
        self._subs = [
            node.create_subscription(JointState, '/joint_states', self._on_joints, 10,
                                     callback_group=MutuallyExclusiveCallbackGroup()),
            node.create_subscription(Imu, '/imu', self._on_imu, qos_profile_sensor_data,
                                     callback_group=MutuallyExclusiveCallbackGroup()),
        ]
        self._pub = node.create_publisher(JointState, '/g1/joint_command', 10)
        # The kick turns the pelvis up to ~120 deg at 400+ deg/s; the LiDAR
        # localizer (custom/localizer_node.py) pauses on request.
        self._hold_pub = node.create_publisher(Float32, '/custom/localizer_hold', 10)
        self._gains_pub = node.create_publisher(JointState, '/g1/joint_gains', 10)
        self._Float32 = Float32

    # ---------------------------------------------------------------- sensors
    def _on_joints(self, msg):
        with self._cv:
            if self._index is None:
                where = {name: i for i, name in enumerate(msg.name)}
                if not all(name in where for name in JOINTS):
                    return
                self._index = np.array([where[name] for name in JOINTS])
            self._q = np.asarray(msg.position, dtype=np.float32)[self._index]
            self._dq = np.asarray(msg.velocity, dtype=np.float32)[self._index]
            self._joint_seq += 1
            self._cv.notify_all()

    def _on_imu(self, msg):
        w = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        a = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
        stamp = msg.header.stamp.sec + 1e-9*msg.header.stamp.nanosec
        with self._cv:
            if self._gravity is not None and self._imu_stamp is not None:
                g = self._gravity
                th = float(np.linalg.norm(w))*float(np.clip(stamp - self._imu_stamp, 0., .05))
                if th > 1e-12:
                    axis = -w/np.linalg.norm(w)     # body frame: dg/dt = -w x g
                    self._gravity = (g*math.cos(th) + np.cross(axis, g)*math.sin(th)
                                     + axis*(axis @ g)*(1 - math.cos(th)))
            self._imu_stamp = stamp
            self._gyro = w
            self._accel.append(a)

    def ready(self):
        with self._cv:
            return self._index is not None and len(self._accel) >= 5

    # ------------------------------------------------------------------- kick
    def run(self, ball_xy, log=print):
        """Kick a ball at pelvis-frame ``ball_xy`` (must be standing still).
        Blocks ~2.5 s (sim). Returns a small report."""
        x = float(np.clip(ball_xy[0], *BALL_X))
        y = float(np.clip(ball_xy[1], *BALL_Y))
        with self._cv:
            if self._index is None or len(self._accel) < 5:
                raise RuntimeError('kick: no /joint_states or /imu yet')
            accel = np.mean(np.asarray(self._accel)[-10:], axis=0)
            self._gravity = -accel/np.linalg.norm(accel)
            seq = self._joint_seq
        self.hold_localizer(STEPS*.02 + 1.5)
        try:
            worst = self._kick_steps(x, y, seq)
        finally:
            # Registration resumes once the walking policy has taken over
            # (0.2 s after the last command) and the robot has settled.
            self.hold_localizer(HOLD_AFTER_S)
            with self._cv:
                self._gravity = None
        report = {'ball_xy': [round(x, 3), round(y, 3)], 'max_tilt_deg': round(worst, 1)}
        log(f'[mission 6] kick done {report}')
        return report

    def collapse(self, log=print, seconds=COLLAPSE_S):
        """Let G1 fall over on purpose: zero stiffness on all 29 joints for
        ``seconds`` (sim, at 50 Hz), then restore the official gains and stop
        commanding. Lying down, the walking policy cannot stand up again, so
        the public fall rule (pelvis < 0.30 m or tilt > 60 deg for 5 s)
        respawns G1 at (16, 11) with a new ball placement."""
        names = list(JOINTS)
        with self._cv:
            if self._index is None:
                raise RuntimeError('collapse: no /joint_states yet')
            seq = self._joint_seq
        log(f'[mission 6] collapse: zero joint stiffness for {seconds:.1f} s')
        self.hold_localizer(seconds + 1.)
        try:
            self._gains_pub.publish(self._JointState(name=names, position=[0.]*29,
                                                     velocity=KD.astype(float).tolist()))
            for _ in range(int(round(seconds/.02))):
                with self._cv:
                    if not self._cv.wait_for(lambda: self._joint_seq > seq, timeout=1.):
                        raise RuntimeError('collapse: /joint_states stalled')
                    seq = self._joint_seq
                    q = self._q.astype(float).tolist()
                self._pub.publish(self._JointState(name=names, position=q))
        finally:
            for _ in range(3):
                self._gains_pub.publish(self._JointState(name=names, position=KP.astype(float).tolist(),
                                                         velocity=KD.astype(float).tolist()))

    def hold_localizer(self, seconds):
        """Ask the LiDAR localizer to pause registration (Localizer.hold)."""
        self._hold_pub.publish(self._Float32(data=float(seconds)))

    def _kick_steps(self, x, y, seq):
        last = np.zeros(29, dtype=np.float32)
        worst = 0.
        names = list(JOINTS)
        for k in range(STEPS):
            with self._cv:
                if not self._cv.wait_for(lambda: self._joint_seq > seq, timeout=1.):
                    raise RuntimeError(f'kick: /joint_states stalled at step {k}')
                seq = self._joint_seq
                gravity = self._gravity.astype(np.float32)
                obs = np.concatenate((self._gyro.astype(np.float32), gravity, self._q - DEFAULT_POS, self._dq,
                                      last, np.array([x, y, 1., 0., k/STEPS], dtype=np.float32)))
            last = self.session.run(None, {'obs': obs[None].astype(np.float32)})[0][0].astype(np.float32)
            msg = self._JointState()
            msg.name = names
            msg.position = (DEFAULT_POS + ACTION_SCALE*last).astype(float).tolist()
            self._pub.publish(msg)
            worst = max(worst, math.degrees(math.acos(float(np.clip(-gravity[2], -1., 1.)))))
        return worst
