"""Run the supplied basic gait from public G1 proprioception over ROS 2."""

import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Empty, Float32

# These constants describe the supplied 29-DoF basic walking ONNX contract.
JOINTS = (
    'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint',
    'left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint',
    'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint',
    'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint',
    'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
    'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint',
    'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint',
    'left_wrist_yaw_joint', 'right_shoulder_pitch_joint', 'right_shoulder_roll_joint',
    'right_shoulder_yaw_joint', 'right_elbow_joint', 'right_wrist_roll_joint',
    'right_wrist_pitch_joint', 'right_wrist_yaw_joint',
)
DEFAULT_POS = np.array([
    -.1, 0, 0, .3, -.2, 0, -.1, 0, 0, .3, -.2, 0, 0, 0, 0,
    .35, .18, 0, .87, 0, 0, 0, .35, -.18, 0, .87, 0, 0, 0,
], dtype=np.float32)
ACTION_SCALE = np.array([
    .548, .351, .548, .351, .439, .439, .548, .351, .548, .351, .439, .439,
    .548, .439, .439, .439, .439, .439, .439, .439, .075, .075,
    .439, .439, .439, .439, .439, .075, .075,
], dtype=np.float32)
WALK_COMMAND = '/custom/g1/cmd_vel'
WALK_HOLD = '/custom/g1/walk_hold'
DEADBAND = .001
MAX_COMMAND_AGE = .8
MAX_IMU_SKEW = .045
POLICY = Path(__file__).resolve().parents[1] / (
    'environment/robots/control/g1/walking/g1_29dof_velocity.onnx'
)


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class Gait:
    def __init__(self, model_path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(model_path), sess_options=opts,
                                          providers=['CPUExecutionProvider'])
        model_input, = self.model.get_inputs()
        model_output, = self.model.get_outputs()
        if (model_input.shape, model_output.shape) != ([1, 98], [1, 29]):
            raise ValueError('The basic G1 gait must have a 98-to-29 ONNX interface')
        self.input_name = model_input.name
        self.reset()

    def reset(self):
        self.command = np.zeros(3)
        self.action = np.zeros(29, dtype=np.float32)
        self.phase = 0.

    def step(self, target, gyro, gravity, pos, vel):
        self.command += np.clip(target - self.command, [-.024, -.024, -.048], [.024, .024, .048])
        if np.linalg.norm(target) <= DEADBAND and np.linalg.norm(self.command) <= DEADBAND:
            self.reset()
            return None
        self.phase = (self.phase + 2 * math.pi / 30) % (2 * math.pi)
        phase = ((math.sin(self.phase), math.cos(self.phase))
                 if np.linalg.norm(self.command) >= .1 else (0., 0.))
        obs = np.concatenate((gyro, gravity, self.command, phase, pos - DEFAULT_POS,
                              vel, self.action)).astype(np.float32)
        self.action = self.model.run(None, {self.input_name: obs[None]})[0][0]
        if not np.isfinite(self.action).all():
            raise ValueError('The basic gait produced nonfinite joint targets')
        return DEFAULT_POS + ACTION_SCALE * self.action


class SensorWalker(Node):
    def __init__(self):
        super().__init__('team13_sensor_walk')
        self.gait = Gait(POLICY)
        self.joint_pub = self.create_publisher(JointState, '/g1/joint_command', 10)
        self.create_subscription(Twist, WALK_COMMAND, self.on_command, 10)
        self.create_subscription(Float32, WALK_HOLD, self.on_hold, 10)
        self.create_subscription(Empty, '/g1/respawned', self.on_respawn, 10)
        self.create_subscription(Imu, '/imu', self.on_imu, qos_profile_sensor_data)
        self.create_subscription(JointState, '/joint_states', self.on_joints, qos_profile_sensor_data)
        self.target = np.zeros(3)
        self.joint_names = None
        self.gravity = None
        self.gyro = None
        self.imu_stamp = None
        self.joint_stamp = None
        self.command_stamp = None
        self.hold_until = 0.
        self.active = False
        self.count = 0
        self.get_logger().info('Public IMU/joint sensor gait ready')

    def on_command(self, msg):
        target = np.array((msg.linear.x, msg.linear.y, msg.angular.z))
        if np.isfinite(target).all():
            self.target[:] = np.clip(target, (-.5, -.4, -1.), (1., .4, 1.))
            self.command_stamp = self.joint_stamp

    def on_hold(self, msg):
        if self.joint_stamp is not None and math.isfinite(msg.data):
            self.hold_until = self.joint_stamp + max(0., float(msg.data))
        self.on_respawn(None)

    def on_respawn(self, _message):
        self.target.fill(0.)
        self.gravity = None
        self.imu_stamp = None
        self.command_stamp = None
        self.gait.reset()
        self.active = False

    def on_imu(self, msg):
        stamp = seconds(msg.header.stamp)
        gyro = np.array((msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z))
        accel = np.array((msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z))
        if not (np.isfinite(gyro).all() and np.isfinite(accel).all()):
            return
        norm = np.linalg.norm(accel)
        accel_reliable = 7.5 < norm < 12.
        dt = 0. if self.imu_stamp is None else stamp - self.imu_stamp
        if self.gravity is None or not 0. < dt < .10:
            if accel_reliable:
                self.gravity = -accel / norm
        else:
            rate = np.linalg.norm(gyro)
            if rate > 1e-9:
                axis = -gyro / rate
                angle = rate * dt
                g = self.gravity
                self.gravity = (g * math.cos(angle) + np.cross(axis, g) * math.sin(angle)
                                + axis * np.dot(axis, g) * (1. - math.cos(angle)))
            if accel_reliable:
                weight = .08 if not self.active and rate < .2 else .001
                self.gravity *= 1. - weight
                self.gravity -= weight * accel / norm
                self.gravity /= np.linalg.norm(self.gravity)
        self.gyro = gyro
        self.imu_stamp = stamp

    def publish(self, positions):
        msg = JointState()
        msg.name = list(JOINTS)
        msg.position = positions.tolist()
        self.joint_pub.publish(msg)

    def on_joints(self, msg):
        now = seconds(msg.header.stamp)
        if self.joint_stamp is not None and now <= self.joint_stamp:
            if now < self.joint_stamp:
                self.on_respawn(None)
                self.hold_until = 0.
                self.joint_stamp = now
            return
        self.joint_stamp = now
        if now < self.hold_until:
            return
        fresh = (self.imu_stamp is not None and self.gravity is not None
                 and abs(now - self.imu_stamp) <= MAX_IMU_SKEW)
        commanded = self.command_stamp is not None and now - self.command_stamp <= MAX_COMMAND_AGE
        target = self.target if commanded else np.zeros(3)
        if not fresh:
            if self.active:
                self.publish(DEFAULT_POS)
                self.gait.reset()
                self.active = False
            return
        if not self.active and np.linalg.norm(target) <= DEADBAND:
            return
        names = tuple(msg.name)
        if names != self.joint_names:
            by_name = {name: index for index, name in enumerate(names)}
            if not all(name in by_name for name in JOINTS):
                return
            self.indices = [by_name[name] for name in JOINTS]
            self.joint_names = names
        if min(len(msg.position), len(msg.velocity)) < len(names):
            return
        pos = np.asarray(msg.position)[self.indices]
        vel = np.asarray(msg.velocity)[self.indices]
        if np.isfinite(pos).all() and np.isfinite(vel).all():
            positions = self.gait.step(target, self.gyro, self.gravity, pos, vel)
            if positions is None:
                self.publish(DEFAULT_POS)
                self.active = False
                return
            self.publish(positions)
            self.active = True
            self.count += 1
            if self.count == 1 or self.count % 2500 == 0:
                self.get_logger().info(f'Sensor-sourced joint commands published: {self.count}')


def main():
    rclpy.init()
    node = SensorWalker()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
