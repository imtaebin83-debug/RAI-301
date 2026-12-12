"""ywj-kick-20261212: standing kick for the HAIC G1 (MJLab, team-trained policy).

The policy takes over from the stopped walking policy through /g1/joint_command
(the official simulator then removes its standing-assist wrench), kicks a ball
whose body-frame position was measured by the camera beforehand, and returns to
the default standing pose so the walking policy can resume.

Actor observation (98, all available on the robot):
  pelvis angular velocity (3), projected gravity (3), joint pos - default (29),
  joint vel (29), previous action (29), command (5): measured ball x, y in the
  start body frame, cos/sin of the kick direction, episode phase in [0, 1].
Action: 29 joint targets = DEFAULT_POS + ACTION_SCALE * a with the official
walking-policy PD gains (identical to the joint-command path without /g1/joint_gains).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import torch

from contract import JOINTS, DEFAULT_POS, KP, KD, ACTION_SCALE, NOMINAL_DT, CONTROL_DECIMATION
from mjlab.entity import EntityCfg, EntityArticulationInfoCfg
from mjlab.actuator.xml_actuator import XmlPositionActuatorCfg
from mjlab.actuator.delayed_actuator import DelayedActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

ASSET = Path("/home/aril/rai-worktrees/ywj-m6-20261202/src/environment/robots/mujoco/g1/models/"
             "g1_dex_sensors_missions.xml")   # byte-identical to team main (origin/main) 12/12
EPISODE_S = 2.5
BALL_RADIUS, BALL_MASS = .11, .43                 # environment/models/assets/custom/soccer_ball
BALL_FRICTION = (.62, .02, .01)                   # main_config.yaml simulator.ball_friction
# Ball start in the robot start frame (x forward, y left). The mission stops
# the walk with the ball in this box, measured from >= 1.6 m by the camera.
BALL_X, BALL_Y = (.24, .42), (-.22, .22)
KICK_ANGLE = (-.2, .2)                            # rad, kick direction vs. start heading
MEASURE_NOISE = .03                               # m, camera ball estimate error
# /joint_states -> policy -> /g1/joint_command crosses ROS: the target lands
# 0..16 ms (0..8 physics steps) late; eval_official.py --latency showed a
# delay-free policy falls 4/10 at 12 ms.
LAG_STEPS = (0, 8)


def robot_spec():
    spec = mujoco.MjSpec.from_file(str(ASSET))
    for mesh in spec.meshes:
        if mesh.file:
            mesh.file = str(ASSET.parent/"assets"/Path(mesh.file).name)
    for texture in spec.textures:
        if texture.file:
            texture.file = str(ASSET.parent/texture.file)
    spec.meshdir = ""
    for key in list(spec.keys):
        spec.delete(key)
    for name, kp, kd in zip(JOINTS, KP, KD):
        actuator = next(a for a in spec.actuators if a.target == name)
        actuator.gainprm[0] = kp
        actuator.biasprm[1] = -kp
        actuator.biasprm[2] = -kd
    return spec


def ball_spec():
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="ball")
    body.add_freejoint(name="ball_joint")
    body.add_geom(name="ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(BALL_RADIUS, 0, 0),
                  mass=BALL_MASS, friction=BALL_FRICTION, solref=(.008, 1), rgba=(1, 1, 1, 1),
                  condim=6, priority=1)   # run_g1_ros.py MissionBall.set_friction
    return spec


# --------------------------------------------------------------------- command
class KickCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.robot = env.scene["robot"]
        self.ball = env.scene["ball"]
        self.offset = torch.zeros(n, 2, device=dev)        # true ball offset (start frame)
        self.measured = torch.zeros(n, 2, device=dev)      # what the policy is told
        self.angle = torch.zeros(n, device=dev)
        self.direction_w = torch.zeros(n, 2, device=dev)
        self.start_xy = torch.zeros(n, 2, device=dev)
        self.start_yaw = torch.zeros(n, device=dev)
        self.ball_start = torch.zeros(n, 2, device=dev)
        self.steps = torch.zeros(n, device=dev)
        self.total_steps = EPISODE_S/(NOMINAL_DT*CONTROL_DECIMATION)
        self.feet = self.robot.find_bodies((".*_ankle_roll_link",))[0]
        self.metrics["ball_advance"] = torch.zeros(n, device=dev)
        self.metrics["ball_speed"] = torch.zeros(n, device=dev)

    @property
    def command(self):
        c, s = torch.cos(self.angle), torch.sin(self.angle)
        phase = (self.steps/self.total_steps).clamp(0, 1)
        return torch.stack((self.measured[:, 0], self.measured[:, 1], c, s, phase), dim=1)

    def _resample_command(self, env_ids):
        n, dev = len(env_ids), self.device
        u = lambda lo, hi, k=n: torch.rand(k, device=dev)*(hi-lo)+lo
        self.offset[env_ids, 0] = u(*BALL_X)
        self.offset[env_ids, 1] = u(*BALL_Y)
        self.measured[env_ids] = self.offset[env_ids] + torch.randn(n, 2, device=dev)*MEASURE_NOISE
        self.angle[env_ids] = u(*KICK_ANGLE)
        root = self.robot.data.root_link_pos_w[env_ids]
        quat = self.robot.data.root_link_quat_w[env_ids]
        yaw = torch.atan2(2*(quat[:, 0]*quat[:, 3]+quat[:, 1]*quat[:, 2]), 1-2*(quat[:, 2]**2+quat[:, 3]**2))
        self.start_xy[env_ids] = root[:, :2]
        self.start_yaw[env_ids] = yaw
        c, s = torch.cos(yaw), torch.sin(yaw)
        ox, oy = self.offset[env_ids, 0], self.offset[env_ids, 1]
        ball_xy = root[:, :2] + torch.stack((c*ox-s*oy, s*ox+c*oy), dim=1)
        heading = yaw + self.angle[env_ids]
        self.direction_w[env_ids] = torch.stack((torch.cos(heading), torch.sin(heading)), dim=1)
        self.ball_start[env_ids] = ball_xy
        pose = torch.zeros(n, 7, device=dev)
        pose[:, :2] = ball_xy
        pose[:, 2] = BALL_RADIUS
        pose[:, 3] = 1
        self.ball.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self.ball.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=env_ids)
        self.steps[env_ids] = 0

    def _update_command(self):
        self.steps += 1

    def _update_metrics(self):
        disp = self.ball.data.root_link_pos_w[:, :2] - self.ball_start
        self.metrics["ball_advance"] = (disp*self.direction_w).sum(1)
        self.metrics["ball_speed"] = torch.linalg.vector_norm(self.ball.data.root_link_lin_vel_w[:, :2], dim=1)


@dataclass(kw_only=True)
class KickCommandCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = (1e6, 1e6)   # once per episode (at reset)

    def build(self, env):
        return KickCommand(self, env)


def _cmd(env) -> KickCommand:
    return env.command_manager.get_term("kick")


# --------------------------------------------------------------------- rewards
DIR_SIGMA = .3   # rad: ball heading error that halves-ish the kick reward


def _ball_along_across(env):
    c = _cmd(env)
    v = c.ball.data.root_link_lin_vel_w[:, :2]
    along = (v*c.direction_w).sum(1)
    across = v[:, 0]*c.direction_w[:, 1]-v[:, 1]*c.direction_w[:, 0]
    return along, across


def ball_velocity_along(env):
    """Ball speed along the commanded direction, clipped (0..4 m/s)."""
    along, _ = _ball_along_across(env)
    return along.clamp(0, 4)


def ball_direction(env):
    """Bonus on top of ball_along when the ball's heading matches the command.
    (run3 gated ball_along by this alone and the policy stopped kicking.)"""
    along, across = _ball_along_across(env)
    err = torch.atan2(across.abs(), along.clamp(min=1e-3))
    return along.clamp(0, 4)*torch.exp(-(err/DIR_SIGMA)**2)


def foot_to_ball(env):
    """Before the ball moves: reward bringing the closer foot to it (keeps the
    kick from being unlearned while direction is refined)."""
    c = _cmd(env)
    feet = c.robot.data.body_link_pos_w[:, c.feet, :2]
    ball = c.ball.data.root_link_pos_w[:, None, :2]
    dist = torch.linalg.vector_norm(feet-ball, dim=2).min(1).values
    resting = torch.linalg.vector_norm(c.ball.data.root_link_lin_vel_w[:, :2], dim=1) < .3
    unmoved = torch.linalg.vector_norm(c.ball.data.root_link_pos_w[:, :2]-c.ball_start, dim=1) < .05
    return (resting & unmoved).float()*torch.exp(-dist/.15)


def ball_velocity_across(env):
    along, across = _ball_along_across(env)
    return across.abs().clamp(max=4)


def ball_struck(env):
    """Sparse bonus while the ball rolls >= 1.5 m/s in the commanded direction."""
    along, across = _ball_along_across(env)
    return ((along > 1.5) & (across.abs() < .2*along)).float()


def stance_drift(env):
    c = _cmd(env)
    return torch.linalg.vector_norm(c.robot.data.root_link_pos_w[:, :2]-c.start_xy, dim=1).clamp(max=1.)


def recover_pose(env):
    """In the last 30 % of the episode, be back near the default standing pose and still."""
    c = _cmd(env)
    late = (c.steps/c.total_steps > .7).float()
    d = c.robot.data
    default = torch.as_tensor(DEFAULT_POS, device=env.device, dtype=d.joint_pos.dtype)
    err = ((d.joint_pos-default)**2).sum(1)
    still = (d.root_link_ang_vel_b**2).sum(1) + (d.root_link_lin_vel_w[:, :2]**2).sum(1)
    return late*(torch.exp(-err/2.) + torch.exp(-still/1.))


def upright(env):
    g = env.scene["robot"].data.projected_gravity_b
    return torch.exp(-(g[:, 0]**2+g[:, 1]**2)/.05)


def pelvis_height(env):
    z = env.scene["robot"].data.root_link_pos_w[:, 2]
    return (z > .68).float()


# ---------------------------------------------------------------- observations
def ang_vel(env):
    return env.scene["robot"].data.root_link_ang_vel_b


def gravity(env):
    return env.scene["robot"].data.projected_gravity_b


def joint_pos(env):
    d = env.scene["robot"].data
    return d.joint_pos - torch.as_tensor(DEFAULT_POS, device=env.device, dtype=d.joint_pos.dtype)


def joint_vel(env):
    return env.scene["robot"].data.joint_vel


def ball_true_rel(env):
    """Critic only: true ball position/velocity relative to the pelvis (world axes)."""
    c = _cmd(env)
    p = c.ball.data.root_link_pos_w - c.robot.data.root_link_pos_w
    return torch.cat((p, c.ball.data.root_link_lin_vel_w), dim=1)


def make_cfg(num_envs=1024) -> ManagerBasedRlEnvCfg:
    actor = {
        "ang_vel": ObservationTermCfg(func=ang_vel, noise=Unoise(n_min=-.1, n_max=.1)),
        "gravity": ObservationTermCfg(func=gravity, noise=Unoise(n_min=-.03, n_max=.03)),
        "joint_pos": ObservationTermCfg(func=joint_pos, noise=Unoise(n_min=-.01, n_max=.01)),
        "joint_vel": ObservationTermCfg(func=joint_vel, noise=Unoise(n_min=-.5, n_max=.5)),
        "actions": ObservationTermCfg(func=mdp.last_action),
        "command": ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "kick"}),
    }
    critic = {**{k: ObservationTermCfg(func=v.func, params=v.params) for k, v in actor.items()},
              "ball": ObservationTermCfg(func=ball_true_rel)}
    rewards = {
        "ball_along": RewardTermCfg(func=ball_velocity_along, weight=3.),
        "ball_direction": RewardTermCfg(func=ball_direction, weight=8.),
        "foot_to_ball": RewardTermCfg(func=foot_to_ball, weight=1.),
        "ball_across": RewardTermCfg(func=ball_velocity_across, weight=-2.),
        "ball_struck": RewardTermCfg(func=ball_struck, weight=6.),
        "alive": RewardTermCfg(func=mdp.is_alive, weight=3.),
        "upright": RewardTermCfg(func=upright, weight=1.),
        "height": RewardTermCfg(func=pelvis_height, weight=1.),
        "recover": RewardTermCfg(func=recover_pose, weight=3.),
        "stance_drift": RewardTermCfg(func=stance_drift, weight=-2.),
        "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-.02),
        "joint_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-2.),
    }
    terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "fell_over": TerminationTermCfg(func=mdp.bad_orientation, params={"limit_angle": math.radians(50)}),
        "too_low": TerminationTermCfg(func=mdp.root_height_below_minimum, params={"minimum_height": .55}),
        "nan": TerminationTermCfg(func=mdp.nan_detection),
    }
    events = {
        "reset_base": EventTermCfg(func=mdp.reset_root_state_uniform, mode="reset",
                                   params={"pose_range": {"yaw": (-3.14, 3.14)}, "velocity_range": {}}),
        "reset_joints": EventTermCfg(func=mdp.reset_joints_by_offset, mode="reset",
                                     params={"position_range": (-.03, .03), "velocity_range": (0., 0.),
                                             "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))}),
    }
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={
                "robot": EntityCfg(spec_fn=robot_spec,
                    init_state=EntityCfg.InitialStateCfg(pos=(0, 0, .79),
                        joint_pos=dict(zip(JOINTS, map(float, DEFAULT_POS))), joint_vel={".*": 0.}),
                    articulation=EntityArticulationInfoCfg(
                        actuators=(DelayedActuatorCfg(
                            base_cfg=XmlPositionActuatorCfg(target_names_expr=(".*",)),
                            delay_min_lag=LAG_STEPS[0], delay_max_lag=LAG_STEPS[1],
                            delay_update_period=CONTROL_DECIMATION, delay_hold_prob=.8),))),
                "ball": EntityCfg(spec_fn=ball_spec),
            },
            num_envs=num_envs, extent=3.0),
        observations={
            "actor": ObservationGroupCfg(terms=actor, concatenate_terms=True, enable_corruption=True),
            "critic": ObservationGroupCfg(terms=critic, concatenate_terms=True, enable_corruption=False),
        },
        actions={"joint_pos": JointPositionActionCfg(entity_name="robot", actuator_names=(".*",),
                 scale=dict(zip(JOINTS, map(float, ACTION_SCALE))), use_default_offset=True)},
        commands={"kick": KickCommandCfg()},
        events=events, rewards=rewards, terminations=terminations, curriculum={}, metrics={},
        viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="robot",
                            body_name="torso_link", distance=3., elevation=-5., azimuth=90.),
        sim=SimulationCfg(nconmax=128, njmax=512, mujoco=MujocoCfg(
            timestep=NOMINAL_DT, iterations=100, ls_iterations=50, gravity=(0, 0, -9.8),
            cone="elliptic", impratio=10, jacobian="sparse", multiccd=True)),
        decimation=CONTROL_DECIMATION,
        episode_length_s=EPISODE_S,
    )
