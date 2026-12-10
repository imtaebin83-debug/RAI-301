"""Reproduce the mission's first turn against exact official MuJoCo physics."""
import argparse
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np

ap=argparse.ArgumentParser()
ap.add_argument("previous",type=Path)
ap.add_argument("output",type=Path)
args=ap.parse_args()
g=args.previous
src=g/"official/src"
sys.path.insert(0,str(src))
from ros2_bridge.tools.interactive_sim import InteractiveSim
from ros2_bridge.tools.g1_walk_policy_29dof import G1WalkPolicy29DoF

sim=InteractiveSim(src/"environment/test_zone/world/layout.json",static_scene=True)
spawn=sim.spawn_robot("g1_sensors",pos=(16,11),yaw=0,keyframe=None,hold_keyframe=False,prefix="hskim_turn_probe")
model=sim.model
nominal_noslip=int(model.opt.noslip_iterations)
initial=sim.data.qpos.copy()
dt=float(model.opt.timestep)
paths={"stock":src/"environment/robots/control/g1/walking/g1_29dof_velocity.onnx",
       "ppo60":g/"train/iteration_0060/small_policy.onnx",
       "ppo140":g/"train/iteration_0140/small_policy.onnx",
       "ppo260":g/"train/iteration_0260/small_policy.onnx"}
goal=math.atan2(18-11,15.5-16)
def wrap(x):
    return math.atan2(math.sin(x),math.cos(x))
rows=[]
for label,path in paths.items():
    for physics in (nominal_noslip,0):
        model.opt.noslip_iterations=physics
        for sign in (-1,1):
            data=mujoco.MjData(model)
            data.qpos[:]=initial
            p=G1WalkPolicy29DoF(model,data,path,prefix=spawn.prefix)
            p.reset(pos=spawn.pos,yaw=0)
            mujoco.mj_forward(model,data)
            for _ in range(round(3/dt)):
                p.control(model,data);mujoco.mj_step(model,data)
            start=float(data.time); turn_start=None; drift=0.; logs=[]; failure=None
            origin=data.qpos[p.root_qadr:p.root_qadr+2].copy()
            mat=np.zeros(9)
            for i in range(round(8/dt)):
                q=data.qpos[p.root_qadr+3:p.root_qadr+7]
                mujoco.mju_quat2Mat(mat,q)
                yaw=math.atan2(mat[3],mat[0])
                err=wrap(sign*goal-yaw)
                cmd=float(np.clip(1.2*err,-.5,.5))
                if abs(err)<=.55:
                    turn_start=float(data.time-start)
                    break
                if i%round(.06/dt)==0:
                    p.set_command(0.,0.,cmd)
                if i%round(.5/dt)==0:
                    logs.append({"s":round(float(data.time-start),3),"wz":round(cmd,4),
                                 "yaw":round(yaw,4),"action_norm":round(float(np.linalg.norm(p.action)),4)})
                p.control(model,data);mujoco.mj_step(model,data)
                drift=max(drift,float(np.linalg.norm(data.qpos[p.root_qadr:p.root_qadr+2]-origin)))
                if data.qpos[p.root_qadr+2]<.45:
                    failure="pelvis below 0.45 m"
                    break
            objective={"policy":label,"noslip":physics,"sign":sign,
                       "time_to_nav_threshold_s":turn_start,
                       "yaw_rad_at_stop":round(yaw,4),"drift_m":round(drift,4),
                       "failure":failure,"command_trace":logs}
            rows.append(objective)
            print({k:v for k,v in objective.items() if k!="command_trace"},flush=True)
args.output.write_text(json.dumps({"official_noslip":nominal_noslip,"dt":dt,"cases":rows},indent=2)+"\n")
