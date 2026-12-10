"""Fit bounded command corrections and run distinct original-physics gates."""
import argparse
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import statistics
import sys
import time

import mujoco
import numpy as np
from command_calibration import BASE_PROFILE, MotionCalibration

parser=argparse.ArgumentParser()
parser.add_argument("official",type=Path)
parser.add_argument("output",type=Path)
args=parser.parse_args()
src=args.official/"src"
sys.path.insert(0,str(src))
from ros2_bridge.tools.interactive_sim import InteractiveSim
from ros2_bridge.tools.g1_walk_policy_29dof import G1WalkPolicy29DoF

sim=InteractiveSim(src/"environment/test_zone/world/layout.json",static_scene=True)
spawn=sim.spawn_robot("g1_sensors",pos=(16,11),yaw=0,keyframe=None,hold_keyframe=False,prefix="hskim_calibration")
model=sim.model
initial=sim.data.qpos.copy()
dt=float(model.opt.timestep)
stock=src/"environment/robots/control/g1/walking/g1_29dof_velocity.onnx"
args.output.mkdir(parents=True,exist_ok=True)

def wrap(x):
    return math.atan2(math.sin(x),math.cos(x))

@dataclass
class Outcome:
    seconds: float
    success: bool
    drift: float
    min_height: float
    tilt: float
    extra: dict

class Episode:
    def __init__(self,heading,profile):
        self.data=mujoco.MjData(model)
        self.data.qpos[:]=initial
        self.actor=G1WalkPolicy29DoF(model,self.data,stock,prefix=spawn.prefix)
        self.actor.reset(pos=spawn.pos,yaw=heading)
        mujoco.mj_forward(model,self.data)
        self.cal=MotionCalibration(profile)
        self.matrix=np.zeros(9)
        self.min_height=1.
        self.tilt=0.
        self.advance((0.,0.,0.),1.2)

    def measured(self):
        d=self.data
        q=self.actor.root_qadr
        mujoco.mju_quat2Mat(self.matrix,d.qpos[q+3:q+7])
        return d.qpos[q:q+2].copy(),math.atan2(self.matrix[3],self.matrix[0])

    def advance(self,cmd,seconds=.06,kind="entry",speed=0.):
        a,d=self.actor,self.data
        a.set_command(*self.cal.apply(kind,speed,d.time,*cmd))
        for step in range(round(seconds/dt)):
            a.control(model,d)
            mujoco.mj_step(model,d)
            q=a.root_qadr
            self.min_height=min(self.min_height,float(d.qpos[q+2]))
            if step%10==0:
                self.measured()
                self.tilt=max(self.tilt,math.degrees(math.acos(np.clip(self.matrix[8],-1.,1.))))

    def healthy(self):
        return self.min_height>.60 and self.tilt<20 and np.isfinite(self.data.qpos).all()

    def turn(self,heading,error,threshold,cap,kind="strip"):
        p0,_=self.measured()
        started=self.data.time
        peak=0.
        while self.data.time-started<8.0 and self.healthy():
            pos,yaw=self.measured()
            peak=max(peak,float(np.linalg.norm(pos-p0)))
            delta=wrap(heading+error-yaw)
            if abs(delta)<=threshold:
                return Outcome(round(self.data.time-started,4),True,peak,self.min_height,self.tilt,{"yaw":yaw})
            vz=float(np.clip(1.2*delta,-cap,cap))
            self.advance((0.,0.,vz),kind=kind)
        return Outcome(round(self.data.time-started,4),False,peak,self.min_height,self.tilt,{})

    def restart(self, heading, length, wait):
        self.cal.reset_segment()
        self.advance((0.,0.,0.),wait)
        p0,_=self.measured()
        direction=np.array([math.cos(heading),math.sin(heading)])
        normal=np.array([-direction[1],direction[0]])
        goal=p0+length*direction
        t=self.data.time
        peak=0.
        first=None
        for i in range(320):
            if not self.healthy():
                break
            pos,yaw=self.measured()
            peak=max(peak,abs(float((pos-p0)@normal)))
            if first is None and self.data.time-t>=.65:
                first=float((pos-p0)@direction)
            d=goal-pos
            distance=float(np.linalg.norm(d))
            if distance<.12:
                self.advance((0.,0.,0.))
                return Outcome(round(self.data.time-t,4),True,peak,self.min_height,self.tilt,
                               {"first_065_m":first,"heading_error_deg":abs(math.degrees(wrap(yaw-heading)))})
            a,b=math.cos(yaw),math.sin(yaw)
            error=wrap(math.atan2(d[1],d[0])-yaw)
            if abs(error)>.55 and distance>.45:
                cmd=(0.,0.,float(np.clip(1.2*error,-.5,.5)))
            else:
                x,y=.9*np.array([a*d[0]+b*d[1], -b*d[0]+a*d[1]])
                scale=min(1.,.40/max(math.hypot(x,y),1e-12))
                cmd=(float(np.clip(x*scale,-.16,.40)),float(np.clip(y*scale,-.20,.20)),
                     float(np.clip(.8*error,-.35,.35)) if distance>.45 else 0.)
            self.advance(cmd,kind="strip",speed=.40)
        return Outcome(round(self.data.time-t,4),False,peak,self.min_height,self.tilt,{"first_065_m":first})

    def low_rate(self, sign):
        anchor,heading=self.measured()
        self.advance((0.,0.,sign*.18),2.4,kind="strip")
        pos,yaw=self.measured()
        return Outcome(2.4,self.healthy() and sign*wrap(yaw-heading)>=.18,
                       float(np.linalg.norm(pos-anchor)),self.min_height,self.tilt,
                       {"signed_yaw_rad":sign*wrap(yaw-heading)})

def save(name,obj):
    (args.output/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")

def turn_ok(results):
    return all(x.success and x.drift<=.20 and x.min_height>.60 and x.tilt<20. for x in results)

def restart_ok(results):
    return all(x.success and x.drift<=.16 and x.min_height>.60 and x.tilt<20. for x in results)

begin=time.monotonic()
turn_sets=[(1.35,.65,0.),(1.45,.68,.10),(1.45,.70,.10),(1.55,.70,.12),
           (1.70,.70,.14),(1.85,.70,.14),(1.55,.68,.10),(1.60,.70,0.)]
training={"turn":{},"restart":[],"physics":{"dt":dt,"noslip":int(model.opt.noslip_iterations)}}
learned=dict(BASE_PROFILE)
for sign,key in ((1,"positive_turn"),(-1,"negative_turn")):
    rows=[]
    for parameters in turn_sets:
        profile={**BASE_PROFILE,key:parameters}
        outcomes=[Episode(yaw,profile).turn(yaw,sign*angle,tolerance,cap)
          for yaw in (-.12,.13) for angle,tolerance,cap in ((1.50,.55,.50),(1.55,.07,.45))]
        entry={"parameters":parameters,"valid":turn_ok(outcomes),
               "mean_s":statistics.mean(x.seconds for x in outcomes),
               "outcomes":[asdict(x) for x in outcomes]}
        rows.append(entry)
    training["turn"][key]=rows
    passing=[i for i in rows if i["valid"]]
    assert passing,key
    learned[key]=list(min(passing,key=lambda i:i["mean_s"])["parameters"])
    print("fitted",key,learned[key],[(i["parameters"],round(i["mean_s"],3),i["valid"]) for i in rows],flush=True)

for params in ((1.,0.,.40),(1.15,.65,.49),(1.25,.90,.50),(1.30,1.25,.50),
               (1.25,1.35,.50),(1.15,1.10,.48)):
    profile={**BASE_PROFILE,"restart":params}
    outputs=[Episode(math.pi/2+offset,profile).restart(math.pi/2,4.2,.90)
             for offset in (-.076,.06)]
    training["restart"].append({"parameters":params,"valid":restart_ok(outputs),
                                "mean_s":statistics.mean(x.seconds for x in outputs),
                                "outcomes":[asdict(x) for x in outputs]})
passing=[i for i in training["restart"] if i["valid"]]
assert passing
learned["restart"]=list(min(passing,key=lambda i:i["mean_s"])["parameters"])
save("calibration_trials.json",training)
save("learned_profile.json",learned)
print("fitted restart",learned["restart"],
      [(i["parameters"],round(i["mean_s"],3),i["valid"]) for i in training["restart"]],flush=True)

validation={}
for label,profile in (("baseline",BASE_PROFILE),("candidate",learned)):
    direct=[]
    restarts=[]
    low=[]
    for heading in (-.21,.19):
        for sign in (-1,1):
            ep=Episode(heading,profile)
            low.append(ep.low_rate(sign))
            ep.advance((0.,0.,0.),.82)
            low.append(ep.low_rate(sign))
            for angle,tolerance,cap in ((1.68,.55,.50),(1.42,.07,.45)):
                direct.append(Episode(heading,profile).turn(heading,sign*angle,tolerance,cap,"exit"))
    for offset in (-.11,.095):
        ep=Episode(math.pi/2+offset,profile)
        restarts.extend([ep.restart(math.pi/2,2.7,.76),ep.restart(math.pi/2,2.7,1.24)])
    p={"turn":[asdict(x) for x in direct],"low_rate":[asdict(x) for x in low],
       "restart":[asdict(x) for x in restarts],
       "passed":turn_ok(direct+low) and restart_ok(restarts),
       "turn_mean_s":round(statistics.mean(x.seconds for x in direct),3),
       "restart_mean_s":round(statistics.mean(x.seconds for x in restarts),3)}
    validation[label]=p
    print("qualification",label,p["passed"],len(direct),len(low),len(restarts),
          p["turn_mean_s"],p["restart_mean_s"],flush=True)
save("qualification.json",validation)
print("finished in",round(time.monotonic()-begin,2),"wall seconds")
assert validation["baseline"]["passed"]
assert validation["candidate"]["passed"]
