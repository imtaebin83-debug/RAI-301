#!/usr/bin/env python3

from __future__ import annotations

import sys
import math
import time
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.sensor_mission import Mission
from mission_api import MissionResult, run_standalone  # noqa: E402
from custom.mission_2.navigation import Navigator
from custom.mission_2.perception import ConeSensor

# ys-m2-opt-20261130 (custom/docs/experiments/ys_m2_opt_20261130.md):
# Survey from the corridor end on the published doorway axis, not from inside the cone room. From
# y=22.3 the camera footprint started at y~24.6, so the cone bodies (y~24.7) were cut by the image
# bottom and the side cones (31 deg off-axis) by the image sides: detections varied 0-10 per survey
# and one cut-off cone gave a 0.26 m bias. From y=20.6 all three cones are in one straight view.
SURVEY_Y = 20.15
# ys-m24-opt-20261201: 20.15 is the published Mission 2 start pose (cone-room door). From 20.6 the
# side cones sat ~20 deg off-axis, near the ~27 deg image edge; with the 0.07 rad face tolerance
# a cone could touch the edge and be rejected (3/15 runs needed a second heading). 0.45 m further
# back adds ~2 deg of margin; the image bottom still falls well short of the cones.
# End the survey once 4 detections agree; wait up to 6 s because v2 RGB delivery varies 0-9 frames/s.
SURVEY_MAX_SECONDS = 6.0
SURVEY_EARLY_DETECTIONS = 4
# Leave a heading after 2 s and 8 projected frames with no detection at all (was: wait the full 6 s).
SURVEY_EMPTY_GIVE_UP = (2.0, 8)
# Previously 0.18 (no measured basis). 0.30 kept official stop errors <= 0.09 m in 6 runs.
APPROACH_SPEED = .45  # ys-m24-opt-20261201 (was .30; stop errors <= 0.11 m at .30 in 36 runs)
# ys-m24-opt-20261201: the walk to the survey point (often the whole transition
# from the previous mission) uses the 0.6 m/s simulator cap; Navigator default 0.38.
TRAVEL_SPEED = .60
# The previous 3.5 m measured-approach bound, measured from the old survey point; the point
# moved back 1.7 m, so the bound moves with it.
MAX_APPROACH_M = 5.2


class Mission2(Mission):
    MISSION = 2

    def __init__(self) -> None:
        super().__init__()

    def _check_respawn(self):
        """A public respawn rearranges targets; this attempt must not continue."""
        epoch = getattr(self, '_run_respawn_count', None)
        if epoch is not None and self.respawn_count != epoch:
            self.stop()
            raise RuntimeError('Public respawn invalidated mission observations; restart required')

    def _on_public_respawn(self, message):
        super()._on_public_respawn(message)
        # Also stop while the main thread is collecting cone observations.
        self.stop()

    def cmd_vel(self, vx=0., vy=0., wz=0.):
        # Serialize against the public notification so an old target cannot
        # issue another nonzero command after the respawn has been observed.
        with self._sensor_cv:
            if vx or vy or wz:
                self._check_respawn()
            super().cmd_vel(vx, vy, wz)

    def run(self) -> MissionResult:
        import threading
        from collections import deque
        from custom.mission_2.moving_observation import observe_moving
        self._run_respawn_count=self.respawn_count
        started=time.monotonic();phases={};result={};target=None;thread=None;accepted=None;perception_frozen=False;through_door=False
        stop_event=threading.Event();stable=0;stable_stamp=None;path_m=0.;previous_xy=None
        trace=[];settled=deque(maxlen=4);command=(0.,0.,0.)
        try:
            self.begin_mission(2,timeout=30)
            color=self.params.get('color') or self.m2_color
            if color not in ('blue','green','orange'):raise RuntimeError('Missing valid cone color')
            nav=Navigator(self,None);self._tf()
            phases['begin']=time.monotonic()-started
            thread=threading.Thread(target=observe_moving,args=(self,nav,color,stop_event,result),daemon=True)
            thread.start()
            deadline=time.monotonic()+60
            initial=nav.pose()
            if not (13.1<initial[0]<17.9 and initial[1]<21.):
                if not nav.route_to(15.5,20.15,timeout=35,speed=.6):raise RuntimeError('Could not reach cone doorway')
            while time.monotonic()<deadline:
                self._check_respawn()
                px,py,yaw=nav._observed_pose(deadline)
                trace.append([round(time.monotonic()-started,4),px,py,yaw,*command,stable,list(nav.localizer._stamp)])
                if previous_xy is not None:path_m+=math.hypot(px-previous_xy[0],py-previous_xy[1])
                previous_xy=(px,py)
                if 'error' in result:raise RuntimeError(result['error'])
                estimate=result.get('estimate')
                if not perception_frozen and estimate is not None:
                    d=estimate['detection'];new_target=(d.x,d.y+.08-.75)
                    if not all(math.isfinite(v) for v in new_target) or math.hypot(new_target[0]-px,new_target[1]-py)>9.:
                        raise RuntimeError('Measured cone target outside approach range')
                    if target is None:
                        phases['recognized']=time.monotonic()-started
                        self.log(f'[mission 2 fast] {color} measured target {new_target}')
                    accepted=estimate;target=new_target
                    if py>=20.4:
                        perception_frozen=True;stop_event.set()
                        phases['target_locked']=time.monotonic()-started
                if target is not None and not through_door:
                    wall_x=px+(target[0]-px)*max(0.,21.-py)/max(.1,target[1]-py)
                    if py>=21. or (py>=20.2 and abs(wall_x-15.5)<.3):through_door=True
                gx,gy=(15.5,20.6) if target is None else target
                if target is not None and not through_door:gx,gy=15.5,22.2
                if 20.75<py<21.25 and abs(px-15.5)>.52:raise RuntimeError('Cone doorway clearance rejected')
                dx,dy=gx-px,gy-py;distance=math.hypot(dx,dy)
                final_distance=math.hypot(target[0]-px,target[1]-py) if target else None
                if target is not None and (final_distance<.07 or (stable>0 and final_distance<.10)):
                    self.stop();command=(0.,0.,0.)
                    if stable_stamp!=nav.localizer._stamp:
                        stable+=1;stable_stamp=nav.localizer._stamp
                        settled.append((time.monotonic(),px,py))
                    if len(settled)>=4:
                        span=settled[-1][0]-settled[0][0]
                        motion=max(math.hypot(a[1]-b[1],a[2]-b[2]) for a in settled for b in settled)
                        if span>=.28 and motion<.025:break
                elif target is None and distance<.12:
                    self.stop()
                    if time.monotonic()-started>15:raise RuntimeError('No stable moving cone detection')
                else:
                    stable=0;settled.clear()
                    velocity=1. if distance>1.3 else min(.45,max(.12,.9*distance))
                    heading=math.atan2(math.sin(math.atan2(dy,dx)-yaw),math.cos(math.atan2(dy,dx)-yaw))
                    vx=velocity*math.cos(heading);vy=velocity*math.sin(heading)
                    scale=min(1.,(1. if vx>=0 else .4)/max(abs(vx),1e-9),.35/max(abs(vy),1e-9))
                    turn_error=heading if through_door else math.atan2(math.sin(math.pi/2-yaw),math.cos(math.pi/2-yaw))
                    wz=max(-1.,min(1.,2.2*turn_error)) if distance>.55 else 0.
                    command=(vx*scale,vy*scale,wz)
                    self.cmd_vel(*command)
                time.sleep(.035)
            else:raise RuntimeError('Cone approach deadline reached')
            phases['approach']=time.monotonic()-started
            self.stop();self._check_respawn()
            px,py,yaw=nav.pose();error=math.hypot(target[0]-px,target[1]-py)
            if error>=.10:raise RuntimeError('Settled stop moved outside measured cone target')
            phases['verified']=time.monotonic()-started
            return self.result(color=color,reached=True,cone_xy=[accepted['detection'].x,accepted['detection'].y],
                phase_seconds=phases,final_stop={'estimated_pose':[px,py,yaw],'target_xy':list(target),'error_m':error,'settle_seconds':span,'settled_motion_m':motion},
                final_pose_error_m=error,observations=accepted['observations'],sensor_counts=result['counts'],
                capture_stamp_ns=accepted['stamp_ns'],estimated_path_m=path_m,motion_trace=trace,experiment='m2-moving-v10')
        except Exception as exc:
            return self.result(reached=False,error=str(exc),phase_seconds=phases,sensor_counts=result.get('counts'),
                               target_xy=target,estimated_path_m=path_m,motion_trace=trace,experiment='m2-moving-v10')
        finally:
            self.stop();stop_event.set()
            if thread is not None:thread.join(timeout=1.)


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission2))
