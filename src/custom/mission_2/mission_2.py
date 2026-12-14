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
from custom.navigation import Navigator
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
        self._run_respawn_count = self.respawn_count
        deadline = time.monotonic() + 240.
        measurements = []
        final_stop = None
        # Phase timings (monotonic seconds since run() start) for optimization reports only.
        started = time.monotonic()
        phases = {}

        def mark(name):
            phases[name] = round(time.monotonic() - started, 3)

        def remaining(limit):
            self._check_respawn()
            value = deadline - time.monotonic()
            if value <= 0:
                raise TimeoutError('Cone mission deadline reached')
            return min(value, limit)

        try:
            self.begin_mission(2, timeout=remaining(30.))
            color = self.params.get("color") or self.m2_color
            self.log(f"[mission 2] target cone: {color}")
            if color not in ('blue', 'green', 'orange'):
                return self.result(error='Missing valid cone color in planner parameters', reached=False)
            self._check_respawn()
            nav = Navigator(self, None)
            # These are published doorway coordinates, not hidden cone positions.
            mark('begin')
            if not nav.route_to(15.5, SURVEY_Y, timeout=remaining(140.), speed=TRAVEL_SPEED):
                raise RuntimeError('Could not reach cone observation point')
            mark('observation_point')
            sensor = ConeSensor(self, nav)
            detection = None
            for yaw in (math.pi/2, math.pi/2-.4, math.pi/2+.4):
                if not nav.face(yaw, timeout=remaining(12.)):
                    raise RuntimeError('Could not face cone survey heading')
                detection = sensor.observe_cone(color, seconds=remaining(SURVEY_MAX_SECONDS),
                                                early_detections=SURVEY_EARLY_DETECTIONS,
                                                give_up=SURVEY_EMPTY_GIVE_UP)
                mark(f'survey_{len([k for k in phases if k.startswith("survey_")])}')
                self._check_respawn()
                if detection is not None:
                    break
            if detection is None:
                return self.result(error=f'No stable RGB-D detection of {color} cone', reached=False)
            self._check_respawn()
            self.log(f'[mission 2] sensor cone estimate: ({detection.x:.2f}, {detection.y:.2f})')
            # Preserve the baseline's 8cm surface correction until measured
            # simulation data supports changing it. It is not a measured radius.
            surface_correction = .08
            target = (detection.x, detection.y + surface_correction - .75)
            px, py, yaw = nav.pose()
            if not all(math.isfinite(value) for value in (px, py, yaw)):
                raise RuntimeError('Nonfinite sensor pose before cone approach')
            distance = math.hypot(target[0]-px, target[1]-py)
            measurements.append({'surface_xy': [detection.x, detection.y],
                                 'target_xy': list(target), 'error_m': distance})
            if distance > MAX_APPROACH_M:
                raise RuntimeError('Measured cone approach exceeds observation-point range')
            # Live testing confirmed that the fixed camera loses the cone even
            # during approach. Navigate to the fresh measured target using the
            # shared continuous LiDAR pose, as the passing baseline does.
            if not nav.goto(*target, tolerance=.08, timeout=remaining(40.), speed=APPROACH_SPEED):
                raise RuntimeError('Final cone approach was not reached')
            mark('approach')
            # Mission 2 judges position only. An extra final rotation can move
            # the pelvis out of the reached stop box and trigger pose drift.
            # Hold the arrival heading, let walking settle, then verify position.
            self.stop()
            settle_seconds = remaining(.5)
            time.sleep(settle_seconds)
            self._check_respawn()
            vx, vy, yaw = nav.pose()
            if not all(math.isfinite(value) for value in (vx, vy, yaw)):
                raise RuntimeError('Nonfinite sensor pose at final cone stop')
            error = math.hypot(target[0]-vx, target[1]-vy)
            final_stop = {'estimated_pose': [vx, vy, yaw], 'target_xy': list(target),
                          'error_m': error, 'settle_seconds': settle_seconds}
            if error >= .15:
                raise RuntimeError('Settled stop moved outside the estimated cone target')
            self._check_respawn()
            mark('verified')
            return self.result(color=color, reached=True, phase_seconds=phases,
                cone_xy=[detection.x, detection.y], measurements=measurements,
                surface_correction_m=surface_correction,
                final_leg_m=distance, final_pose_error_m=error,
                final_stop=final_stop,
                final_verification='settled_sensor_pose_against_fresh_cone_target')
        except Exception as exc:
            invalidated = self.respawn_count != self._run_respawn_count
            return self.result(error=str(exc), reached=False, phase_seconds=phases,
                               measurements=[] if invalidated else measurements,
                               final_stop=None if invalidated else final_stop,
                               observations_invalidated=invalidated,
                               restart_required=invalidated,
                               respawns_during_run=self.respawn_count-self._run_respawn_count)
        finally:
            self.stop()


# Moving RGB-D controller; explicit opt-out preserves the stationary controller.
import os
if os.getenv('HAIC_M2_MOVING', '1') != '0':
    from custom.mission_2.moving import Mission2


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission2))
