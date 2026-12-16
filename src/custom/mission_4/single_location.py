#!/usr/bin/env python3

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.sensor_mission import Mission
from mission_api import MissionResult, run_standalone  # noqa: E402
from custom.m4_navigation import Navigator
from custom.navigation import Navigator as DoorNavigator
from custom.m4_vlm import RoomWorker, assign_rooms, classify_views, combine_views
from geometry_msgs.msg import PoseStamped

DOOR_Y = (17.5, 10.5, 3.59)  # Published north-to-south door geometry.
# Two observed stopped recoveries consumed 11.4s of the old 18s alignment leg.
# Keep a fixed leg bound, allowing recovery time without relaxing pose freshness.
ROOM_HEADING_TIMEOUT = 30.
# Two post-alignment RGB frames are still required. Starter v2 delivers RGB
# irregularly (about 1-2 Hz with multi-second gaps measured for Mission 2), and
# the earlier 5 s bound failed a whole survey (ys_m4_opt_20261130.md).
IMAGE_WAIT_SECONDS = 12.
# ys-m24-opt-20261201 (custom/docs/experiments/ys_m24_opt_20261201.md):
# corridor legs use the 0.6 m/s simulator cap (Navigator default 0.38), room
# entry 0.35 m/s (was 0.20), and room-facing turns up to 0.6 rad/s (cap 0.7).
TRAVEL_SPEED = .60
ENTRY_SPEED = .35
FACE_MAX_TURN = .6
# The robot is stopped while the last view is scored: use more CPU threads.
FINAL_VLM_THREADS = max(1, min(8, os.cpu_count() or 1))
# Two-room decision (ys-m4-two-room-20261201): medical is recognized reliably on
# its own, cafeteria is usually mistaken for classroom on its own, but the two
# compare correctly within one run. If neither of the first two rooms is medical,
# they are classroom and cafeteria, and the third room must be medical. Offline
# on 53 saved surveys: 42/42 such decisions correct, smallest gap 1.64.
EARLY_DECISION = True
EARLY_MIN_GAP = 1.0


def _score_views(mission, views, tickets, timeout):
    """Scores for `views`: streamed worker results if available, else one batch.

    A worker failure (not a timeout) falls back to the original batch path on
    the same captured pixels within the same deadline.
    """
    worker = getattr(mission, '_vlm_worker', None)
    if worker is not None:
        try:
            if tickets is None:
                tickets = [worker.submit(view, threads=FINAL_VLM_THREADS) for view in views]
            return worker.collect(tickets, timeout=timeout)
        except TimeoutError:
            raise
        except Exception as exc:
            mission.log(f'[mission 4] streaming VLM failed ({exc}); scoring as one batch')
            mission._vlm_worker = None
            worker.close()
    return classify_views(views, timeout=timeout)


def two_room_decision(first, second, min_gap=EARLY_MIN_GAP):
    """(door_index, observation) for the first two visited rooms -> (answer, details) or None.

    Requires calibrated per-label scores. Returns None (survey the third room) when
    either room looks medical, scores are missing or invalid, or the classroom-vs-
    cafeteria comparison between the two rooms is closer than min_gap.
    """
    rooms = []
    for index, observation in (first, second):
        scores = observation.get('scores') if isinstance(observation, dict) else None
        if (not isinstance(scores, dict) or set(scores) != {'classroom', 'medical', 'cafeteria'}
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in scores.values())):
            return None
        rooms.append((index, scores, max(scores, key=scores.get)))
    if any(label == 'medical' for _, _, label in rooms):
        return None
    (a, sa, la), (b, sb, lb) = rooms
    gap = (sa['classroom']-sa['cafeteria']) - (sb['classroom']-sb['cafeteria'])
    if not math.isfinite(gap) or abs(gap) < min_gap:
        return None
    classroom, cafeteria = (a, b) if gap > 0 else (b, a)
    answer = [None] * 3
    answer[classroom], answer[cafeteria] = 'classroom', 'cafeteria'
    answer[3-a-b] = 'medical'
    return answer, {'method': 'two_room_medical_gated', 'visited_doors': [a, b],
                    'independent_labels': [la, lb], 'classroom_minus_cafeteria_gap': gap,
                    'inferred_medical_door': 3-a-b, 'min_gap': min_gap}


def _try_two_room_decision(mission, survey_order, by_door, remaining):
    """After two views: (answer, assignment, observations) or None to survey the third room.

    The first view was normally scored during the walk. If it is medical the
    rule cannot apply, so the robot continues without waiting for the second
    score. Any worker problem here also continues the normal three-room survey.
    """
    first, second = survey_order[:2]
    try:
        observation = mission._vlm_worker.collect([by_door[first][1]], timeout=remaining(30))[0]
        mission._check_respawn()
        scores = observation.get('scores') or {}
        if scores and max(scores, key=scores.get) == 'medical':
            return None
        other = mission._vlm_worker.collect([by_door[second][1]], timeout=remaining(30))[0]
        mission._check_respawn()
    except (TimeoutError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        if 'respawn' in str(exc).lower():
            raise
        mission.log(f'[mission 4] two-room decision skipped ({exc})')
        return None
    decision = two_room_decision((first, observation), (second, other))
    if decision is None:
        return None
    answer, details = decision
    observations = [{**combine_views([observation]), 'door': first},
                    {**combine_views([other]), 'door': second}]
    mission.log(f'[mission 4] two-room decision {answer}: {details}')
    return answer, details, observations


class Mission4(Mission):
    MISSION = 4

    def _navigate(self, nav, action, timeout):
        """Stop on a pose outage; retry only after sustained fresh poses, within budget.

        This does not reset or replace the shared estimator. A persistent loss
        remains a failed mission, and retries never extend the original leg.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._check_respawn()
            try:
                result = action(max(0., deadline - time.monotonic()))
                self._check_respawn()
                return result
            except RuntimeError as exc:
                self.stop()
                if not str(exc).startswith('Stale localization:'):
                    raise
                if self._recovery_attempts >= 3:
                    raise
                self._recovery_attempts += 1
                event = {'reason': str(exc), 'recovered': False}
                self._pose_recoveries.append(event)
                self.log('[mission 4] stopped: waiting up to 8s for fresh localization')
                started = time.monotonic()
                until = min(deadline, started + 8.)
                previous, advances = None, 0
                stable_since, last_advance = None, None
                while time.monotonic() < until:
                    self._check_respawn()
                    self.stop()
                    now = time.monotonic()
                    if last_advance is not None and now-last_advance > .5:
                        stable_since, advances = None, 0
                    message = self.latest('/custom/estimated_pose', PoseStamped, timeout=0.)
                    if message is not None:
                        stamp = (message.header.stamp.sec, message.header.stamp.nanosec)
                        if previous is not None and stamp > previous:
                            advances += 1
                            last_advance = now
                            if stable_since is None:
                                stable_since = now
                        elif previous is not None and stamp < previous:
                            stable_since, advances = None, 0
                        previous = stamp
                        if advances >= 2 and now-stable_since >= 1.:
                            # Preserve Navigator's own freshness gate as well.
                            nav.pose()
                            event.update(recovered=True, wait_seconds=time.monotonic()-started)
                            self.log('[mission 4] fresh localization resumed; retrying remaining leg')
                            break
                    time.sleep(min(.05, max(0., until-time.monotonic())))
                else:
                    event['wait_seconds'] = time.monotonic()-started
                    raise RuntimeError('Localization did not recover while stopped') from exc
        self.stop()
        raise TimeoutError('Navigation deadline reached')

    def _face_room(self, nav, deadline):
        while time.monotonic() < deadline:
            self._check_respawn()
            yaw = nav.pose()[2]
            error = math.atan2(math.sin(-yaw), math.cos(-yaw))
            if abs(error) < 0.06:
                self.stop()
                return
            # Small commands can leave the walking policy stationary just
            # outside the heading tolerance. Keep the same acceptance gate,
            # but use a bounded minimum turn until it is reached.
            turn = math.copysign(max(.18, min(FACE_MAX_TURN, abs(error))), error)
            self.cmd_vel(0, 0, turn)
            time.sleep(0.08)
        raise TimeoutError("could not face room before deadline")

    def _image(self, timeout=8.0):
        import numpy as np
        from PIL import Image as PILImage
        from sensor_msgs.msg import Image
        deadline = time.monotonic() + timeout
        message = self.latest("/camera/color/image_raw", Image, timeout=0.)
        previous = ((message.header.stamp.sec, message.header.stamp.nanosec)
                    if message is not None else None)
        fresh = 0
        while time.monotonic() < deadline:
            self._check_respawn()
            message = self.latest("/camera/color/image_raw", Image, timeout=0.)
            if message is not None:
                stamp = (message.header.stamp.sec, message.header.stamp.nanosec)
                if previous is None or stamp > previous:
                    previous = stamp
                    fresh += 1
                    if fresh >= 2:
                        encoding = message.encoding.lower()
                        if encoding not in ('rgb8', 'bgr8', 'rgba8', 'bgra8'):
                            raise RuntimeError('Unsupported RGB camera encoding')
                        channels = 4 if 'a' in encoding else 3
                        image = np.ndarray((message.height, message.width, channels),
                            dtype=np.uint8, buffer=message.data,
                            strides=(message.step, channels, 1))[:, :, :3]
                        if encoding.startswith('bgr'):
                            image = image[:, :, ::-1]
                        self._check_respawn()
                        self._last_image_stamp = list(stamp)
                        self._last_image_frame = message.header.frame_id
                        return PILImage.fromarray(image.copy())
            time.sleep(min(.04, max(0., deadline-time.monotonic())))
        raise TimeoutError('Fresh room camera frames unavailable after alignment')

    def _travel(self, nav, door_y, remaining):
        """Use a single corridor line and avoid repeated cross-corridor turns."""
        if not self._navigate(nav, lambda timeout: nav.route_to(
                16.0, door_y, tolerance=.18, timeout=timeout, speed=TRAVEL_SPEED),
                remaining(100)):
            raise RuntimeError('Could not reach room observation waypoint')

    def _check_respawn(self):
        """A public respawn rearranges targets; this attempt must not continue."""
        epoch = getattr(self, '_run_respawn_count', None)
        if epoch is not None and self.respawn_count != epoch:
            self.stop()
            raise RuntimeError('Public respawn invalidated mission observations; restart required')

    def _on_public_respawn(self, message):
        super()._on_public_respawn(message)
        # Also stop while the main thread is observing or awaiting the VLM.
        self.stop()

    def cmd_vel(self, vx=0., vy=0., wz=0.):
        # Serialize against the public notification so an old target cannot
        # issue another nonzero command after the respawn has been observed.
        with self._sensor_cv:
            if vx or vy or wz:
                self._check_respawn()
            # Slower turns keep the frame-to-frame scan displacement inside
            # the localization gate while aiming the camera through a door.
            super().cmd_vel(vx, vy, max(-.32, min(.32, wz)))

    def _camera_projection(self,nav,door):
        from rclpy.time import Time
        from rclpy.duration import Duration
        from scipy.spatial.transform import Rotation
        import numpy as np
        stamp=self._last_image_stamp
        until=time.monotonic()+1.2
        last_error=None
        while time.monotonic()<until:
            self._check_respawn()
            nav.pose()
            try:
                t=self._tf().lookup_transform(self._last_image_frame,'map',
                    Time(seconds=stamp[0],nanoseconds=stamp[1]),timeout=Duration(seconds=.05)).transform
                q=t.rotation;p=t.translation
                point=Rotation.from_quat([q.x,q.y,q.z,q.w]).apply([18.,DOOR_Y[door],1.2])+np.array([p.x,p.y,p.z])
                if point[2]<=0:raise RuntimeError('Door is behind camera')
                u=320+617.2*point[0]/point[2]
                self._projection_diagnostic={'image_stamp':stamp,'pose_stamp':list(nav.localizer._stamp),'optical_point':point.tolist(),'crop_center':u}
                return float(u)
            except Exception as exc:
                last_error=exc
                time.sleep(.02)
        raise RuntimeError('No synchronized camera transform: '+str(last_error))

    def _survey_heading(self, nav, aim, anchor):
        until = time.monotonic() + 32.
        try:
            while time.monotonic() < until:
                x, y, yaw = nav._observed_pose(until)
                error = math.atan2(math.sin(aim - yaw), math.cos(aim - yaw))
                dx, dy = anchor[0] - x, anchor[1] - y
                if abs(error) <= .10 and math.hypot(dx, dy) <= .22:
                    return
                vx = math.cos(yaw) * dx + math.sin(yaw) * dy
                vy = -math.sin(yaw) * dx + math.cos(yaw) * dy
                self.cmd_vel(max(-.14, min(.14, .9 * vx)), max(-.14, min(.14, .9 * vy)),
                             max(-.28, min(.28, 1.3 * error)))
                time.sleep(.06)
            raise RuntimeError('Camera heading did not settle at the observation point')
        finally:
            self.stop()

    def _capture_room(self,nav,door):
        anchor = nav.pose()[:2]
        corrected=None
        for attempt in range(3):
            self._check_respawn()
            px,py,current_yaw=nav.pose()
            yaw=math.atan2(DOOR_Y[door]-py,18.-px)
            error=math.atan2(math.sin(yaw-current_yaw),math.cos(yaw-current_yaw))
            aim=(yaw-math.copysign(min(.15,.75*abs(error)),error)) if corrected is None else corrected
            self._survey_heading(nav, aim, anchor)
            time.sleep(.30)
            image=self._image(timeout=IMAGE_WAIT_SECONDS)
            u=self._camera_projection(nav,door)
            pose=nav.pose()
            if math.isfinite(u) and 128<=u<=512:return image,pose,u
            corrected=pose[2]+math.atan2(320-u,617.2)
            self.log(f'[mission 4] timestamped doorway at {u:.1f}; correction target {corrected:.3f}')
        raise RuntimeError('Doorway could not be framed safely')

    def run(self) -> MissionResult:
        self._run_respawn_count = self.respawn_count
        self._recovery_attempts, self._pose_recoveries = 0, []
        self._vlm_worker = None
        started = time.monotonic()
        phases, views, images, tickets = {}, [], [], []
        answer, observations = [], []
        assignment=None
        try:
            self.begin_mission(4, timeout=30)
            self._tf()
            self._vlm_worker = RoomWorker()
            self._vlm_worker.warm((640,480))
            from sensor_msgs.msg import Image
            self.latest('/camera/color/image_raw', Image, timeout=0.)
            nav = Navigator(self, None)
            px, py, _ = nav.pose()
            phases['start_pose'] = [px, py]
            # The fast survey is calibrated around the public M3 exit. Do not
            # mistake an upstream failure in the cone room for a valid arrival.
            if not (13.0 <= px <= 17.5 and 10.8 <= py <= 12.0):
                if not (13.0 <= px <= 18.0 and 10.5 <= py <= 27.0):
                    raise RuntimeError('M4 start outside supported public corridor recovery')
                self.log('[mission 4] unexpected start: routing through public doors to observation area')
                recovery = DoorNavigator(self, None)
                if not recovery.route_to(14.0, 11.4, tolerance=.18, timeout=100., speed=.34):
                    raise RuntimeError('Could not recover M4 observation area: ' + recovery.last_failure)
                px, py, _ = nav.pose()
                if not (13.0 <= px <= 17.5 and 10.8 <= py <= 12.0):
                    raise RuntimeError('Observation area arrival not confirmed')
                phases['start_recovery'] = time.monotonic()-started
            approach_deadline=time.monotonic()+10
            origin_y=py
            observation_x=min(15.5,max(13.7,px))
            while time.monotonic()<approach_deadline:
                self._check_respawn()
                px,py,yaw=nav._observed_pose(approach_deadline);dx=observation_x-px;dy=origin_y-py
                if math.hypot(dx,dy)<.12:break
                vx=math.cos(yaw)*dx+math.sin(yaw)*dy
                vy=-math.sin(yaw)*dx+math.cos(yaw)*dy
                self.cmd_vel(max(-.45,min(.8,1.5*vx)),max(-.3,min(.3,1.5*vy)),max(-.5,min(.5,-1.5*yaw)))
                time.sleep(.04)
            else:raise RuntimeError('Observation-point approach failed')
            self.stop()
            phases['arrived'] = time.monotonic()-started
            # All geometry is public; room labels come only from camera inference.
            for index in (1,2):
                door_y = DOOR_Y[index]
                self._check_respawn()
                image,pose,u=self._capture_room(nav,index)
                capture_dir = os.getenv('HAIC_M4_CAPTURE_DIR')
                capture = Path(capture_dir) if capture_dir else None
                if capture is not None:
                    capture.mkdir(parents=True, exist_ok=True)
                    image.save(capture/f'view-{index}.png')
                images.append(image)
                tickets.append((index,self._vlm_worker.submit(image, threads=2, crop_center=u)))
                views.append({'door':index,'pose':list(pose),'crop_center':u,'stamp':self._last_image_stamp,'projection':self._projection_diagnostic})
                phases[f'image_{index}'] = time.monotonic()-started
            observations = self._vlm_worker.collect([ticket for index,ticket in sorted(tickets)], timeout=30)
            import itertools
            labels=('classroom','medical','cafeteria')
            ranked=sorted([(sum(observations[j]['scores'][order[i]] for j,i in enumerate((1,2))),order) for order in itertools.permutations(labels)],reverse=True)
            gap=ranked[0][0]-ranked[1][0]
            answer=list(ranked[0][1]);assignment={'method':'two_view_trained_vlm_ensemble','margin':gap,'observed_doors':[1,2]}
            if gap < .20:
                image,pose,u=self._capture_room(nav,0)
                if capture is not None:
                    image.save(capture/'view-0.png')
                views.append({'door':0,'pose':list(pose),'crop_center':u,'stamp':self._last_image_stamp,'projection':self._projection_diagnostic})
                extra=self._vlm_worker.collect([self._vlm_worker.submit(image,threads=2,crop_center=u)],timeout=30)[0]
                observations=[extra,*observations]
                answer,assignment=assign_rooms(observations,min_margin=.05)
                phases['fallback']=time.monotonic()-started
            phases['recognized'] = time.monotonic()-started
            self._check_respawn()
            y = DOOR_Y[answer.index('classroom')]
            if not nav.deliver_room(y,timeout=60):raise RuntimeError('Room delivery failed')
            phases['entered'] = time.monotonic()-started
            return self.result(rooms=answer, vlm_observations=observations, room_assignment=assignment,
                               views=views, phase_seconds=phases, pose_recoveries=self._pose_recoveries, experiment='two-view-canonical-vlm-v4-recovery')
        except Exception as exc:
            self.log(f'[mission 4] incomplete: {exc}; phases {phases}')
            return self.result(rooms=[], error=str(exc), diagnostic_predicted_rooms=answer, vlm_observations=observations, room_assignment=assignment, views=views, phase_seconds=phases,
                               pose_recoveries=self._pose_recoveries, experiment='two-view-canonical-vlm-v4-recovery')
        finally:
            if self._vlm_worker is not None:
                self._vlm_worker.close()
            self.stop()

    def _baseline_run(self) -> MissionResult:
        self._run_respawn_count = self.respawn_count
        observations, answer, view_metadata = [], [], []
        vlm_retries = []
        assignment = None
        deadline = time.monotonic() + 600
        started = time.monotonic()
        stage = 'begin'
        self._recovery_attempts, self._pose_recoveries = 0, []
        phases = {}

        def mark(name):
            # Diagnostics only (ys-m4-opt-20261130); no behaviour depends on it.
            phases[name] = round(time.monotonic()-started, 3)

        def remaining(limit):
            self._check_respawn()
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise TimeoutError("room survey deadline reached")
            return min(limit, seconds)

        self._vlm_worker, tickets = None, []
        try:
            if not os.getenv('HAIC_VLM_BASE_URL'):
                try:
                    # Load the local model and measure its neutral reference
                    # while walking; views are scored as they are captured.
                    self._vlm_worker = RoomWorker()
                except Exception as exc:
                    self.log(f'[mission 4] streaming VLM unavailable ({exc}); batch survey')
            if self._vlm_worker is not None:
                from sensor_msgs.msg import Image
                # Subscribe now (nonblocking) so a frame size is cached by warm-up.
                self.latest("/camera/color/image_raw", Image, timeout=0.)
            self.begin_mission(4, timeout=remaining(60))
            self._check_respawn()
            nav = Navigator(self, None)
            mark('begin')
            if self._vlm_worker is not None:
                worker = self._vlm_worker

                def warm(wait):
                    # In a chain Mission 4 starts before any frame is cached; wait
                    # briefly off the main thread rather than measure the reference
                    # in front of the first view (about 15 s of extra backlog).
                    try:
                        frame = self.latest("/camera/color/image_raw", Image, timeout=wait)
                        if frame is not None:
                            worker.warm((frame.width, frame.height))
                        else:
                            self.log('[mission 4] no camera frame; first view measures the reference')
                    except Exception as exc:
                        self.log(f'[mission 4] VLM warm-up not sent ({exc})')
                if self.latest("/camera/color/image_raw", Image, timeout=0.) is not None:
                    warm(0.)
                else:
                    import threading
                    threading.Thread(target=warm, args=(5.,), daemon=True).start()
            # Sweep from the nearer end of the corridor: both end rooms must be
            # seen, so this only removes the walk back past the start point
            # (e.g. after a mission ending in the south). Answers stay north->south.
            survey_order = [0, 1, 2]
            y_now = nav.pose()[1]
            if abs(y_now-DOOR_Y[2]) < abs(y_now-DOOR_Y[0]):
                survey_order.reverse()
            by_door, early = {}, None
            for visit, index in enumerate(survey_order):
                door_y = DOOR_Y[index]
                stage = f'survey door {door_y}'
                self._travel(nav, door_y, remaining)
                mark(f'travel_{visit}')
                self._navigate(nav, lambda timeout: self._face_room(
                    nav, time.monotonic()+timeout), remaining(ROOM_HEADING_TIMEOUT))
                mark(f'face_{visit}')
                # The forward heading gives an actual sensor view, with no
                # assumed room labels. No cached pre-turn image is accepted.
                for yaw in (0.,):
                    if not self._navigate(nav, lambda timeout: nav.face(yaw, timeout=timeout), remaining(8)):
                        raise RuntimeError('Room observation heading was not reached')
                    self.stop()
                    time.sleep(remaining(.3))
                    image = self._image(timeout=remaining(IMAGE_WAIT_SECONDS))
                    capture = os.getenv('HAIC_M4_CAPTURE_DIR')
                    if capture:
                        directory = Path(capture)
                        directory.mkdir(parents=True, exist_ok=True)
                        image.save(directory / f'view-{index}.png')  # north=0
                    mark(f'image_{visit}')
                    ticket = None
                    if self._vlm_worker is not None:
                        try:
                            # The robot may wait for the second and third views.
                            ticket = self._vlm_worker.submit(
                                image, threads=FINAL_VLM_THREADS if visit >= 1 else None)
                        except Exception as exc:
                            self.log(f'[mission 4] streaming VLM failed ({exc}); batch survey')
                            self._vlm_worker.close()
                            self._vlm_worker = None
                    by_door[index] = (image, ticket, {
                        'door_y': door_y, 'visit': visit, 'stamp': self._last_image_stamp,
                        'estimated_pose': list(nav.pose()),
                        'elapsed_seconds': time.monotonic()-started})
                if visit == 1 and EARLY_DECISION and self._vlm_worker is not None:
                    stage = 'two-room decision'
                    early = _try_two_room_decision(self, survey_order, by_door, remaining)
                    if early is not None:
                        mark('early_decision')
                        break
            if early is not None:
                answer, assignment, observations = early
                view_metadata = [by_door[index][2] for index in survey_order[:2]]
            else:
                view_metadata = [by_door[index][2] for index in range(3)]
                images = [by_door[index][0] for index in range(3)]
                tickets = [by_door[index][1] for index in range(3)]
                stage = 'VLM survey inference'
                raw = _score_views(self, images, tickets if self._vlm_worker else None,
                                        timeout=remaining(240))
                self._check_respawn()
                observations = [combine_views([item]) for item in raw]
                # A small nonzero margin is a rejection threshold, not a calibrated
                # confidence probability. Record it for simulation calibration.
                try:
                    answer, assignment = assign_rooms(observations, min_margin=.25)
                except ValueError as exc:
                    if str(exc) != 'VLM scores do not distinguish a room assignment':
                        raise
                    stage = 'VLM crop retry'
                    # Reuse actual captured pixels; this adds a second view of
                    # the evidence, not an independent sensor observation.
                    crops = []
                    boxes = []
                    for index, image in enumerate(images):
                        width, height = image.size
                        box = (width//10, 0, 9*width//10, 4*height//5)
                        crop = image.crop(box)
                        crops.append(crop)
                        boxes.append(list(box))
                        capture = os.getenv('HAIC_M4_CAPTURE_DIR')
                        if capture:
                            crop.save(Path(capture) / f'crop-{index}.png')
                    vlm_retries.append({'reason': str(exc), 'crop_boxes': boxes,
                                        'source': 'same captured camera frames'})
                    self.log('[mission 4] ambiguous VLM survey; scoring fixed room crops once')
                    cropped = _score_views(self, crops, None, timeout=remaining(180))
                    self._check_respawn()
                    observations = [combine_views([full, crop]) for full, crop in zip(raw, cropped)]
                    answer, assignment = assign_rooms(observations, min_margin=.25)
            mark('vlm')
            self.log(f"[mission 4] VLM assignment {answer}: {assignment}")
            if self._vlm_worker is not None:
                self._vlm_worker.close()
                self._vlm_worker = None
            classroom_y = DOOR_Y[answer.index("classroom")]
            stage = 'classroom return'
            self._travel(nav, classroom_y, remaining)
            mark('return_travel')
            self._navigate(nav, lambda timeout: self._face_room(
                nav, time.monotonic()+timeout), remaining(ROOM_HEADING_TIMEOUT))
            mark('return_face')
            stage = 'classroom entry'
            # Aim well inside the published room, rather than stopping only
            # 0.4m beyond a doorway using a drifting global pose estimate.
            reached = self._navigate(nav, lambda timeout: nav.goto(
                20.0, classroom_y, tolerance=.15, timeout=timeout, speed=ENTRY_SPEED), remaining(40))
            if not reached:
                raise RuntimeError("could not enter the classroom")
            self._check_respawn()
            mark('entered')
            self.log(f'[mission 4] phases {phases}')
            return self.result(rooms=answer, vlm_observations=observations, phase_seconds=phases,
                               survey_order=survey_order,
                               early_decision=early is not None,
                               pose_recoveries=self._pose_recoveries,
                               vlm_retries=vlm_retries,
                               room_assignment=assignment, views=view_metadata,
                               elapsed_seconds=time.monotonic()-started)
        except Exception as exc:
            invalidated = self.respawn_count != self._run_respawn_count
            if invalidated:
                # Keep diagnostics about the failure, but never submit labels
                # or views from the previous room layout to the referee.
                answer, observations, view_metadata, vlm_retries = [], [], [], []
                assignment = None
            self.log(f"[mission 4] incomplete: {exc}; phases {phases}")
            return self.result(rooms=answer, vlm_observations=observations, phase_seconds=phases,
                               pose_recoveries=self._pose_recoveries,
                               vlm_retries=vlm_retries,
                               room_assignment=assignment, views=view_metadata,
                               failed_stage=stage, error=str(exc),
                               observations_invalidated=invalidated,
                               restart_required=invalidated,
                               respawns_during_run=self.respawn_count-self._run_respawn_count,
                               elapsed_seconds=time.monotonic()-started)
        finally:
            if getattr(self, '_vlm_worker', None) is not None:
                self._vlm_worker.close()
                self._vlm_worker = None
            self.stop()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission4))
