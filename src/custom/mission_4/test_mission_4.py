"""CPU regressions; these do not assert simulator success."""
import itertools
import unittest
from types import SimpleNamespace, MethodType
from unittest.mock import Mock, patch

import numpy as np
from sensor_msgs.msg import Image

from custom.mission_4.mission_4 import Mission4, ROOM_HEADING_TIMEOUT
from custom.mission_4 import mission_4 as m4
from custom.mission_4 import evaluate
from custom.vlm import ROOM_LABELS, assign_rooms, classify_views, combine_views
from custom.mission_4.room_scoring import calibrated_observation, score_room_image


# Run-level tests below exercise the original batch path: the streaming worker
# is made unavailable, which is the same fallback a failed worker start takes.
# StreamingWorkerTests patch RoomWorker explicitly with a fake.
_no_stream = patch('custom.mission_4.mission_4.RoomWorker',
                   side_effect=RuntimeError('streaming disabled in CPU tests'))


def setUpModule():
    _no_stream.start()


def tearDownModule():
    _no_stream.stop()


def mission_stub(**kwargs):
    obj = SimpleNamespace(respawn_count=0, **kwargs)
    obj._check_respawn = MethodType(Mission4._check_respawn, obj)
    return obj


def observation(label):
    return {'label': label, 'scores': {key: -1. if key == label else -9. for key in ROOM_LABELS}}


class RoomEvidenceTests(unittest.TestCase):
    def test_calibration_corrects_independent_bias_without_changing_joint_margin(self):
        bias = {'classroom': -12., 'medical': -2., 'cafeteria': -15.}
        raw = [{'label': 'medical', 'scores': {
                    label: bias[label] + (4. if label == actual else -1.)
                    for label in ROOM_LABELS}} for actual in ROOM_LABELS]
        corrected = [calibrated_observation(item, {'scores': bias}, (640,480)) for item in raw]
        self.assertEqual([item['label'] for item in corrected], list(ROOM_LABELS))
        before, before_details = assign_rooms(raw, min_margin=.25)
        after, after_details = assign_rooms(corrected, min_margin=.25)
        self.assertEqual(before, after)
        self.assertAlmostEqual(before_details['runner_up_margin'], after_details['runner_up_margin'])
        self.assertEqual(raw[0]['label'], 'medical')
        self.assertEqual(corrected[0]['raw_scores'], raw[0]['scores'])
        self.assertEqual(corrected[0]['text'], corrected[0]['label'])

    def test_invalid_neutral_scores_and_overflow_are_rejected(self):
        raw = observation('classroom')
        for scores in ({'classroom': 0.}, dict.fromkeys(ROOM_LABELS, float('nan')),
                       dict.fromkeys(ROOM_LABELS, True)):
            with self.assertRaises(ValueError):
                calibrated_observation(raw, {'scores': scores}, (640,480))
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            calibrated_observation({'scores': dict.fromkeys(ROOM_LABELS, 1e308)},
                                   {'scores': dict.fromkeys(ROOM_LABELS, -1e308)}, (640,480))

    def test_neutral_reference_is_cached_per_resolution_and_is_not_a_room_view(self):
        import tempfile
        from pathlib import Path
        from PIL import Image as PILImage
        seen = []
        def score(path):
            with PILImage.open(path) as image:
                seen.append((image.size, image.getpixel((0,0))))
            return observation('medical')
        cache = {}
        with tempfile.TemporaryDirectory() as directory:
            for index, size in enumerate(((40,30), (40,30), (20,15))):
                path = Path(directory)/f'{index}.png'
                PILImage.new('RGB', size, (10,20,30)).save(path)
                result = score_room_image(path, score, cache)
                self.assertEqual(result['calibration']['size'], list(size))
        self.assertEqual([color for _,color in seen],
                         [(127,127,127), (10,20,30), (10,20,30), (127,127,127), (10,20,30)])
        self.assertEqual(len(cache), 2)

    def test_manifest_has_six_distinct_orders_and_prior_mission_endpoint(self):
        cases = evaluate.cases()
        self.assertEqual(len({tuple(case['room_order']) for case in cases}), 6)
        self.assertTrue(any(case['missions'] == [2, 4] for case in cases))
        self.assertEqual(sum(case['split'] == 'held-out' for case in cases), 3)

    def test_all_six_permutations_use_view_scores(self):
        for order in itertools.permutations(ROOM_LABELS):
            evidence = [combine_views([observation(label), observation(label)]) for label in order]
            self.assertEqual(assign_rooms(evidence, min_margin=.25)[0], list(order))

    def test_repeated_views_are_averaged_not_counted_as_independent_rooms(self):
        item = observation('classroom')
        self.assertEqual(combine_views([item, item])['scores'], item['scores'])

    def test_disagreeing_api_views_do_not_fabricate_labels(self):
        with self.assertRaises(ValueError):
            combine_views([{'label': 'medical'}, {'label': 'classroom'}])

    def test_nonfinite_scores_and_empty_views_are_rejected(self):
        item = observation('classroom')
        item['scores']['medical'] = float('nan')
        for views in ([], [item]):
            with self.assertRaises(ValueError):
                combine_views(views)

    def test_small_assignment_margin_is_rejected(self):
        items = [observation(label) for label in ROOM_LABELS]
        items[1]['scores'] = {'medical': -1., 'cafeteria': -1.01, 'classroom': -9.}
        items[2]['scores'] = {'medical': -1.01, 'cafeteria': -1., 'classroom': -9.}
        with self.assertRaises(ValueError):
            assign_rooms(items, min_margin=.25)

    def test_batch_timeout_and_cpu_only_worker(self):
        with patch('custom.vlm.subprocess.run') as run, \
             patch.dict('os.environ', {}, clear=True):
            run.return_value = SimpleNamespace(returncode=0, stdout='[{"label":"medical"}]')
            image = Mock()
            self.assertEqual(classify_views([image], timeout=3)[0]['label'], 'medical')
            self.assertEqual(run.call_args.kwargs['timeout'], 3)
            self.assertEqual(run.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '')


class HeadingTests(unittest.TestCase):
    def test_small_heading_error_overcomes_deadband_without_relaxing_tolerance(self):
        for sign in (-1., 1.):
            nav = Mock()
            nav.pose.side_effect = [(16., 3.5, sign*.09), (16., 3.5, sign*.04)]
            mission = mission_stub(stop=Mock(), cmd_vel=Mock())
            with patch('custom.mission_4.mission_4.time.monotonic', return_value=0.), \
                 patch('custom.mission_4.mission_4.time.sleep'):
                Mission4._face_room(mission, nav, 1.)
            mission.cmd_vel.assert_called_once_with(0, 0, -sign*.18)
            mission.stop.assert_called_once()


class CameraTests(unittest.TestCase):
    def image(self, sec, encoding='bgr8'):
        item = Image()
        item.header.stamp.sec = sec
        item.encoding = encoding
        item.width, item.height, item.step = 2, 2, 8
        item.data = bytes([1, 2, 3, 4, 5, 6, 255, 255] * 2)
        return item

    def test_two_post_alignment_frames_required_and_padding_ignored(self):
        mission = mission_stub(latest=Mock(side_effect=[self.image(1), self.image(1),
                                                         self.image(2), self.image(3)]))
        with patch('custom.mission_4.mission_4.time.sleep'):
            image = Mission4._image(mission, timeout=1.)
        np.testing.assert_array_equal(np.asarray(image)[0], [[3, 2, 1], [6, 5, 4]])
        self.assertEqual(mission._last_image_stamp, [3, 0])

    def test_stalled_camera_times_out(self):
        mission = mission_stub(latest=Mock(return_value=self.image(1)))
        with patch('custom.mission_4.mission_4.time.monotonic', side_effect=[0., 0., .1, 2.]), \
             patch('custom.mission_4.mission_4.time.sleep'):
            with self.assertRaises(TimeoutError):
                Mission4._image(mission, timeout=.5)

    def test_begin_failure_stops_and_reports_stage(self):
        mission = mission_stub(begin_mission=Mock(side_effect=TimeoutError('missing sim')),
                                  stop=Mock(), log=Mock(), result=lambda **data: data)
        result = Mission4.run(mission)
        self.assertEqual(result['failed_stage'], 'begin')
        self.assertEqual(result['rooms'], [])
        mission.stop.assert_called_once()

    def test_travel_uses_one_central_corridor_goal(self):
        nav = Mock()
        Mission4._travel(SimpleNamespace(_navigate=lambda nav, action, timeout: action(timeout)), nav, 17.5, lambda limit: limit)
        from custom.mission_4.mission_4 import TRAVEL_SPEED
        nav.route_to.assert_called_once_with(16.0, 17.5, tolerance=.18, timeout=100,
                                             speed=TRAVEL_SPEED)
        nav.goto.assert_not_called()

    def test_failed_waypoint_prevents_room_entry(self):
        nav = Mock()
        nav.pose.return_value = (16., 11., 0.)
        nav.route_to.return_value = False
        with self.assertRaises(RuntimeError):
            Mission4._travel(SimpleNamespace(_navigate=lambda nav, action, timeout: action(timeout)), nav, 17.5, lambda limit: limit)
        nav.goto.assert_not_called()

    def test_correct_room_labels_do_not_hide_failed_delivery(self):
        mission = mission_stub(begin_mission=Mock(return_value=None), stop=Mock(),
            log=Mock(), result=lambda **data: data, _travel=Mock(), _face_room=Mock(),
            _image=Mock(return_value=Mock()), _last_image_stamp=[2, 0],
            _navigate=lambda nav, action, timeout: action(timeout))
        nav = Mock()
        nav.pose.return_value = (16.7, 3.59, 0.)
        nav.goto.return_value = False
        labels = ('medical', 'cafeteria', 'classroom')
        views = [observation(label) for label in labels]
        with patch('custom.mission_4.mission_4.Navigator', return_value=nav), \
             patch('custom.mission_4.mission_4.classify_views', return_value=views), \
             patch('custom.mission_4.mission_4.time.sleep'), \
             patch.dict('os.environ', {}, clear=True):
            result = Mission4.run(mission)
        self.assertEqual(result['rooms'], list(labels))
        self.assertEqual(result['failed_stage'], 'classroom entry')
        self.assertIn('could not enter', result['error'])
        nav.goto.assert_called_once_with(20.0, 3.59, tolerance=.15,
                                        timeout=40, speed=m4.ENTRY_SPEED)
        mission.stop.assert_called()



    def test_ambiguous_survey_gets_one_crop_retry_before_delivery(self):
        from PIL import Image as PILImage
        image = PILImage.new('RGB', (640, 480))
        mission = mission_stub(begin_mission=Mock(return_value=None), stop=Mock(),
            log=Mock(), result=lambda **data: data, _travel=Mock(), _face_room=Mock(),
            _image=Mock(return_value=image), _last_image_stamp=[2, 0],
            _navigate=lambda nav, action, timeout: action(timeout))
        nav = Mock()
        nav.pose.return_value = (16., 3.59, 0.)
        labels = ('medical', 'cafeteria', 'classroom')
        ambiguous = [{'label': 'medical', 'scores': {label: -5. for label in ROOM_LABELS}}] * 3
        with patch('custom.mission_4.mission_4.Navigator', return_value=nav), \
             patch('custom.mission_4.mission_4.classify_views', side_effect=[
                 ambiguous, [observation(label) for label in labels]]) as classify, \
             patch('custom.mission_4.mission_4.time.sleep'), \
             patch.dict('os.environ', {}, clear=True):
            result = Mission4.run(mission)
        self.assertEqual(result['rooms'], list(labels))
        self.assertNotIn('error', result)
        self.assertEqual(classify.call_count, 2)
        self.assertTrue(all(im.size == (512, 384) for im in classify.call_args.args[0]))
        self.assertEqual(len(result['vlm_retries']), 1)
        self.assertTrue(all(len(o['views']) == 2 for o in result['vlm_observations']))
        nav.goto.assert_called_once()

    def test_still_ambiguous_crop_retry_never_enters_a_room(self):
        from PIL import Image as PILImage
        mission = mission_stub(begin_mission=Mock(return_value=None), stop=Mock(),
            log=Mock(), result=lambda **data: data, _travel=Mock(), _face_room=Mock(),
            _image=Mock(return_value=PILImage.new('RGB', (640, 480))), _last_image_stamp=[2, 0],
            _navigate=lambda nav, action, timeout: action(timeout))
        nav = Mock()
        nav.pose.return_value = (16., 3.59, 0.)
        ambiguous = [{'label': 'medical', 'scores': {label: -5. for label in ROOM_LABELS}}] * 3
        with patch('custom.mission_4.mission_4.Navigator', return_value=nav), \
             patch('custom.mission_4.mission_4.classify_views', return_value=ambiguous) as classify, \
             patch('custom.mission_4.mission_4.time.sleep'), \
             patch.dict('os.environ', {}, clear=True):
            result = Mission4.run(mission)
        self.assertEqual(classify.call_count, 2)
        self.assertEqual(result['rooms'], [])
        self.assertEqual(result['failed_stage'], 'VLM crop retry')
        nav.goto.assert_not_called()
        mission.stop.assert_called()


class PoseRecoveryTests(unittest.TestCase):
    def test_heading_budget_allows_two_stopped_recoveries_without_extending_deadline(self):
        clock, outage_until = [0.], [0.]
        def latest(*args, **kwargs):
            if clock[0] < outage_until[0]:
                return None
            return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(
                sec=0, nanosec=int(clock[0]*1_000_000))))
        mission = mission_stub(stop=Mock(), log=Mock(), _recovery_attempts=0,
                                  _pose_recoveries=[], latest=latest)
        timeouts = []
        def action(timeout):
            timeouts.append(timeout)
            if len(timeouts) <= 2:
                outage_until[0] = clock[0] + (4.1 if len(timeouts) == 1 else 5.1)
                raise RuntimeError('Stale localization: test')
            self.assertGreaterEqual(timeout, 8.)
            clock[0] += 8.
            return True
        def sleep(seconds):
            clock[0] += seconds
        with patch('custom.mission_4.mission_4.time.monotonic', side_effect=lambda: clock[0]), \
             patch('custom.mission_4.mission_4.time.sleep', side_effect=sleep):
            self.assertTrue(Mission4._navigate(mission, Mock(), action, ROOM_HEADING_TIMEOUT))
        self.assertEqual(len(timeouts), 3)
        self.assertTrue(all(a > b for a,b in zip(timeouts, timeouts[1:])))
        self.assertGreater(clock[0], 18.)
        self.assertLessEqual(clock[0], ROOM_HEADING_TIMEOUT)
        self.assertTrue(all(event['recovered'] for event in mission._pose_recoveries))

    def mission(self, stamps):
        def message(stamp):
            return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=stamp, nanosec=0)))
        mission = mission_stub(stop=Mock(), log=Mock(), _recovery_attempts=0,
                                  _pose_recoveries=[], latest=Mock(side_effect=[message(s) for s in stamps]))
        return mission

    def test_retry_waits_for_sustained_poses_and_keeps_deadline(self):
        mission = self.mission([10, 10] + list(range(11, 60)))
        nav, clock = Mock(), [0.]
        def sleep(seconds):
            clock[0] += seconds
        action = Mock(side_effect=[RuntimeError('Stale localization: test'), True])
        with patch('custom.mission_4.mission_4.time.monotonic', side_effect=lambda: clock[0]), \
             patch('custom.mission_4.mission_4.time.sleep', side_effect=sleep):
            self.assertTrue(Mission4._navigate(mission, nav, action, 20))
        self.assertGreaterEqual(mission.latest.call_count, 23)
        self.assertGreaterEqual(clock[0], 1.)
        self.assertGreaterEqual(mission.stop.call_count, 4)
        nav.pose.assert_called_once()
        self.assertLess(action.call_args_list[1].args[0], action.call_args_list[0].args[0])
        self.assertTrue(mission._pose_recoveries[0]['recovered'])

    def test_intermittent_pose_bursts_do_not_resume_movement(self):
        # Two new stamps alone must not count as a sustained recovery.
        mission = self.mission(([10, 11, 12] + [12] * 20) * 9)
        clock = [0.]
        def sleep(seconds):
            clock[0] += seconds
        action = Mock(side_effect=RuntimeError('Stale localization: test'))
        with patch('custom.mission_4.mission_4.time.monotonic', side_effect=lambda: clock[0]), \
             patch('custom.mission_4.mission_4.time.sleep', side_effect=sleep):
            with self.assertRaisesRegex(RuntimeError, 'did not recover'):
                Mission4._navigate(mission, Mock(), action, 20)
        action.assert_called_once()

    def test_permanent_outage_never_retries_movement(self):
        mission = self.mission([10] * 200)
        nav, clock = Mock(), [0.]
        def sleep(seconds):
            clock[0] += seconds
        action = Mock(side_effect=RuntimeError('Stale localization: test'))
        with patch('custom.mission_4.mission_4.time.monotonic', side_effect=lambda: clock[0]), \
             patch('custom.mission_4.mission_4.time.sleep', side_effect=sleep):
            with self.assertRaisesRegex(RuntimeError, 'did not recover'):
                Mission4._navigate(mission, nav, action, 20)
        action.assert_called_once()
        self.assertLessEqual(clock[0], 8.01)
        self.assertFalse(mission._pose_recoveries[0]['recovered'])

    def test_unrelated_errors_and_exhausted_budget_are_not_retried(self):
        for error, attempts in [('bad target', 0), ('Stale localization: test', 3)]:
            mission = self.mission([])
            mission._recovery_attempts = attempts
            action = Mock(side_effect=RuntimeError(error))
            with self.assertRaisesRegex(RuntimeError, error):
                Mission4._navigate(mission, Mock(), action, 20)
            action.assert_called_once()
            mission.latest.assert_not_called()
            mission.stop.assert_called()

    def test_recovery_wait_cannot_extend_the_leg_deadline(self):
        mission = self.mission([10] * 100)
        clock = [0.]
        def sleep(seconds):
            clock[0] += seconds
        action = Mock(side_effect=RuntimeError('Stale localization: test'))
        with patch('custom.mission_4.mission_4.time.monotonic', side_effect=lambda: clock[0]), \
             patch('custom.mission_4.mission_4.time.sleep', side_effect=sleep):
            with self.assertRaisesRegex(RuntimeError, 'did not recover'):
                Mission4._navigate(mission, Mock(), action, .4)
        self.assertLessEqual(clock[0], .4)
        action.assert_called_once()

    def test_expired_deadline_never_starts_navigation(self):
        mission = self.mission([])
        action = Mock()
        with self.assertRaises(TimeoutError):
            Mission4._navigate(mission, Mock(), action, 0)
        action.assert_not_called()
        mission.stop.assert_called()

if __name__ == '__main__':
    unittest.main()


class FakeWorker:
    """Records the order of worker calls; returns fixed per-view observations."""

    def __init__(self, labels, log, fail=None):
        # labels are north->south; each image carries the door it was taken at.
        self.by_door = dict(zip(m4.DOOR_Y, labels))
        self.log, self.fail = log, fail
        self.submitted, self.doors = [], []
        self.closed = False

    def warm(self, size):
        self.log.append(('warm', tuple(size)))

    def submit(self, image, threads=None):
        self.log.append(('submit', image.info.get('door'), threads))
        self.submitted.append(image)
        self.doors.append(image.info.get('door'))
        return len(self.submitted) - 1

    def collect(self, tickets, timeout):
        self.log.append(('collect', tuple(tickets)))
        if self.fail:
            raise self.fail
        return [observation(self.by_door[self.doors[t]]) for t in tickets]

    def close(self):
        self.closed = True


class SurveyHarness:
    labels = ('medical', 'cafeteria', 'classroom')

    def run_with(self, worker_factory, classify=None, start_y=11., latest=None):
        from PIL import Image as PILImage
        order = []

        def image(**kwargs):
            view = PILImage.new('RGB', (64, 48))
            view.info['door'] = [e for e in order if e[0] == 'travel'][-1][1]
            return view
        mission = mission_stub(begin_mission=Mock(return_value=None), stop=Mock(),
            log=Mock(), result=lambda **data: data, _face_room=Mock(),
            _image=Mock(side_effect=image),
            _last_image_stamp=[2, 0],
            latest=Mock(side_effect=latest) if latest else Mock(return_value=SimpleNamespace(width=640, height=480)),
            _navigate=lambda nav, action, timeout: action(timeout))
        mission._travel = Mock(side_effect=lambda nav, door_y, remaining: order.append(('travel', door_y)))
        self.mission = mission
        nav = Mock()
        nav.pose.return_value = (16., start_y, 0.)
        nav.goto.return_value = True
        worker = worker_factory(order)
        classify = classify or Mock(return_value=[observation(l) for l in self.labels])
        with patch('custom.mission_4.mission_4.RoomWorker', return_value=worker), \
             patch('custom.mission_4.mission_4.Navigator', return_value=nav), \
             patch('custom.mission_4.mission_4.classify_views', classify), \
             patch('custom.mission_4.mission_4.time.sleep'), \
             patch.dict('os.environ', {}, clear=True):
            result = Mission4.run(mission)
        return result, order, worker, classify


class StreamingWorkerTests(SurveyHarness, unittest.TestCase):
    def test_views_are_scored_while_walking_and_collected_once(self):
        result, order, worker, classify = self.run_with(lambda log: FakeWorker(self.labels, log))
        self.assertEqual(result['rooms'], list(self.labels))
        self.assertNotIn('error', result)
        classify.assert_not_called()
        # Warm-up first; each view is submitted before travelling to the next door.
        self.assertEqual(order[0], ('warm', (640, 480)))
        self.assertEqual(self.mission.latest.call_count, 3)  # subscribe, check, read size
        final = m4.FINAL_VLM_THREADS
        # North is medical: the two-room rule cannot apply, so the robot moves on
        # after reading only the first score (no wait for the second).
        self.assertEqual(order[1:9], [('travel', 17.5), ('submit', 17.5, None), ('travel', 10.5),
                                      ('submit', 10.5, final), ('collect', (0,)),
                                      ('travel', 3.59), ('submit', 3.59, final),
                                      ('collect', (0, 1, 2))])
        self.assertTrue(worker.closed)
        self.assertEqual(order[9], ('travel', 3.59))  # classroom return after scoring
        self.assertFalse(result['early_decision'])
        self.assertEqual(result['survey_order'], [0, 1, 2])
        from custom.mission_4.mission_4 import IMAGE_WAIT_SECONDS
        self.assertEqual([c.kwargs['timeout'] for c in self.mission._image.call_args_list],
                         [IMAGE_WAIT_SECONDS] * 3)

    def test_worker_failure_falls_back_to_one_batch_on_same_images(self):
        result, order, worker, classify = self.run_with(
            lambda log: FakeWorker(self.labels, log, fail=RuntimeError('worker exited')))
        self.assertEqual(result['rooms'], list(self.labels))
        self.assertNotIn('error', result)
        classify.assert_called_once()
        self.assertEqual(classify.call_args.args[0], worker.submitted)
        self.assertTrue(worker.closed)

    def test_worker_timeout_is_not_retried_as_a_batch(self):
        result, order, worker, classify = self.run_with(
            lambda log: FakeWorker(self.labels, log, fail=TimeoutError('VLM survey timeout')))
        self.assertEqual(result['failed_stage'], 'VLM survey inference')
        self.assertEqual(result['rooms'], [])
        classify.assert_not_called()
        self.assertTrue(worker.closed)

    def test_ambiguous_survey_scores_crops_on_the_same_worker(self):
        class Ambiguous(FakeWorker):
            def collect(self, tickets, timeout):
                self.log.append(('collect', tuple(tickets)))
                if tickets[0] < 3:
                    return [{'label': 'medical', 'scores': {l: -5. for l in ROOM_LABELS}}] * 3
                # crops are submitted north->south after the three views
                return [observation(self.by_door[m4.DOOR_Y[t - 3]]) for t in tickets]
        result, order, worker, classify = self.run_with(lambda log: Ambiguous(self.labels, log))
        self.assertEqual(result['rooms'], list(self.labels))
        self.assertEqual(len(result['vlm_retries']), 1)
        self.assertEqual(len(worker.submitted), 6)
        classify.assert_not_called()


class ServeProtocolTests(unittest.TestCase):
    def test_serve_measures_neutral_once_and_reports_per_view_results(self):
        import io, json, tempfile
        from pathlib import Path
        from PIL import Image as PILImage
        from custom import vlm
        calls = []

        def score(path):
            calls.append(Path(path).name)
            neutral = Path(path).name == 'neutral.png'
            return {'label': 'medical', 'scores': {
                'classroom': -9., 'medical': -2. if neutral else -1., 'cafeteria': -9.}}
        with tempfile.TemporaryDirectory() as directory:
            view = Path(directory) / 'view.png'
            PILImage.new('RGB', (32, 24)).save(view)
            requests = [{'id': 0, 'warm': [32, 24]}, {'id': 1, 'path': str(view)},
                        {'id': 2, 'path': str(view), 'threads': 2}, {'id': 3, 'path': '/missing.png'}]
            stdin = io.StringIO(''.join(json.dumps(r) + '\n' for r in requests))
            stdout = io.StringIO()
            import torch
            threads_before = torch.get_num_threads()
            self.addCleanup(torch.set_num_threads, threads_before)
            with patch.object(vlm, '_load_local_model', return_value=(None, None, 'm', 'sdpa', .5)), \
                 patch.object(vlm, '_description_scorer', return_value=score), \
                 patch.object(vlm.sys, 'stdin', stdin), patch.object(vlm.sys, 'stdout', stdout):
                vlm._serve()
        replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual([r['id'] for r in replies], [0, 1, 2, 3])
        self.assertIn('warm_seconds', replies[0])
        self.assertEqual(calls, ['neutral.png', 'view.png', 'view.png'])
        first, second = replies[1]['result'], replies[2]['result']
        self.assertEqual(first['scores']['medical'], 1.)  # raw minus measured neutral
        self.assertEqual((first['load_seconds'], second['load_seconds']), (.5, 0.))
        self.assertEqual(first['worker'], 'streaming')
        self.assertEqual(second['threads'], 2)
        self.assertIn('error', replies[3])

    def test_room_worker_round_trip_timeout_and_exit(self):
        import sys
        from custom import vlm
        from PIL import Image as PILImage
        echo = ("import json,sys\n"
                "for line in sys.stdin:\n"
                "    r=json.loads(line)\n"
                "    if 'warm' in r: print(json.dumps({'id':r['id'],'warm_seconds':0}),flush=True)\n"
                "    elif r['path'].endswith('view-3.png'): pass\n"
                "    else: print(json.dumps({'id':r['id'],'result':{'label':'medical','id':r['id']}}),flush=True)\n")
        real = vlm.subprocess.Popen
        seen = {}

        def popen(command, **kwargs):
            seen['command'], seen['env'] = command, kwargs['env']
            return real([sys.executable, '-c', echo], **kwargs)
        with patch.object(vlm.subprocess, 'Popen', side_effect=popen):
            worker = vlm.RoomWorker()
        try:
            self.assertEqual(seen['command'][:3], ['nice', '-n', '10'])
            self.assertEqual(seen['command'][-1], '--serve')
            self.assertEqual(seen['env']['CUDA_VISIBLE_DEVICES'], '')
            worker.warm((4, 3))
            tickets = [worker.submit(PILImage.new('RGB', (4, 3))) for _ in range(2)]
            self.assertEqual([r['id'] for r in worker.collect(tickets, timeout=10)], [1, 2])
            self.assertEqual(worker.events[0]['warm_seconds'], 0)
            silent = worker.submit(PILImage.new('RGB', (4, 3)))  # never answered
            with self.assertRaises(TimeoutError):
                worker.collect([silent], timeout=.3)
            worker._process.stdin.close()
            with self.assertRaises(RuntimeError):
                worker.collect([silent], timeout=10)
        finally:
            worker.close()


class SurveyOrderTests(SurveyHarness, unittest.TestCase):
    def test_south_start_sweeps_north_and_keeps_north_to_south_answers(self):
        labels = ('classroom', 'medical', 'cafeteria')
        result, order, worker, classify = self.run_with(
            lambda log: FakeWorker(labels, log), start_y=2.0)
        final = m4.FINAL_VLM_THREADS
        # South (cafeteria) is not medical, so the second score is read; middle is
        # medical, so the third room is still surveyed.
        self.assertEqual(order[1:10], [('travel', 3.59), ('submit', 3.59, None), ('travel', 10.5),
                                       ('submit', 10.5, final), ('collect', (0,)), ('collect', (1,)),
                                       ('travel', 17.5), ('submit', 17.5, final),
                                       ('collect', (2, 1, 0))])  # tickets reordered north->south
        self.assertEqual(result['survey_order'], [2, 1, 0])
        self.assertEqual(result['rooms'], list(labels))
        self.assertEqual([v['door_y'] for v in result['views']], list(m4.DOOR_Y))
        self.assertEqual(order[10], ('travel', 17.5))  # classroom (north) return

    def test_midpoint_start_keeps_north_first(self):
        result, order, worker, classify = self.run_with(
            lambda log: FakeWorker(self.labels, log), start_y=10.6)
        self.assertEqual(result['survey_order'], [0, 1, 2])

    def test_fallback_batch_keeps_north_to_south_images(self):
        labels = ('classroom', 'medical', 'cafeteria')
        classify = Mock(return_value=[observation(l) for l in labels])
        result, order, worker, classify = self.run_with(
            lambda log: FakeWorker(labels, log, fail=RuntimeError('worker exited')),
            classify=classify, start_y=2.0)
        doors = [image.info['door'] for image in classify.call_args.args[0]]
        self.assertEqual(doors, list(m4.DOOR_Y))
        self.assertEqual(result['rooms'], list(labels))


class FaceTurnTests(unittest.TestCase):
    def test_large_heading_error_turns_at_the_mission_cap(self):
        nav = Mock()
        nav.pose.side_effect = [(16., 3.5, -1.5), (16., 3.5, .0)]
        mission = mission_stub(stop=Mock(), cmd_vel=Mock())
        with patch('custom.mission_4.mission_4.time.monotonic', return_value=0.), \
             patch('custom.mission_4.mission_4.time.sleep'):
            Mission4._face_room(mission, nav, 1.)
        mission.cmd_vel.assert_called_once_with(0, 0, m4.FACE_MAX_TURN)


def realistic(label):
    """Calibrated scores shaped like the saved surveys: cafeteria alone looks like classroom."""
    return {'classroom': {'label': 'classroom', 'scores': {'classroom': 12., 'medical': -6., 'cafeteria': -2.}},
            'cafeteria': {'label': 'classroom', 'scores': {'classroom': 7., 'medical': -6., 'cafeteria': 3.}},
            'medical': {'label': 'medical', 'scores': {'classroom': -4., 'medical': 9., 'cafeteria': -5.}}}[label]


class RealisticWorker(FakeWorker):
    def collect(self, tickets, timeout):
        self.log.append(('collect', tuple(tickets)))
        if self.fail:
            raise self.fail
        return [realistic(self.by_door[self.doors[t]]) for t in tickets]


class TwoRoomDecisionTests(SurveyHarness, unittest.TestCase):
    def test_rule_compares_classroom_and_cafeteria_and_infers_medical(self):
        answer, details = m4.two_room_decision((0, realistic('cafeteria')), (1, realistic('classroom')))
        self.assertEqual(answer, ['cafeteria', 'classroom', 'medical'])
        self.assertEqual(details['independent_labels'], ['classroom', 'classroom'])
        self.assertEqual(details['inferred_medical_door'], 2)
        answer, _ = m4.two_room_decision((2, realistic('classroom')), (1, realistic('cafeteria')))
        self.assertEqual(answer, ['medical', 'cafeteria', 'classroom'])

    def test_rule_declines_medical_close_or_invalid_scores(self):
        self.assertIsNone(m4.two_room_decision((0, realistic('medical')), (1, realistic('classroom'))))
        self.assertIsNone(m4.two_room_decision((0, realistic('classroom')), (1, realistic('classroom'))))
        close = {'scores': {'classroom': 7.5, 'medical': -6., 'cafeteria': 3.}}
        self.assertIsNone(m4.two_room_decision((0, close), (1, realistic('cafeteria'))))  # gap 0.5
        self.assertIsNone(m4.two_room_decision((0, {'label': 'classroom'}), (1, realistic('cafeteria'))))
        bad = {'scores': {'classroom': float('nan'), 'medical': 0., 'cafeteria': 0.}}
        self.assertIsNone(m4.two_room_decision((0, bad), (1, realistic('cafeteria'))))

    def test_early_decision_skips_third_room_and_returns_to_classroom(self):
        labels = ('classroom', 'cafeteria', 'medical')   # north, middle, south
        result, order, worker, classify = self.run_with(lambda log: RealisticWorker(labels, log))
        self.assertEqual(result['rooms'], list(labels))
        self.assertTrue(result['early_decision'])
        self.assertNotIn('error', result)
        travels = [e[1] for e in order if e[0] == 'travel']
        self.assertEqual(travels, [17.5, 10.5, 17.5])     # never walks to the south door
        self.assertEqual(len(worker.submitted), 2)
        self.assertEqual([e for e in order if e[0] == 'collect'], [('collect', (0,)), ('collect', (1,))])
        self.assertEqual([v['door_y'] for v in result['views']], [17.5, 10.5])
        self.assertEqual(result['room_assignment']['method'], 'two_room_medical_gated')
        self.assertTrue(worker.closed)
        classify.assert_not_called()

    def test_early_decision_from_the_south_enters_the_current_room(self):
        labels = ('medical', 'classroom', 'cafeteria')
        result, order, worker, classify = self.run_with(lambda log: RealisticWorker(labels, log), start_y=2.)
        self.assertEqual(result['rooms'], list(labels))
        self.assertEqual([e[1] for e in order if e[0] == 'travel'], [3.59, 10.5, 10.5])

    def test_early_check_failure_continues_the_three_room_survey(self):
        class FlakyFirst(RealisticWorker):
            def collect(self, tickets, timeout):
                if tickets == [0]:
                    self.log.append(('collect', tuple(tickets)))
                    raise TimeoutError('slow')
                return super().collect(tickets, timeout)
        labels = ('classroom', 'cafeteria', 'medical')
        result, order, worker, classify = self.run_with(lambda log: FlakyFirst(labels, log))
        self.assertFalse(result['early_decision'])
        self.assertEqual(result['rooms'], list(labels))
        self.assertEqual(len(worker.submitted), 3)

    def test_warm_up_waits_off_the_main_thread_when_no_frame_is_cached(self):
        import threading
        labels = ('medical', 'cafeteria', 'classroom')
        frames = iter([None, None])       # subscribe, check -> no frame yet
        warmed = threading.Event()

        class Warm(RealisticWorker):
            def warm(self, size):
                super().warm(size)
                warmed.set()

        def latest(topic, kind, timeout=0.):
            value = next(frames, SimpleNamespace(width=640, height=480))
            return value
        result, order, worker, classify = self.run_with(
            lambda log: Warm(labels, log), latest=latest)
        self.assertTrue(warmed.wait(2))
        self.assertIn(('warm', (640, 480)), order)
        self.assertEqual(result['rooms'], list(labels))
