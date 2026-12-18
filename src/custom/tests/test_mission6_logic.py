"""Mission 6 planning and respawn-restart logic without ROS or the simulator.

These checks cover decision logic only; kicking physics and the official
referee verdict still need simulator runs.
"""
import math
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import custom.mission_6.mission_6 as m6

# Public random ball area (main_config.yaml randomize.ball_region), sampled.
BALL_REGION = [(x, y) for x in np.arange(7.25, 11.26, .25) for y in np.arange(5.5, 8.51, .25)]


def bare_mission():
    mission = m6.Mission6.__new__(m6.Mission6)
    mission._sensor_cv = threading.Condition()
    mission._respawn_count = 0
    mission.stop = lambda: None
    mission.log = lambda text: None
    return mission


class PlanTests(unittest.TestCase):
    def test_every_public_ball_position_gets_a_goal_ward_plan(self):
        mission = bare_mission()
        for xy in BALL_REGION:
            ball = np.array(xy)
            direction, stand, toward_goal = mission._plan(ball)
            self.assertTrue(toward_goal, xy)
            np.testing.assert_allclose(direction, m6.unit(m6.GOAL_CENTRE-ball), atol=1e-9)
            np.testing.assert_allclose(m6.clamp_robot(stand), stand, atol=1e-9)
            distance = float(np.linalg.norm(stand-ball))
            self.assertGreaterEqual(distance, m6.MIN_RUNUP-1e-9, xy)

    def test_blind_stand_offs_have_a_diagonal_view_point(self):
        mission = bare_mission()
        for xy in BALL_REGION:
            ball = np.array(xy)
            direction, stand, _ = mission._plan(ball)
            if np.linalg.norm(stand-ball) < m6.BLIND_STANDOFF:
                view = mission._viewpoint(ball, direction)
                self.assertIsNotNone(view, xy)
                self.assertAlmostEqual(float(np.linalg.norm(view-ball)), m6.VIEW_RANGE, places=6)

    def test_kick_line_must_cross_the_goal_line_inside_the_posts(self):
        ball = np.array([9.25, 6.8])
        self.assertTrue(m6.kick_enters_goal(ball, np.array([0., -1.])))
        # 2.67 m sideways at the goal line: outside the 0.5 m post margin.
        self.assertFalse(m6.kick_enters_goal(ball, m6.unit(np.array([.5, -1.]))))
        self.assertFalse(m6.kick_enters_goal(ball, np.array([1., 0.])))   # parallel to the line
        self.assertFalse(m6.kick_enters_goal(np.array([7., 8.]), np.array([0., -1.])))

    def test_goal_box_check_matches_the_published_scoring_area(self):
        self.assertTrue(m6.in_goal((9.25, 1.4)))
        self.assertFalse(m6.in_goal((9.25, 2.2)))       # before the goal line
        self.assertFalse(m6.in_goal((6.85, 1.4)))       # ball overlaps the left post
        self.assertFalse(m6.in_goal((11.65, 1.4)))
        self.assertTrue(m6.in_goal((11.59, .78)))       # resting in the net corner


class KickPlanTests(unittest.TestCase):
    def test_open_field_kick_is_unchanged(self):
        ball = np.array([9.25, 6.0])
        aim, yaw, stand = m6.kick_plan(ball)
        np.testing.assert_allclose(aim, m6.unit(np.array([9.25, m6.SHOT_TARGET_Y]) - ball))
        self.assertAlmostEqual(np.linalg.norm(stand - ball), m6.VIEW_RANGE)
        self.assertIsNone(m6.kick_plan(np.array([9.25, 8.15])))     # 6.6 m: dribble

    def test_north_wall_spawns_get_a_kick_with_a_legal_standoff(self):
        # 12/13 q1: dev-default and dev-north-west lost 100-300 s in blind wall pushes.
        for ball in ((9.25, 8.15), (7.5, 8.3)):
            ball = np.array(ball)
            self.assertTrue(bare_mission()._wall_ball(ball), ball)
            plan = m6.kick_plan(ball, wall=True)
            self.assertIsNotNone(plan, ball)
            aim, yaw, stand = plan
            np.testing.assert_allclose(m6.clamp_robot(stand), stand, atol=1e-6)
            self.assertGreaterEqual(np.linalg.norm(stand - ball), m6.BLIND_STANDOFF - 1e-6)
            self.assertTrue(m6.kick_enters_goal(ball, aim), ball)

    def test_wall_kick_leans_east_against_the_clockwise_turn(self):
        # dev-default: lean east of the centre; dev-north-west: 2.0 m stand-off
        # allows -71 deg (the centre aim -73 deg turned past the west post).
        for ball, expected in (((9.25, 8.15), -85.), ((7.5, 8.3), -71.)):
            aim, _, stand = m6.kick_plan(np.array(ball), wall=True)
            self.assertAlmostEqual(math.degrees(math.atan2(aim[1], aim[0])), expected, delta=1.5)

    def test_open_field_ball_is_not_a_wall_ball(self):
        self.assertFalse(bare_mission()._wall_ball(np.array([9.25, 6.0])))


class KeeperTests(unittest.TestCase):
    """12/4 hidden rule: goalkeeper box x 6.70-11.81, y 2.25-2.94."""

    def test_robot_targets_stay_north_of_the_keeper(self):
        for p in ((9.25, 1.0), (7.0, 2.6), (11.5, 3.0), (6.2, 2.3)):
            self.assertGreaterEqual(m6.clamp_robot(np.array(p))[1], m6.KEEPER_CLEAR_Y)
        self.assertGreater(m6.KEEPER_CLEAR_Y - m6.KEEPER_Y[1], .4)
        self.assertGreater(m6.GOAL_VIEW_Y, m6.KEEPER_CLEAR_Y)

    def test_near_keeper(self):
        self.assertTrue(m6.near_keeper((9.25, 3.2)))
        self.assertTrue(m6.near_keeper((6.4, 3.0)))
        self.assertFalse(m6.near_keeper((9.25, 3.5)))
        self.assertFalse(m6.near_keeper((12.4, 2.6)))   # beside the goal, east of the sweep

    def test_no_kick_from_inside_the_keeper_reach(self):
        for ball in ((9.25, 3.0), (9.25, 3.15), (8.0, 3.2), (10.5, 3.25), (9.6, 3.06)):
            plan = m6.kick_plan(np.array(ball))
            if plan is not None:
                aim, yaw, stand = plan
                spot = np.array(ball) - np.array([math.cos(yaw), math.sin(yaw)]) * m6.KICK_X
                self.assertGreaterEqual(spot[1], m6.KEEPER_KICK_Y, ball)
                self.assertFalse(m6.near_keeper(stand), ball)

    def test_ball_resting_in_front_of_the_goal_is_kicked(self):
        # 12/15: balls at y 3.06-3.25 were pushed slowly into the keeper's sweep.
        for ball in ((7.4, 3.06), (8.9, 3.1), (9.6, 3.06), (10.1, 3.2), (10.7, 3.3)):
            plan = m6.kick_plan(np.array(ball))
            self.assertIsNotNone(plan, ball)
            aim = plan[0]
            target_x = ball[0] + aim[0] * (ball[1] - m6.SHOT_TARGET_Y) / -aim[1]
            self.assertTrue(m6.POST_X[0] + .55 < target_x < m6.POST_X[1] - .55, (ball, target_x))

    def test_mouth_push_stops_before_the_keeper(self):
        mission = bare_mission()
        mission.stats = {'pushes': 0}
        mission.deadline = float('inf')
        # Stops at the first estimate below KEEPER_CLEAR_Y + KEEPER_STOP_LEAD;
        # none of the later poses is read.
        stop_y = m6.KEEPER_CLEAR_Y + m6.KEEPER_STOP_LEAD - .01
        track = iter([(9.25, 4.4, -math.pi/2), (9.25, 3.9, -math.pi/2), (9.25, stop_y, -math.pi/2)]
                     + [(9.25, 1.9, -math.pi/2)] * 5)
        mission._pose = lambda: next(track)
        mission.cmd_vel = lambda *a: None
        mission.nav = SimpleNamespace(stop=lambda: None)
        with patch.object(m6.time, 'sleep', lambda s: None):
            at_goal = mission._push(np.array([0., -1.]), 12.)
        self.assertTrue(at_goal)
        self.assertEqual(mission.stats['pushes'], 1)
        self.assertEqual(len(list(track)), 5)

    def test_walk_from_the_mouth_to_a_ball_beside_a_post_goes_around_the_keeper(self):
        # 12/15 h2: (8.85,3.39) -> (6.15,2.25) in a straight line fell to the keeper.
        route = m6.keeper_route((8.85, 3.39), (6.15, 2.25))
        self.assertEqual(route, [(8.85, m6.KEEPER_SAFE_Y), (6.15, m6.KEEPER_SAFE_Y), (6.15, 2.25)])
        legs = zip([(8.85, 3.39)] + route[:-1], route)
        for a, b in list(legs)[1:]:
            for t in np.linspace(0, 1, 41):
                self.assertFalse(m6.near_keeper(np.array(a) + (np.array(b) - np.array(a))*t))

    def test_walks_clear_of_the_keeper_are_unchanged(self):
        self.assertEqual(m6.keeper_route((9.0, 7.0), (11.0, 3.4)), [(11.0, 3.4)])
        self.assertEqual(m6.keeper_route((6.15, 5.0), (6.15, 2.25)), [(6.15, 2.25)])

    def test_goto_walks_the_keeper_detour(self):
        mission = bare_mission()
        mission.deadline = float('inf')
        mission._check_run = lambda: None
        mission._pose = lambda: (8.85, 3.39, 0.)
        calls = []
        mission.nav = SimpleNamespace(goto=lambda x, y, **k: calls.append((x, y)) or True)
        self.assertTrue(mission._goto(6.15, 2.25))
        self.assertEqual(calls, [(8.85, m6.KEEPER_SAFE_Y), (6.15, m6.KEEPER_SAFE_Y), (6.15, 2.25)])

    def test_push_from_just_past_the_x_limit_inwards_continues(self):
        mission = bare_mission()
        mission.stats = {'pushes': 0}
        mission.deadline = float('inf')
        heading = math.radians(-141)
        direction = np.array([math.cos(heading), math.sin(heading)])
        # Start pose, then the first check still at the start (x 12.36 > 12.35).
        track = iter([(12.36, 4.72, heading)]
                     + [(12.36 + direction[0]*s, 4.72 + direction[1]*s, heading) for s in np.arange(0, 1.3, .1)])
        mission._pose = lambda: next(track)
        mission.cmd_vel = lambda *a: None
        mission.nav = SimpleNamespace(stop=lambda: None)
        with patch.object(m6.time, 'sleep', lambda s: None):
            mission._push(direction, .95)
        self.assertEqual(len(list(track)), 2)      # walked the full length (start + 10 steps)

    def test_push_further_out_past_the_x_limit_stops(self):
        mission = bare_mission()
        mission.stats = {'pushes': 0}
        mission.deadline = float('inf')
        track = iter([(12.37, 5.0, .3)] * 3)
        mission._pose = lambda: next(track)
        mission.cmd_vel = lambda *a: None
        mission.nav = SimpleNamespace(stop=lambda: None)
        with patch.object(m6.time, 'sleep', lambda s: None):
            mission._push(np.array([math.cos(.3), math.sin(.3)]), 1.0)
        self.assertEqual(len(list(track)), 1)      # start pose, then stopped at the first check

    def test_push_beside_the_keeper_keeps_the_normal_limit(self):
        self.assertFalse(m6.in_keeper_x(5.9))
        self.assertFalse(m6.in_keeper_x(12.6))
        self.assertTrue(m6.in_keeper_x(9.25))


class SideWallTests(unittest.TestCase):
    def mission(self, pose):
        mission = bare_mission()
        mission.stats = {'pushes': 1, 'reacquisitions': 0}
        mission.kick = None
        mission.calls = []
        mission._pose = lambda: pose
        mission._goto = lambda *a, **k: mission.calls.append(('goto', a)) or True
        mission._face = lambda *a, **k: True
        mission._push = lambda direction, length, speed=None, **k: mission.calls.append(
            ('push', direction, k)) or False
        mission._observe_after_push = lambda ball, direction, at_goal: np.array([12.4, 6.0])
        return mission

    def test_side_wall_balls(self):
        self.assertTrue(m6.side_wall_ball(np.array([12.60, 3.88])))   # 12/14 t3 dev-default
        self.assertTrue(m6.side_wall_ball(np.array([5.95, 5.0])))
        self.assertFalse(m6.side_wall_ball(np.array([12.0, 4.0])))
        self.assertFalse(m6.side_wall_ball(np.array([12.6, 1.5])))    # beside the goal, behind the line

    def test_low_east_wall_ball_is_pushed_north_beyond_the_normal_limit(self):
        mission = self.mission((12.54, 2.58, math.pi/2))
        fresh = mission._side_wall_escape(np.array([12.60, 3.88]))
        np.testing.assert_allclose(fresh, [12.4, 6.0])
        push = [c for c in mission.calls if c[0] == 'push'][0]
        self.assertGreater(push[1][1], .9)            # northwards, away from the goal corner
        self.assertGreater(push[2]['x_limits'][1], 12.6)
        self.assertLess(push[2]['y_field'], m6.ROBOT_Y_FIELD)

    def test_keeper_swatted_ball_beside_the_goal_gets_a_run_up(self):
        # 12/15 n1/n2: balls at (12.75-12.8, 2.5-2.9) had "no run-up behind the ball".
        mission = self.mission((12.55, 1.25, math.pi/2))
        mission._side_wall_escape(np.array([12.78, 2.55]))
        gotos = [c[1] for c in mission.calls if c[0] == 'goto']
        self.assertAlmostEqual(gotos[0][1], 1.25)
        self.assertFalse(m6.in_keeper_x(gotos[0][0]))
        push = [c for c in mission.calls if c[0] == 'push'][0]
        self.assertGreater(push[1][1], .9)

    def test_ball_beside_the_goal_off_the_wall(self):
        # 12/16 ev1 eval-0: (12.13, 3.08) - no kick spot, pushes stopped short at y 3.37.
        self.assertTrue(m6.beside_goal_ball(np.array([12.13, 3.08])))
        self.assertTrue(m6.beside_goal_ball(np.array([6.40, 3.20])))
        self.assertFalse(m6.beside_goal_ball(np.array([11.50, 3.10])))   # keeper can reach it
        self.assertTrue(m6.beside_goal_ball(np.array([12.07, 3.66])))    # z4/z5 after one escape
        self.assertFalse(m6.beside_goal_ball(np.array([12.13, 5.50])))   # normal play
        self.assertFalse(m6.beside_goal_ball(np.array([12.60, 3.00])))   # side wall case
        self.assertFalse(m6.beside_goal_ball(np.array([12.13, 1.90])))   # behind the line

    def test_ball_beside_the_goal_is_pushed_north_west_from_outside_the_keeper_reach(self):
        ball = np.array([12.13, 3.08])
        start_y = ball[1] - m6.SIDE_RUNUP
        stand_x = min(m6.SIDE_ESCAPE_X[1] - .1, ball[0] + .05 + m6.BESIDE_GOAL_SLANT * m6.SIDE_RUNUP)
        mission = self.mission((stand_x, start_y, math.pi/2))
        mission._push = lambda direction, length, speed=None, **k: mission.calls.append(
            ('push', direction, dict(k, speed=speed))) or False
        sleeps = []
        with patch.object(m6.time, 'sleep', sleeps.append):
            mission._side_wall_escape(ball)
        self.assertIn(m6.BESIDE_GOAL_SETTLE_S, sleeps)               # ball still rolling
        gotos = [c[1] for c in mission.calls if c[0] == 'goto']
        self.assertAlmostEqual(gotos[-1][0], stand_x)
        self.assertGreater(gotos[-1][0] - .25, m6.KEEPER_X[1])     # body clear of the keeper box
        push = [c for c in mission.calls if c[0] == 'push'][0]
        self.assertGreater(push[1][1], .9)
        self.assertLess(push[1][0], -.2)                             # towards the field centre
        self.assertEqual(push[2]['speed'], .36)
        # the line passes wall-side (east) of the ball centre
        offset = np.cross(push[1], ball - np.array([stand_x, start_y]))
        self.assertGreater(offset, .05)

    def test_beside_the_goal_ball_skips_the_kick_and_escapes(self):
        mission = self.mission((12.6, 1.8, math.pi/2))
        mission.stats.update(cycles=1, kicks=0)
        mission._side_wall_escape = lambda ball: 'escape'
        self.assertEqual(mission._cycle(np.array([12.13, 3.08])), 'escape')

    def test_west_wall_ball_is_also_pushed_north(self):
        mission = self.mission((6.0, 2.6, math.pi/2))
        mission._side_wall_escape(np.array([5.95, 3.9]))
        push = [c for c in mission.calls if c[0] == 'push'][0]
        self.assertGreater(push[1][1], .9)
        self.assertLess(push[2]['x_limits'][0], 5.95)


class EastWallClearTests(unittest.TestCase):
    def mission(self, poses):
        mission = bare_mission()
        mission.stats = {'pushes': 0, 'reacquisitions': 0}
        mission.kick = SimpleNamespace(run=lambda rel, log=None: mission.calls.append(('kick', rel)) or {})
        mission.calls = []
        track = iter(poses)
        mission._pose = lambda: next(track)
        mission._goto = lambda *a, **k: mission.calls.append(('goto', a)) or True
        mission._face = lambda *a, **k: True
        mission.stop = lambda: None
        mission._check_run = lambda: None
        mission._look_at_spot = lambda spot: np.array([10.0, 6.0])
        return mission

    def test_ball_on_the_east_wall_is_kicked_north_west(self):
        ball = np.array([12.65, 3.0])
        yaw = m6.CLEAR_KICK_HEADING - m6.kick_policy.heading_offset(m6.KICK_X, 0.)
        spot = ball - m6.KICK_X * np.array([math.cos(yaw), math.sin(yaw)])
        mission = self.mission([(spot[0], spot[1], yaw)])
        with patch.object(m6.time, 'sleep', lambda s: None):
            fresh = mission._east_wall_clear(ball)
        np.testing.assert_allclose(fresh, [10.0, 6.0])
        gotos = [c[1] for c in mission.calls if c[0] == 'goto']
        self.assertLess(gotos[0][1], spot[1] - .5)          # from the south
        self.assertLessEqual(gotos[1][0], m6.CLEAR_KICK_MAX_X)
        self.assertGreater(m6.SIDE_PUSH_X[1] + .28 - gotos[1][0], .29)   # >= 0.29 m from the wall
        kick = [c for c in mission.calls if c[0] == 'kick'][0]
        self.assertAlmostEqual(kick[1][0], m6.KICK_X, delta=.02)
        self.assertAlmostEqual(kick[1][1], 0., delta=.03)

    def test_corner_ball_starts_clear_of_the_side_net(self):
        mission = self.mission([(12.68, 1.9, 1.04)])
        with patch.object(m6.time, 'sleep', lambda s: None):
            mission._east_wall_clear(np.array([12.7, 2.3]))
        self.assertGreater(mission.calls[0][1][0], 12.2)

    def test_ball_not_where_expected_is_not_kicked(self):
        mission = self.mission([(12.3, 2.0, 1.04)])
        result = mission._east_wall_clear(np.array([12.65, 3.0]))
        self.assertIs(result, m6.NO_KICK)
        self.assertFalse([c for c in mission.calls if c[0] == 'kick'])

    def test_ball_touching_the_wall_is_pushed_instead(self):
        mission = self.mission([])
        self.assertIs(mission._east_wall_clear(np.array([12.80, 3.0])), m6.NO_KICK)

    def test_low_ball_behind_the_goal_line_is_left_alone(self):
        mission = self.mission([])
        self.assertIs(mission._east_wall_clear(np.array([12.8, 1.4])), m6.NO_KICK)


class AlignAndRecoveryTests(unittest.TestCase):
    def test_later_shot_checks_the_scoring_depth_inside_the_posts(self):
        mission = bare_mission()
        mission.last_rel = (2.2, .04)
        mission._pose = lambda: (9., 5., -math.pi / 2)
        distance, direction = mission._measured_shot(np.array([9.0, 3.2]))
        self.assertAlmostEqual(distance, math.hypot(2.2, .04))
        self.assertTrue(m6.kick_enters_goal(np.array([9., 3.2]), direction, target_y=m6.SHOT_TARGET_Y))
        mission._pose = lambda: (9., 5., math.radians(-44))
        ball = np.array([9.7, 3.5])
        azimuth = math.radians(-44) + math.atan2(.04, 2.2)
        through = np.array([math.cos(azimuth), math.sin(azimuth)])
        self.assertTrue(m6.kick_enters_goal(ball, through))
        self.assertIsNone(mission._measured_shot(ball))

    def test_goal_check_can_finish_from_a_shorter_retreat(self):
        mission = bare_mission()
        mission.stats = {'goal_confirmed_after_push': 0}
        mission._pose = lambda: (9.25, 1.75, -math.pi / 2)
        mission._face = lambda *a, **k: None
        moves = []
        mission._back_up = lambda distance, **k: moves.append(distance)
        goal = np.array([9.25, 1.39])
        mission._observe = lambda *a, **k: goal
        np.testing.assert_array_equal(mission._look_back_at_goal(np.array([0., -1.]), True), goal)
        self.assertEqual(len(moves), 1)
        self.assertAlmostEqual(moves[0], 2.60)
        self.assertEqual(mission.stats['goal_confirmed_after_push'], 1)

    def test_ball_left_short_of_the_goal_is_seen_from_the_retreat(self):
        # 12/17 j1 dev-south-east: the push stopped at the goal limit with the
        # ball 1 m behind the pelvis, outside GOAL_GATE.
        mission = bare_mission()
        mission.stats = {'goal_confirmed_after_push': 0}
        mission._pose = lambda: (11.3, 6.6, -1.9)
        mission._face = lambda *a, **k: None
        mission._back_up = lambda *a, **k: None
        gates = []

        def observe(*a, prior=None, gate=None, **k):
            gates.append(gate)
            return None if gate == m6.GOAL_GATE else np.array([10.03, 4.14])
        mission._observe = observe
        found = mission._look_back_at_goal(np.array([-.3, -.95]), False, np.array([10.48, 5.05]))
        np.testing.assert_allclose(found, [10.03, 4.14])
        self.assertEqual(gates, [m6.GOAL_GATE, m6.FIELD_LOOK_GATE])

    def test_field_look_ignores_a_ball_at_the_net(self):
        mission = bare_mission()
        mission.stats = {'goal_confirmed_after_push': 0}
        mission._pose = lambda: (9.3, 6.6, -1.57)
        mission._face = lambda *a, **k: None
        mission._back_up = lambda *a, **k: None
        mission._observe = lambda *a, gate=None, **k: None if gate == m6.GOAL_GATE else np.array([9.3, 2.2])
        self.assertIsNone(mission._look_back_at_goal(np.array([0., -1.]), False, np.array([9.3, 3.8])))

    def test_goal_side_view_clears_shot_line_before_heading_upfield(self):
        mission = bare_mission()
        mission.stats = {'goal_confirmed_after_push': 0}
        positions = [(9.35, 1.72, -math.pi / 2)]

        def go(x, y, **options):
            positions.append((x, y, 0.))
            return True

        mission._pose = lambda: positions[-1]
        mission._goto = go
        scored = np.array([9.3, 1.4])
        mission._scan = lambda *a, **k: scored
        moved, result = mission._look_from_goal_side(np.array([9.35, 4.6]), np.array([0., -1.]))
        self.assertTrue(moved)
        np.testing.assert_array_equal(result, scored)
        self.assertGreater(abs(positions[1][0] - 9.35), 1.)
        self.assertEqual(positions[1][0], positions[2][0])
        self.assertLess(positions[1][1], positions[2][1])
        self.assertEqual(mission.stats['goal_confirmed_after_push'], 1)

    def test_north_wall_escape_approaches_from_the_field_and_pushes_inward(self):
        mission = bare_mission()
        mission.stats = {}
        ball = np.array([7.37, 9.82])
        poses = [(8.9, 8.7, 1.)]
        pushes = []

        def go(x, y, **options):
            poses.append((x, y, 0.))
            return True

        mission._goto = go
        mission._pose = lambda: poses[-1]
        mission._face = lambda *a, **k: None
        mission._push = lambda heading, distance, speed: pushes.append(heading) or False
        mission._observe_after_push = lambda estimate, heading, at_goal: estimate
        np.testing.assert_array_equal(mission._escape_north_wall(ball), ball)
        self.assertLess(poses[1][1], ball[1])
        self.assertGreater(poses[2][1], ball[1])
        self.assertLess(poses[2][1], 10.5)
        self.assertGreater(pushes[0][0], .9)
        self.assertLess(pushes[0][1], 0.)

    def test_back_net_correction_requires_corroboration_deep_inside_posts(self):
        mission = bare_mission()
        mission.stats = {}
        near_net = np.array([9.23, .61])
        mission._observe = lambda *a, **k: None
        self.assertFalse(mission._confirm_goal_observation(near_net))
        mission._observe = lambda *a, **k: np.array([9.19, .72])
        self.assertFalse(mission._confirm_goal_observation(np.array([6.98, .61])))
        self.assertFalse(mission._confirm_goal_observation(np.array([9.23, 2.01])))
        self.assertTrue(mission._confirm_goal_observation(near_net))
        self.assertTrue(mission.stats['back_net_goal_confirmed'])

    def test_entry_detection_uses_direct_observation_first(self):
        mission = bare_mission()
        ball = np.array([9.25, 8.15])
        mission._pose = lambda: (*m6.ENTRY, 0.)
        mission._observe = lambda *a, **k: ball
        mission._goto = lambda *a, **k: self.fail('an extra view is unnecessary')
        np.testing.assert_array_equal(mission._acquire(from_entry=True), ball)

    def test_entry_moves_to_east_view_after_three_missed_headings(self):
        mission = bare_mission()
        scans = []
        moves = []
        ball = np.array([11., 8.3])
        mission._pose = lambda: (*m6.ENTRY, 0.)
        mission._observe = lambda *a, **k: None
        mission._goto = lambda x, y, **k: moves.append((x, y)) or True

        def scan(headings, **options):
            scans.append(list(headings))
            return ball if moves else None

        mission._scan = scan
        np.testing.assert_array_equal(mission._acquire(from_entry=True), ball)
        self.assertEqual(moves, [m6.EAST_VIEW])
        self.assertEqual(len(scans[0]), 3)

    def test_first_side_view_can_use_inward_side_near_east_wall(self):
        mission = bare_mission()
        mission.stats = {}
        positions = [(11., 7., -math.pi/2)]
        old_ball = np.array([11., 8.3])
        detected = np.array([11.1, 7.35])
        mission._pose = lambda: positions[-1]
        mission._goto = lambda x, y, **k: positions.append((x, y, 0.)) or True
        mission._scan = lambda headings, **k: detected
        result = mission._look_across_push(old_ball, np.array([0., -1.]))
        np.testing.assert_array_equal(result, detected)
        self.assertLess(positions[-1][0], old_ball[0])
        self.assertEqual(mission.stats['first_side_view'], 'found')

    def test_near_post_recovery_finds_a_visible_stance_and_clear_lane(self):
        mission = bare_mission()
        ball = np.array([7.11, 2.58])
        direction, stand = mission._camera_standoff(ball)
        self.assertGreaterEqual(np.linalg.norm(stand - ball), 2.09)
        np.testing.assert_allclose(m6.clamp_robot(stand), stand)
        self.assertTrue(m6.later_shot_enters_goal(ball, direction))

    def test_recovery_between_goal_line_and_full_ball_threshold(self):
        ball = np.array([7.36, 1.98])
        self.assertFalse(m6.in_goal(ball))
        self.assertTrue(m6.later_shot_enters_goal(ball, np.array([0., -1.])))
        self.assertFalse(m6.later_shot_enters_goal(np.array([6.9, 1.98]), np.array([0., -1.])))

    def test_small_offset_kicks_through_the_ball_without_turning(self):
        mission = bare_mission()
        mission.stats = {'turn_aligns': 0}
        yaw = math.radians(-72)
        ball = np.array([8.16, 5.04])
        rel = (2.17, .15)                      # ball 2.17 m ahead, 0.15 m left

        def observe(*a, **k):
            mission.last_rel = np.array(rel)
            return ball
        mission._observe = observe
        mission._pose = lambda: (0., 0., yaw)
        mission._face = lambda *a, **k: self.fail('no in-place turn expected')
        mission.cmd_vel = lambda *a, **k: self.fail('no strafe expected')
        fresh, ahead, direction = mission._align(ball, np.array([math.cos(yaw), math.sin(yaw)]))
        np.testing.assert_array_equal(fresh, ball)
        self.assertAlmostEqual(ahead, math.hypot(*rel))
        expected = yaw+math.atan2(rel[1], rel[0])
        np.testing.assert_allclose(direction, [math.cos(expected), math.sin(expected)])
        self.assertEqual(mission.stats['turn_aligns'], 1)

    def test_missed_goal_mouth_push_searches_again_instead_of_ending(self):
        mission = bare_mission()
        mission.stats = {'goal_confirmed_after_push': 0, 'unseen_after_goal_push': 0, 'reacquisitions': 0}
        found = np.array([6.99, 4.12])
        mission._face = mission._back_up = lambda *a, **k: None
        mission._goto = lambda *a, **k: True
        mission._pose = lambda: (9.2, 5.5, -1.57)
        mission._observe = lambda *a, **k: None
        mission._scan = lambda *a, **k: None
        mission._acquire = lambda: found
        result = mission._after_push(np.array([8.2, 3.]), np.array([0., -1.]), True)
        np.testing.assert_array_equal(result, found)
        self.assertEqual(mission.stats['unseen_after_goal_push'], 1)
        self.assertEqual(mission.stats['reacquisitions'], 1)


class AfterKickTests(unittest.TestCase):
    def mission(self, seen):
        mission = bare_mission()
        mission.stats = {'goal_confirmed_after_push': 0, 'unseen_after_goal_push': 0,
                         'reacquisitions': 0, 'pushes': 1}
        mission._pose = lambda: (9.6, 6.9, .5)
        mission._face_goal = lambda here: True
        mission._observe = lambda *a, **k: None if seen is None else np.array(seen)
        mission._scan = lambda *a, **k: None
        mission._back_and_look = lambda *a, **k: None
        mission._goto = lambda *a, **k: True
        mission._face = lambda *a, **k: True
        return mission

    def test_weak_kick_next_to_the_spot_is_not_taken_as_scored(self):
        # 12/14 x2 wall-west-mid: the ball moved 0.5 m and lay below the image.
        mission = self.mission(None)
        looked = []
        mission._look_at_spot = lambda spot: looked.append(spot) or np.array([5.89, 6.05])
        fresh = mission._after_kick(np.array([5.92, 6.52]), math.radians(-50))
        np.testing.assert_allclose(fresh, [5.89, 6.05])
        self.assertEqual(len(looked), 1)
        self.assertFalse(mission.stats.get('kick_goal_assumed'))

    def test_weak_kick_below_the_image_is_found_by_backing_up(self):
        mission = self.mission(None)                    # p1 dev-default: stopped 1.3 m ahead
        mission._pose = lambda: (9.34, 7.35, -1.47)
        lines = []
        mission._back_and_look = lambda d, *a, **k: lines.append(d) or np.array([10.15, 6.15])
        found = mission._after_kick(np.array([9.03, 7.11]), math.radians(-84.))
        np.testing.assert_array_equal(found, [10.15, 6.15])
        self.assertAlmostEqual(math.degrees(math.atan2(lines[0][1], lines[0][0])), -84., places=6)
        self.assertNotIn('kick_goal_assumed', mission.stats)

    def test_detection_inside_a_goal_post_is_impossible(self):
        self.assertTrue(m6.on_post((6.73, 2.14)))       # p1 dev-centre false detection
        self.assertTrue(m6.on_post((11.75, 2.10)))
        self.assertFalse(m6.on_post((6.95, 2.13)))      # a real ball touching the post inside
        self.assertFalse(m6.on_post((6.73, 2.40)))      # in front of the post
        self.assertFalse(m6.on_post((9.25, 1.40)))

    def test_unseen_ball_is_looked_for_in_the_goal_and_field_first(self):
        # 12/4 keeper: a blocked kick can leave the ball anywhere out of view.
        mission = self.mission(None)
        calls = []
        mission._look_into_goal = lambda ball, far=True: calls.append('goal') or None
        mission._acquire = lambda *a, **k: calls.append('search') or np.array([7.4, 4.9])
        np.testing.assert_allclose(mission._after_kick(), [7.4, 4.9])
        self.assertEqual(calls, ['goal', 'search'])
        self.assertNotIn('kick_goal_assumed', mission.stats)

    def test_unseen_ball_seen_in_the_net_ends(self):
        mission = self.mission(None)
        mission._look_into_goal = lambda ball, far=True: np.array([9.0, 1.0])
        mission._acquire = lambda *a, **k: self.fail('no search once the net shows the ball')
        np.testing.assert_allclose(mission._after_kick(), [9.0, 1.0])

    def test_ball_found_nowhere_is_taken_as_scored(self):
        mission = self.mission(None)
        mission._look_into_goal = lambda ball, far=True: None
        mission._acquire = lambda *a, **k: None
        self.assertIsNone(mission._after_kick())
        self.assertTrue(mission.stats['kick_goal_assumed'])

    def test_ball_in_goal_or_behind_the_line_ends(self):
        for seen in ([9.3, .9], [11.62, .95]):          # inside; just past a post estimate
            mission = self.mission(seen)
            mission._after_kick()
            self.assertTrue(m6.in_goal(seen) or mission.stats['kick_goal_assumed'], seen)

    def test_close_to_the_goal_steps_back_before_assuming_a_goal(self):
        mission = self.mission(None)
        mission._pose = lambda: (8.9, 4.0, 1.)
        # centre, east and west halves unseen; e1 dev-default: ball short of the line
        looks = iter([None, None, None, np.array([10.7, 2.6])])
        mission._observe = lambda *a, **k: next(looks)
        goto = []
        mission._goto = lambda x, y, **k: goto.append((x, y)) or True
        np.testing.assert_array_equal(mission._after_kick(), [10.7, 2.6])
        self.assertEqual(goto[0][1], m6.GOAL_FAR_VIEW_Y)
        self.assertNotIn('kick_goal_assumed', mission.stats)

    def test_close_kick_looks_across_the_goal_before_walking_out(self):
        # mouth-east h2 12/17: ball in the net at (10.87, 0.81), 43 deg off
        # the centre heading from (10.51, 3.23); found after a 25 s walk out.
        mission = self.mission(None)
        mission._pose = lambda: (10.51, 3.23, -1.7)
        faced, gates = [], []
        mission._face = lambda yaw, **k: faced.append(yaw) or True
        looks = iter([None, np.array([10.87, .81])])

        def observe(*a, **k):
            gates.append(k.get('gate'))
            return next(looks)
        mission._observe = observe
        mission._goto = lambda *a, **k: self.fail('no walk out when the east half shows the ball')
        np.testing.assert_allclose(mission._after_kick(np.array([10.20, 3.14]), math.radians(-99.)),
                                   [10.87, .81])
        ball_bearing = math.atan2(.81 - 3.23, 10.87 - 10.51)
        self.assertLess(abs(m6.wrap(faced[-1] - ball_bearing)), math.radians(30.))
        self.assertEqual(gates[-1], m6.GOAL_GATE)
        self.assertEqual(mission.stats['goal_side_look_found'], 1)

    def test_far_kick_needs_no_goal_half_looks(self):
        mission = self.mission(None)
        mission._pose = lambda: (9.5, 6.8, -1.57)
        mission._face = lambda *a, **k: self.fail('both halves are inside the centre look')
        self.assertIsNone(mission._look_across_goal())

    def test_ball_on_the_goal_line_is_pushed_straight_in(self):
        direction, stand, toward_goal = m6.Mission6._plan(None, np.array([10.44, 1.98]))
        np.testing.assert_allclose(direction, [0., -1.], atol=1e-12)
        self.assertTrue(toward_goal)
        np.testing.assert_allclose(m6.clamp_robot(stand), stand)

    def test_wide_kick_found_by_the_side_look_keeps_playing(self):
        mission = self.mission(None)                    # r2 dev-south-west: (11.6, 3.7)
        headings = []
        mission._scan = lambda h, *a, **k: headings.append(h) or np.array([11.6, 3.7])
        np.testing.assert_array_equal(mission._after_kick(), [11.6, 3.7])
        self.assertEqual(len(headings[0]), 2)
        self.assertNotIn('kick_goal_assumed', mission.stats)

    def test_ball_on_the_line_is_not_taken_as_scored(self):
        mission = self.mission([9.16, 2.01])            # r2 dev-default: really (9.14, 2.02)
        np.testing.assert_array_equal(mission._after_kick(), [9.16, 2.01])
        self.assertNotIn('kick_goal_assumed', mission.stats)

    def test_ball_in_the_field_keeps_playing(self):
        mission = self.mission([9.0, 4.5])
        np.testing.assert_array_equal(mission._after_kick(), [9.0, 4.5])
        self.assertNotIn('kick_goal_assumed', mission.stats)

    def test_kick_landing_follows_the_predicted_line(self):
        point, into_goal = m6.kick_landing([9.25, 6.8], -math.pi/2)
        self.assertTrue(into_goal)
        self.assertTrue(m6.in_goal(point))
        point, into_goal = m6.kick_landing([7.5, 5.7], math.radians(-25.))   # r2 dev-south-west
        self.assertFalse(into_goal)
        self.assertLess(point[0], m6.PITCH_XY[1])
        point, into_goal = m6.kick_landing([7.5, 8.3], math.radians(-150.))  # into the west wall
        self.assertFalse(into_goal)
        self.assertGreater(point[0], m6.PITCH_XY[0])

    def test_side_looks_follow_the_predicted_line(self):
        mission = self.mission(None)                    # r2 dev-south-west: (11.6, 3.7)
        mission._pose = lambda: (7.3, 5.9, .5)
        headings = []
        mission._scan = lambda h, *a, **k: headings.append(h) or np.array([11.6, 3.7])
        found = mission._after_kick(np.array([7.5, 5.7]), math.radians(-58.))
        np.testing.assert_array_equal(found, [11.6, 3.7])
        actual = math.atan2(3.7 - 5.9, 11.6 - 7.3)
        self.assertLess(min(abs(m6.wrap(h - actual)) for h in headings[0]), math.radians(15.))

    def test_predicted_wide_kick_unseen_is_searched_not_scored(self):
        mission = self.mission(None)
        mission._face = lambda *a, **k: True
        mission._acquire = lambda *a, **k: np.array([6.4, 4.0])
        found = mission._after_kick(np.array([7.5, 8.3]), math.radians(-150.))
        np.testing.assert_array_equal(found, [6.4, 4.0])
        self.assertNotIn('kick_goal_assumed', mission.stats)
        self.assertEqual(mission.stats['reacquisitions'], 1)


class BackAndLookTests(unittest.TestCase):
    def mission(self, pose=(9.3, 4.2, -1.57)):
        mission = bare_mission()
        mission.stats = {'goal_confirmed_after_push': 0, 'unseen_after_goal_push': 0,
                         'reacquisitions': 0, 'pushes': 2}
        mission._face = lambda *a, **k: True
        mission._pose = lambda: pose
        mission._back_up = lambda *a, **k: self.fail('blind back-up not expected')
        mission._scan = lambda *a, **k: self.fail('turning scan not expected')
        return mission

    def test_midfield_push_backs_up_along_the_line_before_side_views(self):
        mission = self.mission()
        found = np.array([9.6, 3.9])
        calls = []

        def observe(*a, **k):
            calls.append(k)
            return found if k.get('max_back') else None    # blind zone at the end point
        mission._observe = observe
        result = mission._after_push(np.array([9.3, 5.4]), np.array([0., -1.]), False)
        np.testing.assert_array_equal(result, found)
        self.assertEqual(calls[1]['max_back'], m6.BACK_LOOK)
        self.assertEqual(calls[1]['creep_vx'], m6.BACKUP_VX)
        self.assertEqual(mission.stats['back_look_found'], 1)

    def test_back_look_reaches_a_ball_left_behind_the_end_point(self):
        # goal-side-west v3 12/17: the ball stopped 0.72 m behind the push end; it must
        # end up beyond the ~1.5 m blind zone, ideally near VIEW_RANGE.
        self.assertGreaterEqual(m6.BACK_LOOK - .75, m6.VIEW_RANGE)

    def test_full_back_look_skips_the_second_blind_back_up(self):
        mission = self.mission(pose=(9.3, 4.2, -1.57))
        scans = []
        mission._observe = lambda *a, **k: None
        mission._look_across_push = lambda *a, **k: None
        mission._scan = lambda headings, *a, **k: scans.append(list(headings)) and None
        mission._acquire = lambda *a, **k: np.array([9.0, 6.0])
        result = mission._after_push(np.array([9.3, 5.4]), np.array([0., -1.]), False)
        np.testing.assert_array_equal(result, [9.0, 6.0])
        self.assertAlmostEqual(mission.last_back_look, m6.BACK_LOOK)
        self.assertEqual(len(scans), 1)               # in-place sweep only
        self.assertEqual(mission.stats['reacquisitions'], 1)

    def test_kick_back_look_keeps_its_distance(self):
        self.assertEqual(m6.KICK_BACK_LOOK, 2.0)

    def test_back_up_is_shortened_near_a_wall(self):
        # An off-wall nudge pointing south from the north wall backs north.
        mission = self.mission(pose=(9.3, 9.0, -1.57))
        calls = []
        mission._observe = lambda *a, **k: calls.append(k) or None
        mission._back_and_look(np.array([0., -1.]), np.array([9.3, 8.]), 3.)
        self.assertLessEqual(9.0 + calls[0]["max_back"], m6.ROBOT_Y_MAX + 1e-9)
        self.assertGreater(calls[0]["max_back"], .5)

    def test_goal_mouth_push_does_not_back_straight_up(self):
        # A ball 1-2 m behind the robot would be heeled north (12/11 run).
        mission = self.mission(pose=(9.2, 1.8, -1.57))
        mission._back_and_look = lambda *a, **k: self.fail('no straight back-up at the mouth')
        scored = np.array([9.0, 1.2])
        mission._look_from_goal_side = lambda *a, **k: (True, scored)
        result = mission._after_push(np.array([9.2, 3.]), np.array([0., -1.]), True)
        np.testing.assert_array_equal(result, scored)


    def test_unseen_after_goal_side_look_checks_the_net_from_close(self):
        mission = self.mission(pose=(9.2, 1.8, -1.57))
        mission._look_from_goal_side = lambda *a, **k: (True, None)
        scored = np.array([9.38, 1.11])
        goto = []
        mission._goto = lambda x, y, **k: goto.append((x, y)) or True
        mission._observe = lambda *a, **k: scored if k.get('prior') is m6.GOAL_CENTRE else None
        result = mission._after_push(np.array([8.3, 2.5]), np.array([0., -1.]), True)
        np.testing.assert_array_equal(result, scored)
        self.assertEqual(goto[-1][1], m6.GOAL_VIEW_Y)
        self.assertEqual(mission.stats['goal_confirmed_after_push'], 1)


class EastRoomExitTests(unittest.TestCase):
    def test_lateral_recentering_happens_before_the_door_crossing(self):
        mission = bare_mission()
        mission.deadline = m6.time.monotonic() + 30.
        poses = iter(((19.1, 18.4, 1.0), (18.9, 17.8, np.pi),
                      (18.9, 17.51, np.pi), (16.78, 17.48, np.pi)))
        actions = []
        doors = []
        routes = []
        mission._pose = lambda: next(poses)
        mission._face = lambda yaw, **_: abs(yaw - np.pi) < 1e-6
        mission.cmd_vel = lambda *v: actions.append(v)
        mission.nav = SimpleNamespace(goto=lambda x, y, **_: doors.append((x, y)) or True,
                                      route_to=lambda x, y, **_: routes.append((x, y)) or True,
                                      stop=lambda: None)
        with patch.object(m6.time, 'sleep', lambda _: None):
            self.assertTrue(mission._enter_pitch())
        self.assertEqual(doors, [(19.0, 17.5)])
        self.assertEqual(routes, [m6.ENTRY])
        self.assertAlmostEqual(actions[0][0], 0.)
        self.assertGreater(actions[0][1], 0.)
        self.assertGreater(actions[1][0], .2)


class StuckEstimateTests(unittest.TestCase):
    def test_estimate_cycling_without_pushes_is_rejected_and_searched_again(self):
        mission = bare_mission()
        mission.begin_mission = lambda *a, **k: None
        mission.result = lambda **data: data
        phantom, real = np.array([5.86, 10.2]), np.array([8.1, 0.8])
        nav = SimpleNamespace(route_to=lambda *a, **k: True, stop=lambda: None,
                              pose=lambda: (16., 11., 0.))
        acquired = iter([phantom, real])
        mission._acquire = lambda **k: next(acquired)
        mission._cycle = lambda ball: ball          # e.g. a failed wall escape: no push
        with patch.object(m6, 'Navigator', return_value=nav), \
                patch.object(m6, 'RGBD', return_value=SimpleNamespace()):
            result = mission.run()
        self.assertEqual(result['ball_xy'], [8.1, 0.8])
        self.assertEqual(mission._rejected, [(5.86, 10.2)])
        self.assertEqual(result['rejected_estimates'], 1)


class FakeLocalizer:
    def __init__(self, poses):
        self.poses = list(poses)
        self.stale = False

    def update(self):
        if len(self.poses) > 1:
            return self.poses.pop(0)
        return self.poses[0]


class RespawnRestartTests(unittest.TestCase):
    def run_mission(self, respawns_during_acquire, localizer_poses=((16., 11., 0.),)):
        mission = bare_mission()
        mission.begin_mission = lambda *a, **k: None
        mission.result = lambda **data: data
        routes = []
        localizer = FakeLocalizer(localizer_poses)
        nav = SimpleNamespace(route_to=lambda x, y, timeout: routes.append((x, y)) or True,
                              stop=lambda: None, localizer=localizer, pose=localizer.update)
        calls = {'n': 0}

        def acquire(**options):
            calls['n'] += 1
            if calls['n'] <= respawns_during_acquire:
                mission._respawn_count += 1      # a /g1/respawned notification
                mission._check_run()
            return np.array([9.25, 1.4])          # observed inside the goal

        mission._acquire = acquire
        with patch.object(m6, 'Navigator', return_value=nav), \
                patch.object(m6, 'RGBD', return_value=SimpleNamespace()), \
                patch.object(m6.time, 'sleep', lambda s: None):
            result = mission.run()
        mission.fake_localizer = localizer
        return result, routes, mission

    def test_respawn_restarts_from_the_entry_and_searches_again(self):
        result, routes, mission = self.run_mission(1)
        self.assertNotIn('error', result)
        self.assertEqual(result['respawn_restarts'], 1)
        self.assertEqual(routes, [m6.ENTRY, m6.ENTRY])
        self.assertEqual(result['ball_xy'], [9.25, 1.4])

    def test_stale_pre_respawn_pose_is_not_accepted(self):
        # The localizer keeps reporting the old soccer-field pose for a while.
        old = [(9.0, 8.0, 0.)]*5
        result, routes, mission = self.run_mission(1, localizer_poses=old+[(16.02, 10.97, 0.)])
        self.assertNotIn('error', result)
        self.assertEqual(len(routes), 2)
        # Every stale soccer-field pose was read and rejected before re-entry.
        self.assertEqual(mission.fake_localizer.poses, [(16.02, 10.97, 0.)])

    def test_restart_budget_follows_the_two_respawn_rule(self):
        result, routes, _ = self.run_mission(3)
        self.assertTrue(result.get('restart_required'))
        self.assertIn('respawn', result['error'].lower())
        self.assertEqual(result['respawn_restarts'], m6.RESPAWN_RESTARTS+1)
        self.assertEqual(len(routes), m6.RESPAWN_RESTARTS+1)


if __name__ == '__main__':
    unittest.main()


class ApproachBlindTests(unittest.TestCase):
    """Simulated gait: body-frame cmd_vel integrated on a fake clock."""

    def walk(self, ahead, lateral):
        mission = bare_mission()
        state = {'pose': np.array([0., 0., 0.]), 'vel': (0., 0., 0.), 't': 0.}

        def sleep(dt):
            vx, vy, w = state['vel']
            x, y, th = state['pose']
            state['pose'] = np.array([x + (vx*math.cos(th) - vy*math.sin(th))*dt,
                                      y + (vx*math.sin(th) + vy*math.cos(th))*dt, th + w*dt])
            state['t'] += dt
        mission.deadline = float('inf')
        mission.nav = SimpleNamespace(stop=lambda: state.update(vel=(0., 0., 0.)))
        mission.cmd_vel = lambda vx, vy, w: state.update(vel=(vx, vy, w))
        mission._pose = lambda: tuple(state['pose'])
        fake_time = SimpleNamespace(monotonic=lambda: state['t'], sleep=sleep)
        with patch.object(m6, 'time', fake_time):
            rel = mission._approach_blind(0., ahead, lateral)
        return rel, state['pose']

    def test_remaining_camera_offset_is_walked_off_sideways(self):
        rel, pose = self.walk(2.0, .12)
        self.assertIsNotNone(rel)
        self.assertLess(abs(rel[1]), .04)
        self.assertGreater(pose[1], .08)
        self.assertTrue(m6.KICK_BOX[0][0] <= rel[0] <= m6.KICK_BOX[0][1])

    def test_aligned_ball_keeps_the_start_line(self):
        rel, pose = self.walk(2.0, 0.)
        self.assertIsNotNone(rel)
        self.assertLess(abs(pose[1]), .01)


class DeliberateRespawnTests(unittest.TestCase):
    def mission(self):
        mission = bare_mission()
        mission.stats = {'respawn_restarts': 0}
        mission.kick = SimpleNamespace()
        mission._rejected = []
        return mission

    def test_unrecoverable_spots(self):
        self.assertTrue(m6.unrecoverable(np.array([12.80, 2.93])))    # 12/16 f1 dev-south-west
        self.assertFalse(m6.unrecoverable(np.array([12.80, 0.53])))   # behind the line: repeats only
        self.assertFalse(m6.unrecoverable(np.array([5.70, 1.50])))
        self.assertFalse(m6.unrecoverable(np.array([9.25, 2.05])))    # on the line between the posts
        self.assertFalse(m6.unrecoverable(np.array([12.65, 3.00])))   # clearing kick case
        self.assertTrue(m6.unrecoverable(np.array([5.72, 2.60])))     # 12/16 w1-w3 goal-side-west 0/3
        self.assertTrue(m6.unrecoverable(np.array([5.64, 3.83])))     # w1: slid north, still on the wall
        self.assertFalse(m6.unrecoverable(np.array([5.95, 3.90])))    # wall-west-low: 0.35 m off, freed
        np.testing.assert_allclose(m6.WALL_BALL_X, (5.89, 12.72))
        self.assertTrue(m6.unrecoverable(np.array([5.83, 3.20])))     # 12/16 wall-west-low-g2: kicks missed

    def test_gives_up_at_once_on_an_unrecoverable_ball(self):
        mission = self.mission()
        ball = np.array([12.80, 2.93])
        mission._rejected.append(tuple(ball))
        self.assertTrue(mission._give_up(ball))

    def test_other_spots_need_a_repeated_rejection(self):
        mission = self.mission()
        ball = np.array([6.47, 10.02])                                # NW corner (12/15 e1)
        mission._rejected.append(tuple(ball))
        self.assertFalse(mission._give_up(ball))
        mission._rejected.append((6.40, 10.10))
        self.assertTrue(mission._give_up(ball))

    def test_never_gives_up_next_to_a_corner_flag(self):
        # 12/16 r4: a phantom at (5.97, 0.70) while the ball was in the goal
        mission = self.mission()
        ball = np.array([5.97, 0.70])
        mission._rejected += [tuple(ball), tuple(ball)]
        self.assertTrue(m6.near_corner_flag(ball))
        self.assertFalse(mission._give_up(ball))
        self.assertFalse(m6.near_corner_flag(np.array([12.80, 2.61])))

    def test_behind_the_line_needs_a_repeated_rejection(self):
        mission = self.mission()
        ball = np.array([11.95, 1.40])                                # beside the net, behind the line
        mission._rejected.append(tuple(ball))
        self.assertFalse(mission._give_up(ball))
        mission._rejected.append(tuple(ball))
        self.assertTrue(mission._give_up(ball))

    def test_no_give_up_without_kick_policy_or_restarts(self):
        mission = self.mission()
        ball = np.array([12.80, 2.93])
        mission.kick = None
        self.assertFalse(mission._give_up(ball))
        mission = self.mission()
        mission.stats['respawn_restarts'] = m6.RESPAWN_RESTARTS
        self.assertFalse(mission._give_up(ball))

    def test_deliberate_respawn_waits_for_the_public_respawn(self):
        mission = self.mission()
        mission.nav = SimpleNamespace(stop=lambda: None)
        mission._respawn_count = 0
        calls = []

        def collapse(log=None):
            calls.append('collapse')
            mission._respawn_count = 1
        mission.kick = SimpleNamespace(collapse=collapse)
        self.assertTrue(mission._deliberate_respawn(np.array([12.8, 2.9])))
        self.assertEqual(calls, ['collapse'])
        self.assertEqual(mission.stats['deliberate_respawns'], 1)

    def test_no_respawn_plays_on(self):
        mission = self.mission()
        mission.nav = SimpleNamespace(stop=lambda: None)
        mission._respawn_count = 0
        mission.kick = SimpleNamespace(collapse=lambda log=None: None)
        clock = iter(range(0, 100))
        with patch.object(m6, 'time', SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda s: None)):
            self.assertFalse(mission._deliberate_respawn(np.array([12.8, 2.9])))


class CollapseTests(unittest.TestCase):
    def test_collapse_restores_the_official_gains(self):
        from custom.mission_6 import kick
        from custom.training.kick import contract
        np.testing.assert_allclose(kick.KP, contract.KP)
        np.testing.assert_allclose(kick.KD, contract.KD)
        policy = kick.KickPolicy.__new__(kick.KickPolicy)
        policy._cv = threading.Condition()
        policy._index = np.arange(29)
        policy._q = np.zeros(29, dtype=np.float32)
        state = {'seq': 0}
        type(policy)._joint_seq = property(lambda self: state.__setitem__('seq', state['seq'] + 1)
                                           or state['seq'])
        sent = []
        policy._JointState = lambda **k: k
        policy._Float32 = lambda **k: k
        policy._pub = SimpleNamespace(publish=lambda m: sent.append(('cmd', m)))
        policy._gains_pub = SimpleNamespace(publish=lambda m: sent.append(('gains', m)))
        policy._hold_pub = SimpleNamespace(publish=lambda m: sent.append(('hold', m)))
        policy._walk_hold = SimpleNamespace(publish=lambda m: sent.append(('walk_hold', m)))
        try:
            policy.collapse(log=lambda text: None, seconds=.1)
        finally:
            del type(policy)._joint_seq
        gains = [m for kind, m in sent if kind == 'gains']
        self.assertEqual(gains[0]['position'], [0.] * 29)               # limp first
        np.testing.assert_allclose(gains[-1]['position'], contract.KP)  # restored last
        self.assertEqual(sent[-1][0], 'gains')                          # no command after restoring
        self.assertEqual(len([m for kind, m in sent if kind == 'cmd']), 5)
        # The external sensor gait must stay quiet while G1 goes limp.
        self.assertEqual(sent[0], ('walk_hold', {'data': 1.1}))


class DeliberateRespawnRunTests(unittest.TestCase):
    def run_mission(self, cycle, first_ball):
        mission = bare_mission()
        mission.begin_mission = lambda *a, **k: None
        mission.result = lambda **data: data
        mission.policies = {'kick': SimpleNamespace(name='kick_policy.onnx')}
        nav = SimpleNamespace(route_to=lambda *a, **k: True, stop=lambda: None,
                              pose=lambda: (16., 11., 0.),   # _enter_pitch: west of the east rooms
                              localizer=FakeLocalizer([(16., 11., 0.)]))
        balls = iter([first_ball, np.array([9.25, 1.2])])      # after the respawn: in the goal
        mission._acquire = lambda **k: next(balls)
        mission._cycle = cycle
        mission._wait_for_localization = lambda: False
        collapses = []

        def collapse(log=None):
            collapses.append(1)
            mission._respawn_count += 1
        fake_kick = SimpleNamespace(collapse=collapse)
        with patch.object(m6, 'Navigator', return_value=nav), \
                patch.object(m6, 'RGBD', return_value=SimpleNamespace()), \
                patch.object(m6.kick_policy, 'KickPolicy', return_value=fake_kick), \
                patch.object(m6.keeper_timing, 'KeeperTracker', return_value=None):
            result = mission.run()
        return result, collapses

    def test_unrecoverable_ball_falls_over_before_trying(self):
        cycles = []
        result, collapses = self.run_mission(lambda ball: cycles.append(ball) or ball,
                                             np.array([12.80, 2.61]))   # 12/16 r1/r2 goal-side-east
        self.assertEqual(collapses, [1])
        self.assertEqual(cycles, [])
        self.assertEqual(result['ball_xy'], [9.25, 1.2])
        self.assertEqual(result['respawn_restarts'], 1)
        self.assertEqual(result['deliberate_respawns'], 1)

    def test_lost_localization_at_the_goal_mouth_does_not_fall_over(self):
        def cycle(ball):
            raise RuntimeError('Stale localization: no accepted LiDAR measurement for 1.01s')
        result, collapses = self.run_mission(cycle, np.array([9.5, 3.0]))
        self.assertEqual(collapses, [])
        self.assertIn('error', result)

    def test_phantom_behind_the_line_does_not_fall_over(self):
        balls = []
        result, collapses = self.run_mission(lambda ball: balls.append(ball) or np.array([9.25, 1.2]),
                                             np.array([5.97, 0.70]))   # r4: flag, ball was in the goal
        self.assertEqual(collapses, [])
        self.assertEqual(len(balls), 1)

    def test_lost_localization_falls_over_instead_of_ending(self):
        def cycle(ball):
            raise RuntimeError('Stale localization: no accepted LiDAR measurement for 1.01s')
        result, collapses = self.run_mission(cycle, np.array([10.0, 6.0]))
        self.assertEqual(collapses, [1])
        self.assertEqual(result['deliberate_respawns'], 1)
        self.assertEqual(result['ball_xy'], [9.25, 1.2])
        self.assertNotIn('error', result)


class CornerLookTests(unittest.TestCase):
    """12/16 mouth-east-g2: a deflected kick stopped at (12.83, 2.58) and the
    east vantage never looked south; the run timed out."""

    def test_goal_side_vantages_look_into_the_corners(self):
        east = m6.corner_looks(m6.EAST_VIEW)
        self.assertEqual(len(east), 1)
        self.assertAlmostEqual(math.degrees(east[0]), -71.9, delta=1.)
        mouth = m6.corner_looks((9.25, m6.GOAL_VIEW_Y))
        self.assertEqual(sorted(round(math.degrees(h)) for h in mouth), [-161, -19])
        self.assertEqual(len(m6.corner_looks((6.5, 4.2))), 1)

    def test_north_vantages_do_not(self):
        self.assertEqual(m6.corner_looks((6.5, 9.4)), [])
        self.assertEqual(m6.corner_looks((12.1, 9.4)), [])

    def test_vantage_scans_the_corner_first(self):
        mission = bare_mission()
        mission._goto = lambda *a, **k: True
        seen = []
        mission._scan = lambda headings, *a, **k: seen.extend(headings)
        mission._scan_vantage(m6.EAST_VIEW)
        self.assertLess(seen[0], -1.)          # south: the east corner
        self.assertEqual(len(seen), 8)


@patch.object(m6, 'STANCE_GATE', True)
class StanceStopTests(unittest.TestCase):
    """_stance_ready: stop the final approach while the left foot swings forward."""

    def mission(self, state):
        mission = bare_mission()
        mission.stats = {}
        mission.log = lambda *a, **k: None
        mission.kick = SimpleNamespace(stance=lambda: state)
        return mission

    def test_without_joint_data_the_old_rule_applies(self):
        mission = bare_mission()
        mission.kick = None
        self.assertFalse(mission._stance_ready(.01))
        self.assertTrue(mission._stance_ready(0.))

    def test_rising_left_foot_stops_inside_the_window(self):
        mission = self.mission((.02, .6))
        self.assertTrue(mission._stance_ready(m6.STANCE_WINDOW - .01))
        self.assertEqual(mission.stats['stance_stops'], 1)

    def test_falling_or_far_ahead_foot_keeps_walking(self):
        self.assertFalse(self.mission((.03, -.5))._stance_ready(.0))
        self.assertFalse(self.mission((.09, .5))._stance_ready(.0))

    def test_overshoot_stops_anyway(self):
        mission = self.mission((.0, -.5))
        self.assertTrue(mission._stance_ready(-m6.STANCE_OVERSHOOT))
        self.assertEqual(mission.stats['stance_timeouts'], 1)


class StaggerTests(unittest.TestCase):
    def test_default_stance_is_level_and_left_hip_forward_is_positive(self):
        from custom.mission_6 import kick
        q = kick.DEFAULT_POS.copy()
        self.assertLess(abs(kick.stagger(q)), .002)
        q[0] -= .1            # left hip pitch forward
        q[6] += .1            # right hip pitch back
        self.assertGreater(kick.stagger(q), .1)


class KickHoldRefreshTests(unittest.TestCase):
    def test_kick_keeps_the_localizer_hold_alive_in_sim_time(self):
        # 12/17 dev-centre-s8: a wall-time hold ended mid-kick in a slow sim.
        import threading
        from custom.mission_6 import kick
        policy = object.__new__(kick.KickPolicy)
        policy._joint_seq = 0

        class Ticking(threading.Condition):
            def wait_for(cond, predicate, timeout=None):
                policy._joint_seq += 1
                return predicate()
        policy._cv = Ticking()
        policy._joint_stamp = 0.
        policy._gravity = np.array([0., 0., -1.])
        policy._gyro = np.zeros(3)
        policy._q = kick.DEFAULT_POS.copy()
        policy._dq = np.zeros(29)
        policy.session = SimpleNamespace(run=lambda *a: [np.zeros((1, 29), dtype=np.float32)])
        policy._JointState = SimpleNamespace
        policy._pub = SimpleNamespace(publish=lambda msg: None)
        holds = []
        policy.hold_localizer = holds.append
        policy._kick_steps(.3, 0., 0)
        self.assertEqual(len(holds), (kick.STEPS - 1)//kick.HOLD_REFRESH_STEPS)
        self.assertTrue(all(h >= 1.5 for h in holds))
        self.assertAlmostEqual(holds[0], (kick.STEPS - kick.HOLD_REFRESH_STEPS)*.02 + 1.5)


class StanceGateOffTests(unittest.TestCase):
    def test_gate_off_keeps_the_old_stop_rule(self):
        self.assertFalse(m6.STANCE_GATE)
        mission = bare_mission()
        mission.stats = {}
        mission.log = lambda *a, **k: None
        mission.kick = SimpleNamespace(stance=lambda: (.02, .6))
        self.assertFalse(mission._stance_ready(.01))
        self.assertTrue(mission._stance_ready(0.))
        self.assertNotIn('stance_stops', mission.stats)
