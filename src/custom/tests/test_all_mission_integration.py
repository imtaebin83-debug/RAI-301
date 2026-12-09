"""CPU contracts for the all-mission v2 integration."""
import math
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from custom.sensor_mission import Mission
from custom.mission_3.mission_3 import Mission3
from custom.mission_6.mission_6 import Mission6, in_goal
from custom.testing.all_missions import cases


class IntegrationTests(unittest.TestCase):
    def test_all_six_use_public_sensor_adapter(self):
        import importlib
        for n in range(1,7):
            cls=getattr(importlib.import_module(f'custom.mission_{n}.mission_{n}'),f'Mission{n}')
            self.assertTrue(issubclass(cls,Mission))

    def test_manifest_runs_all_six_without_intermediate_reset(self):
        chain=next(c for c in cases() if c['id']=='all-six-blue')
        self.assertEqual(chain['missions'],[1,2,3,4,5,6])
        self.assertEqual(chain['m2_color'],'blue')

    def test_scenario_moves_objects_with_classroom_without_mutating_default(self):
        from custom.mission_2.evaluate import scenario_for_case
        default = {'room_order':['classroom','medical','cafeteria'],
                   'panda_task':{'pencil_xy':[21.,19.7], 'cup_xy':[21.4,19.7]}}
        for index, order in enumerate((['classroom','medical','cafeteria'],
                                      ['medical','classroom','cafeteria'],
                                      ['medical','cafeteria','classroom'])):
            result = scenario_for_case(default, {'room_order':order})
            self.assertAlmostEqual(result['panda_task']['pencil_xy'][1],19.7-7*index)
            self.assertAlmostEqual(result['panda_task']['cup_xy'][1],19.7-7*index)
        self.assertEqual(default['panda_task']['pencil_xy'],[21.,19.7])

    def test_goal_push_reobserves_after_retreat_before_wide_search(self):
        import numpy as np
        fresh=np.array([9.2,1.4])
        node = Mission6.__new__(Mission6)
        node._face = Mock()
        node._back_up = Mock()
        node._observe = Mock(return_value=fresh)
        node._scan = Mock()
        node._pose = Mock(return_value=(9.2, 6.5, -1.57))
        node.stats = {'goal_confirmed_after_push': 0}
        result = node._after_push(np.array([9.2, 3.]), np.array([0., -1.]), True)
        np.testing.assert_array_equal(result,fresh)
        node._back_up.assert_called_once_with(3.5,seconds=30.)
        node._scan.assert_not_called()
        # The first look after the retreat is goal-centred and confirms the score.
        self.assertEqual(node.stats['goal_confirmed_after_push'],1)
        np.testing.assert_array_equal(node._observe.call_args_list[0].kwargs['prior'],[9.25,1.4])

    def test_cliff_begin_error_still_stops(self):
        node=SimpleNamespace(begin_mission=Mock(side_effect=TimeoutError('no simulator')),
            result=lambda **data:data, stop=Mock(), gap_falls=0)
        self.assertIn('no simulator',Mission3.run(node)['error'])
        node.stop.assert_called_once()

    def test_cliff_routes_to_entry_before_course_waypoints(self):
        node=SimpleNamespace(begin_mission=Mock(return_value=None),result=lambda **d:d,
            stop=Mock(),log=Mock(),gap_falls=0,latest=Mock(return_value=None),
            ENTRY=Mission3.ENTRY,ENTRY_SPEED=Mission3.ENTRY_SPEED)
        node._sim_seconds = Mission3._sim_seconds.__get__(node)
        node._drive_segment = Mission3._drive_segment.__get__(node)
        nav=Mock()
        nav.route_to.return_value=False
        with patch('custom.mission_3.mission_3.Navigator',return_value=nav):
            result=Mission3.run(node)
        self.assertIn("public doors",result["error"])
        self.assertEqual(result["segment_timings"][0]["kind"], "entry")
        self.assertFalse(result["segment_timings"][0]["reached"])
        nav.goto.assert_not_called()

    def test_soccer_begin_error_still_stops(self):
        node=SimpleNamespace(begin_mission=Mock(side_effect=TimeoutError('no simulator')),
            result=lambda **data:data, stop=Mock(),respawn_count=0)
        self.assertIn('no simulator',Mission6.run(node)['error'])
        node.stop.assert_called_once()

    def test_soccer_uses_shared_navigation_and_remaining_budget(self):
        node=SimpleNamespace(_check_run=Mock(),nav=Mock(),deadline=time.monotonic()+2.)
        Mission6._goto(node,10.,5.,timeout=40.,speed=.28)
        args=node.nav.goto.call_args
        self.assertEqual(args.args,(10.,5.))
        self.assertLessEqual(args.kwargs['timeout'],2.)
        self.assertEqual(args.kwargs['speed'],.28)

    def test_soccer_turn_corrects_small_error_before_accepting_heading(self):
        for sign in (-1.,1.):
            node=SimpleNamespace(deadline=10.,nav=Mock(),cmd_vel=Mock(),
                _pose=Mock(side_effect=[(9.,8.,sign*.1),(9.,8.,sign*.03)]))
            with patch('custom.mission_6.mission_6.time.monotonic',return_value=0.), \
                 patch('custom.mission_6.mission_6.time.sleep'):
                self.assertTrue(Mission6._face(node,0.))
            node.cmd_vel.assert_called_once_with(0.,0.,-sign*.18)
            node.nav.stop.assert_called_once()

    def test_soccer_guard_rejects_respawn_and_expired_budget(self):
        node=SimpleNamespace(respawn_count=1,_run_respawn_count=0,
                             deadline=time.monotonic()+10,stop=Mock())
        with self.assertRaisesRegex(RuntimeError,'respawn'):
            Mission6._check_run(node)
        node.respawn_count=0
        node.deadline=time.monotonic()-1
        with self.assertRaises(TimeoutError):
            Mission6._check_run(node)

    def test_goal_hint_excludes_back_wall_and_nonfinite_ball(self):
        self.assertTrue(in_goal((9.25,1.4)))
        for xy in ((9.25,-1.),(9.25,8.),(5.,1.4),(float('nan'),1.4)):
            self.assertFalse(in_goal(xy))


if __name__=='__main__':
    unittest.main()
