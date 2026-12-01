"""Guard phase intervention boundaries and the stable arrival condition."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from custom.mission_5.keypose_policy import Policy, materialize, validate_model


CHECKPOINT = Path(__file__).resolve().parents[1] / 'keyposes.json'


class PhaseExecutionTests(unittest.TestCase):
    def test_contact_phase_and_unsafe_values_are_rejected(self):
        model = json.loads(CHECKPOINT.read_text())
        for options in ({'close': {'minimum_seconds': .1}},
                        {'release': {'minimum_seconds': .1}},
                        {'carry': {'max_position_step_m': .1}},
                        {'lift': {'minimum_seconds': float('nan')}}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                validate_model({**model, 'phase_execution': options})

    def test_shortened_dwell_still_requires_two_distinct_arrival_samples(self):
        model = json.loads(CHECKPOINT.read_text())
        model['phase_execution'] = {'lift': {'minimum_seconds': 1., 'max_position_step_m': .02}}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)/'policy.json'
            checkpoint.write_text(json.dumps(model))
            policy = Policy(checkpoint)
        policy._scene = {'pencil_xy': [.37, .10], 'holder_xy': [.45, -.21], 'pencil_yaw': .2}
        policy._index = next(i for i, phase in enumerate(model['phases']) if phase['name'] == 'lift')
        policy.stage = 'lift'
        policy._stage_started = policy._start = 0.
        target = materialize(model['phases'][policy._index], policy._scene)
        arrived = np.r_[target[:3, 3], Rotation.from_matrix(target[:3, :3]).as_rotvec(), .015, -.015]
        moving = arrived.copy()
        moving[2] -= .12

        action = policy.act({'state': moving, 'time': 2.})['actions'][0]
        self.assertAlmostEqual(np.linalg.norm(action[:3]) * .05, .02)
        self.assertEqual(policy.stage, 'lift')
        policy.act({'state': arrived, 'time': 2.1})
        policy.act({'state': arrived, 'time': 2.1})
        self.assertEqual(policy.stage, 'lift')
        self.assertFalse(policy.debug['ready'])
        policy.act({'state': arrived, 'time': 2.2})
        self.assertEqual(policy.stage, 'upright')
        self.assertEqual(policy.controller['max_position_step_m'], model['controller']['max_position_step_m'])


if __name__ == '__main__':
    unittest.main()
