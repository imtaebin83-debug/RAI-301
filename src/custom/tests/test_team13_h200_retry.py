"""Retry rules of the H200 readiness check (no network)."""
import subprocess
import unittest
from unittest import mock

from custom import team13_models as models

READY = subprocess.CompletedProcess([], 0, 'TEAM13_H200_READY\n', '')
NO_LINK = subprocess.CompletedProcess([], 255, '', 'Connection timed out')
NOT_READY = subprocess.CompletedProcess([], 1, '', '')
SLOW = subprocess.TimeoutExpired('ssh', 12)


class RetryTest(unittest.TestCase):
    def check(self, *results):
        with mock.patch.object(models, 'ssh_command', return_value=['ssh']), \
                mock.patch.object(models.time, 'sleep'), \
                mock.patch.object(models.subprocess, 'run', side_effect=results) as run:
            try:
                models.require_h200()
                ok = True
            except models.H200Unavailable:
                ok = False
        return ok, run.call_count

    def test_ready_at_once(self):
        self.assertEqual(self.check(READY), (True, 1))

    def test_link_failure_then_ready(self):
        self.assertEqual(self.check(NO_LINK, SLOW, READY), (True, 3))

    def test_gives_up_after_three(self):
        self.assertEqual(self.check(NO_LINK, NO_LINK, NO_LINK), (False, 3))
        self.assertEqual(self.check(SLOW, SLOW, SLOW), (False, 3))

    def test_server_not_ready_is_final(self):
        self.assertEqual(self.check(NOT_READY), (False, 1))


if __name__ == '__main__':
    unittest.main()
