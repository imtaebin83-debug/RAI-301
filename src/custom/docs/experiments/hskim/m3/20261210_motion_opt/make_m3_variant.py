"""Create orthogonal M3 turning and long-straight trial variants."""
import sys
from pathlib import Path

p = Path(sys.argv[1])
profile = sys.argv[2]
gains = {"baseline": (1.0, .34), "corner": (1.35, .34),
         "straight": (1.0, .40), "combined": (1.35, .40)}
turn_gain, long_speed = gains[profile]
s = p.read_text()
s = s.replace("    STRAIGHT_SPEED = .34\n", f"""    STRAIGHT_SPEED = .34
    LONG_STRAIGHT_SPEED = {long_speed:.2f}
    LONG_STRAIGHT_MIN_M = 6.0
    CORNER_TURN_GAIN = {turn_gain}
    CORNER_TURN_LIMIT_RAD_S = .65
    COMMAND_HOLD_S = .5
""")
needle = "    def _drive_segment(self, timings, move, kind, target, speed, timeout):\n"
addition = '''    def _stamp_command(self, phase, category, now):
        previous, since = self._last_segment_command
        if previous is not None:
            phase[previous] += min(now - since, self.COMMAND_HOLD_S)
        self._last_segment_command = (category, now)

    def cmd_vel(self, vx=0., vy=0., wz=0.):
        phase = getattr(self, "_motion_phase", None)
        if phase is not None:
            category = None
            if vx or vy:
                category = "translation_command_s"
            elif wz:
                category = "turn_command_s"
                if phase["kind"] != "entry":
                    wz = math.copysign(min(abs(wz) * self.CORNER_TURN_GAIN,
                                           self.CORNER_TURN_LIMIT_RAD_S), wz)
            self._stamp_command(phase, category, time.monotonic())
        return super().cmd_vel(vx, vy, wz)

'''
assert s.count(needle) == 1
s = s.replace(needle, addition + needle)
old = '''        timings.append(phase)
        try:
            phase["reached"] = move(*target, tolerance=.12, timeout=timeout, speed=speed)
            return phase["reached"]
        finally:
            sim_finished = self._sim_seconds()
'''
new = '''        timings.append(phase)
        phase.update(turn_command_s=0., translation_command_s=0.)
        self._last_segment_command = (None, started)
        self._motion_phase = phase
        try:
            phase["reached"] = move(*target, tolerance=.12, timeout=timeout, speed=speed)
            return phase["reached"]
        finally:
            self._stamp_command(phase, None, time.monotonic())
            self._motion_phase = None
            for category in ("turn_command_s", "translation_command_s"):
                phase[category] = round(phase[category], 3)
            sim_finished = self._sim_seconds()
'''
assert s.count(old) == 1
s = s.replace(old, new)
needle = '                speed = self.STRAIGHT_SPEED if kind == "strip" else self.CONNECTOR_SPEED\n'
extra = '''                if kind == "strip" and abs(last_target[0] - previous[0]) >= self.LONG_STRAIGHT_MIN_M:
                    speed = self.LONG_STRAIGHT_SPEED
'''
assert s.count(needle) == 1
s = s.replace(needle, needle + extra)
compile(s, str(p), "exec")
p.write_text(s)
