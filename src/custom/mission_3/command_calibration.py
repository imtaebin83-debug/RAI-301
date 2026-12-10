"""Bounded M3 command calibration over the unchanged provided gait."""
import math


BASE_PROFILE = {
    "positive_turn": [1.35, .65, 0.],
    "negative_turn": [1.35, .65, 0.],
    "restart": [1., 0., .40],
}
M3_PROFILE = {
    "positive_turn": [
        1.7,
        0.7,
        0.14
    ],
    "negative_turn": [
        1.85,
        0.7,
        0.14
    ],
    "restart": [
        1.25,
        1.35,
        0.5
    ]
}


class MotionCalibration:
    def __init__(self, profile=None):
        self.profile = M3_PROFILE if profile is None else profile
        self.reset_segment()

    def reset_segment(self):
        self._restart_until = None

    def apply(self, kind, speed, now, vx, vy, wz):
        if kind == "entry":
            return vx, vy, wz
        if not vx and not vy and wz:
            key = "positive_turn" if wz > 0. else "negative_turn"
            gain, cap, floor = self.profile[key]
            return vx, vy, math.copysign(min(max(abs(wz) * gain, floor), cap), wz)
        if (kind in ("strip", "exit") and speed >= .40 and vx >= .28
                and abs(vy) <= .09 and abs(wz) <= .18):
            gain, duration, cap = self.profile["restart"]
            if self._restart_until is None:
                self._restart_until = now + duration
            if now < self._restart_until:
                vx = min(vx * gain, cap)
        return vx, vy, wz
