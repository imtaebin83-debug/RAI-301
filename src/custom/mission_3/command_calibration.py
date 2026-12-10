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

    def apply(self, kind, speed, now, vx, vy, wz, *, restart=True):
        if kind == "entry":
            return vx, vy, wz
        if not vx and not vy and wz:
            key = "positive_turn" if wz > 0. else "negative_turn"
            gain, cap, floor = self.profile[key]
            return vx, vy, math.copysign(min(max(abs(wz) * gain, floor), cap), wz)
        if (restart and kind in ("strip", "exit") and speed >= .40 and vx >= .28
                and abs(vy) <= .09 and abs(wz) <= .18):
            gain, duration, cap = self.profile["restart"]
            if self._restart_until is None:
                self._restart_until = now + duration
            if now < self._restart_until:
                vx = min(vx * gain, cap)
        return vx, vy, wz


def aligned_straight_vx(vx, vy, wz, *, along, length, lateral, yaw_error, base, cap, adaptive=False):
    """Raise the aligned command immediately, then taper before the next stop."""
    if (not .38 <= vx <= base or abs(vy) > .06 or abs(wz) > .12
            or abs(lateral) > .12 or abs(yaw_error) > .11 or along < -.12):
        return vx
    brake_end, ramp = 1.10, .55
    if adaptive:
        # Centered approaches brake closer to the turn. As lateral or heading
        # error grows, return smoothly to the previously validated envelope.
        risk = min(1., max(0., (abs(lateral) - .025) / .075, (abs(yaw_error) - .03) / .07))
        brake_end = .78 + .32 * risk
        ramp = .32 + .23 * risk
    fraction = min(1., max(0., (length - along - brake_end) / ramp))
    return min(cap, vx + (cap - base) * fraction)
