"""Public approach geometry for the M3 entrance."""

import math


CONE_DOOR_X = 15.5
CONE_DOOR_Y = 21.0


def entry_mode(x, y):
    if abs(x - CONE_DOOR_X) <= .22 and 22.0 <= y <= 24.4:
        return "cone_door"
    if 13.8 <= x <= 17.25 and .6 <= y <= 20.55:
        return "direct_corridor"
    return "public_door_fallback"


def limit_entry_velocity(vx, vy, wz, *, xy, goal, crossing_cone_door, base, cap):
    """Use the runner cap on clear, aligned approaches and taper at doors."""
    speed = math.hypot(vx, vy)
    if speed == 0.:
        return vx, vy
    if xy is None:
        limit = base
    else:
        if crossing_cone_door:
            distance = abs(xy[1] - CONE_DOOR_Y)
            fraction = min(1., max(0., (distance - .38) / .42))
            limit = .43 + (cap - .43) * fraction
        else:
            distance = math.dist(xy, goal)
            fraction = min(1., max(0., (distance - .44) / .62))
            limit = base + (cap - base) * fraction
        if abs(wz) > .30 or abs(vy) > .14:
            limit = min(limit, .42)
    scale = min(1., limit / speed)
    return vx * scale, vy * scale
