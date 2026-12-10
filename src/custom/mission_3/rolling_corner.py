"""Rounded local transitions on Mission 3's published walking route."""

import math

from custom.navigation import translation_command, wrap


def dot(x, y, direction):
    return x * direction[0] + y * direction[1]


def unit(start, end):
    length = math.dist(start, end)
    return ((end[0] - start[0]) / length, (end[1] - start[1]) / length)


class RollingCorner:
    """Follow a line, a tangent quarter circle and a short outgoing line."""

    RADIUS = .32
    CORNER_SPEED = .20
    MAX_CROSS_TRACK = .23
    SWEEP = math.pi / 2.

    def __init__(self, start, vertex, following):
        self.vertex = vertex
        self.incoming = unit(start, vertex)
        self.outgoing = unit(vertex, following)
        ax, ay = self.incoming
        bx, by = self.outgoing
        if abs(dot(ax, ay, self.outgoing)) > 1e-6:
            raise ValueError("M3 rounded corner requires perpendicular route legs")
        self.turn = ax * by - ay * bx
        self.in_heading = math.atan2(ay, ax)
        self.out_heading = math.atan2(by, bx)
        self.tangent = vertex[0] - self.RADIUS * ax, vertex[1] - self.RADIUS * ay
        self.line_end = math.dist(start, vertex) - self.RADIUS
        self.arc_end = self.line_end + self.SWEEP * self.RADIUS

    def point(self, progress):
        radius = self.RADIUS
        if progress <= self.line_end:
            u, v = progress - self.line_end, 0.
        elif progress >= self.arc_end:
            u, v = radius, radius + progress - self.arc_end
        else:
            angle = (progress - self.line_end) / radius
            u, v = radius * math.sin(angle), radius * (1. - math.cos(angle))
        ax, ay = self.incoming
        bx, by = self.outgoing
        return self.tangent[0] + ax * u + bx * v, self.tangent[1] + ay * u + by * v

    def progress(self, x, y):
        dx, dy = x - self.tangent[0], y - self.tangent[1]
        u, v = dot(dx, dy, self.incoming), dot(dx, dy, self.outgoing)
        if u <= 0.:
            return self.line_end + u
        if v >= self.RADIUS:
            return self.arc_end + v - self.RADIUS
        return self.line_end + self.RADIUS * math.atan2(u, self.RADIUS - v)

    def command(self, x, y, yaw, nominal_speed):
        along = self.progress(x, y)
        nearest = self.point(along)
        cross_track = math.dist(nearest, (x, y))
        if cross_track > self.MAX_CROSS_TRACK or along < -.35 or along > self.arc_end + .48:
            return along, "outside rolling corridor", None
        if along >= self.arc_end + .09 and abs(wrap(yaw - self.out_heading)) < .24:
            return along, "complete", None
        ahead = self.line_end - along
        speed = min(nominal_speed, self.CORNER_SPEED + max(0., ahead - .1) * .55)
        on_arc = self.line_end <= along < self.arc_end
        follow_line = ahead > .48
        target = self.vertex if follow_line else self.point(along + .27)
        dx, dy = target[0] - x, target[1] - y
        heading = wrap(math.atan2(dy, dx) - yaw)
        if follow_line and abs(heading) > .55:
            return along, "approach", (0., 0., max(-.5, min(.5, 1.2 * heading)))
        vx, vy = translation_command(dx, dy, yaw, speed)
        yaw_rate = 1.45 * heading + (.32 * self.turn if on_arc else 0.)
        if follow_line:
            yaw_rate = max(-.35, min(.35, .8 * heading))
        return along, "arc" if on_arc else "approach", (
            vx, vy, max(-.68, min(.68, yaw_rate)),
        )
