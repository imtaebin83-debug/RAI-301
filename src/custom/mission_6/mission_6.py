#!/usr/bin/env python3
"""Mission 6: find the soccer ball with RGB-D and dribble it into the goal.

The head camera cannot see the floor within ~1.9 m of the pelvis, so the
controller never relies on seeing the ball while touching it. Each cycle:
observe the ball from a stand-off point behind it (on the goal line of
action), re-centre, walk straight through the ball toward the goal, stop and
re-observe. Only the published pitch/goal geometry and live sensor
observations are used; the referee alone decides success.
"""

from __future__ import annotations

import os
import sys
import math
import time
from pathlib import Path
import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.sensor_mission import Mission
from mission_api import MissionResult, run_standalone  # noqa: E402
from custom.navigation import Navigator, wrap  # noqa: E402
from custom.vision import BALL_RADIUS, PITCH_XY  # noqa: E402
from custom.mission_6.sync_rgbd import SoccerRGBD as RGBD, body_xy  # noqa: E402
from custom.mission_6 import kick as kick_policy  # noqa: E402
from custom.mission_6 import keeper as keeper_timing  # noqa: E402

# Public pitch geometry (README coordinate table).
GOAL_CENTRE = np.array([9.25, 1.4])
GOAL_LINE_Y = 2.13
SHOT_TARGET_Y = 1.55
GOAL_GATE = 2.7            # m around the goal centre: covers the whole scoring box
KICK_MARGIN = .5           # m inside each post for an accepted kick line
POST_X = (6.82, 11.68)
ENTRY = (12.0, 9.1)
EAST_VIEW = (12.2, 4.2)
ROBOT_X = (6.15, 12.35)     # pelvis >= 0.65 m from the side walls (contact tilts the head camera)
ROBOT_Y_MAX = 9.8           # >= 0.7 m from the north wall
NORTH_SIDE_STAND_Y = 10.16  # >= 0.34 m clearance, for a sideways escape only
# 12/4 hidden rule (README): a goalkeeper sweeps the goal mouth once per 3 s,
# collision box x 6.70-11.81 (centre 7.05-11.46 +-0.35), y 2.25-2.94. It moves
# up to ~4.6 m/s and is not pushed back: 12/14 g1 dev-south-east, a finishing
# push walked the pelvis to (10.2, 3.1), the keeper hit the ball and then the
# robot, which fell (respawn, +30 s). The pelvis never goes south of
# KEEPER_CLEAR_Y: box edge + ~0.3 m body half width + ~0.15 m pose error.
KEEPER_X = (6.70, 11.81)
KEEPER_Y = (2.25, 2.94)
KEEPER_CLEAR_Y = 3.40
MOUTH_KICK_Y = 4.0       # ball y below which kick_plan tries aims across the mouth
KEEPER_KICK_Y = 3.20     # a kick may start from a pelvis this close (box edge y 2.94): a ball
                         # resting at y 3.05-3.5 in front of the goal is kicked, timed to the
                         # keeper, instead of pushed slowly into its sweep (12/15: most FAILs
                         # were such pushes knocked into the corner beside the goal)
KEEPER_STOP_LEAD = 0.    # extra stop margin for mouth pushes. Pushes stopping at estimate
                          # y 3.39 end with the pelvis at ~3.10 (gait momentum), which still
                          # touches a ball resting at y 3.0-3.3 in front of the goal. With
                          # .35 (12/15 k1/k2) such a ball could never be reached: 4 of 12 runs
                          # repeated the same push until the 540 s budget. Keep 0.
ROBOT_Y_FIELD = KEEPER_CLEAR_Y   # was 2.55 (and 1.75 in the mouth) before the keeper
# --- Camera geometry (head camera pitch 15 deg in robot.yaml) -------------
VIEW_RANGE = 2.3            # preferred stand-off: whole ball in view
MIN_VIEW = 1.6              # nearest stand-off (near walls)
MIN_RUNUP = 1.2             # nearest goal-ward blind kick start (ball near the north wall)
BLIND_STANDOFF = 2.0        # closer than this the ball is below the image even while stepping
FINISH_RANGE = 3.0          # ball this close to the goal line: dribble all the way
BUDGET = 540.  # 420 s timed out three dev runs with the ball 0.0-2.0 m short of the line (11/29)

# --- GAIT-DEPENDENT: measured with the supplied walking policy -------------
# Re-measure all of these when robot.yaml walking.policy changes (team policy).
PUSH_THROUGH = 1.1          # walk this far past the observed ball centre
DRIBBLE_SEGMENT = 1.2       # walk this far past the ball centre, then re-observe
PUSH_SPEED = .5             # goal-ward kick: the ball rolls ~4 m, clear of the blind zone
NUDGE_SPEED = .25           # off-wall push: a full kick rolled the ball into a side wall
NUDGE_THROUGH = .6
TURN_RATE = .25             # rad/s cap for in-place turns (faster turns caused localizer reanchors)
TURN_MIN = .18              # rad/s: smaller in-place turn commands were ignored by the gait
CREEP_VX = -.05             # backward creep keeps the torso leaned forward (standing tilts the camera up)
STRAFE_MIN, STRAFE_MAX = .12, .2   # m/s: the gait barely responds to lateral commands below ~0.1
BACKUP_VX = -.16            # m/s backward walk (also the shared Navigator limit)
ALIGN_TOLERANCE = .08       # lateral ball offset accepted before a kick (ball radius 0.11 m)
TURN_ALIGN_MAX = .35        # m lateral offset absorbed by kicking along the line through the ball
STRAFE_GAIN = .6            # s*m/s per m of offset; 1.2 moved 1.6-1.9x the offset (12/2 dev-centre)
GOAL_VIEW_Y = 3.7           # look into the net from ~2.5 m (3.4 before the keeper; goto tolerance .3)
GOAL_FAR_VIEW_Y = 6.8       # first look from ~5-6 m: 12/12 in-goal ball seen 3/3 at 5.7-8.8 m,
                            # ~1/8 at 2.6-4.4 m (standing camera misses the near floor)
STUCK_CYCLES = 2            # cycles on the same estimate without a push before rejecting it
BACK_LOOK = 3.2             # m backed along the push line while looking for the ball. 2.0 m
                            # failed 21/35: truth put a ball that stopped behind the pelvis
                            # 0.35-0.75 m back from the push end (12/16-17 runs), so 2 m left
                            # it 1.3-1.65 m ahead, below the image (seen from ~1.5 m), and
                            # the in-place sweeps from there took ~110 s (goal-side-west v1/v3/g2,
                            # dev-south-east f3)
KICK_BACK_LOOK = 2.0        # after a kick (validated 12/16 g/h batches)
GOAL_LOOK_CORNERS = ((POST_X[1] - .35, 1.0), (POST_X[0] + .35, 1.0))   # east first
FIELD_LOOK_GATE = 2.5           # m around the pre-push ball for a ball left short of the goal
GOAL_LOOK_MIN_OFFSET = math.radians(25.)
LOCALIZER_RESPAWN_GUARD_TOPIC = '/custom/localizer_respawn_guard'   # = localization.RESPAWN_GUARD_TOPIC   # half the +-30 deg detection span, with overlap
STRAFE_PULSE_MIN = .3       # s; a 0.5 s minimum moved ~0.4 m for a 0.08 m error (11/27 chain run)

# --- Public respawn (README 4장) --------------------------------------------
# Learned kick (kick.py). The ball rolls 8-30 m, so one kick from up to
# KICK_RANGE replaces several dribble cycles; it heads ~60 deg left of the
# pelvis heading, so the robot lines up rotated by that much.
KICK_X = .33                # m: stop with the ball this far ahead of the pelvis
KICK_RANGE = 6.5            # m from the shot target: farther, +-10 deg misses the mouth
KICK_MAX = 4                # kicks per run; then dribble only. 2 before the keeper: past
                            # goal crossings (74, no keeper) replayed against it give ~30 %
                            # blocked for kicks but ~all for pushed (slow) balls.
# Wall balls: the dribble stand-off is in the camera blind zone, and blind
# wall pushes cost 100-300 s (12/13 q1: dev-default 439 s, dev-north-west
# 540 s FAIL after the ball was pushed to (7.5, 9.0)). From the north-wall
# spawns the goal is 6.6-7.1 m away, just past KICK_RANGE, and a kick that
# misses still clears the ball from the wall.
KICK_RANGE_WALL = 7.2         # the east-leaning target from (7.5, 8.3) is 7.1 m away
KICK_WALL_STANDOFFS = (VIEW_RANGE, 2.1, BLIND_STANDOFF)   # align ran at 2.1-2.3 m
KICK_WALL_TARGET_X = (POST_X[0] + .65, POST_X[1] - .65)   # targets tried, nearest PREFER_X first
# 12/14 w1 dev-north-west: aimed at the centre (-73 deg), the kick turned 23 deg
# clockwise past the west post into the dead corner behind the line (FAIL).
# Kicks from north starts mostly turn clockwise (12 kicks: median -6, two of
# -23/-24 deg), so wall kicks lean to the east half: from (7.5, 8.3) the 2.0 m
# stand-off allows -71 deg, inside -95..-57 deg between the posts.
KICK_WALL_PREFER_X = GOAL_CENTRE[0] + .55
# Side-wall balls (12/14 t3 dev-default FAIL): a kick turned 25 deg
# counter-clockwise and the ball stopped 0.4 m from the east wall at
# (12.60, 3.88). Every dribble stand-off needs the pelvis beyond ROBOT_X, so
# each push stopped at once (12 identical cycles, 400 s). The kick heads ~60
# deg left of the pelvis, so from the east wall no goal-ward kick exists (a
# west-wall ball still gets one). The ball is pushed north along the wall,
# away from the dead corner beside the goal, with the 0.34 m clearance
# already used at the north wall. Tried and dropped (12/14, wall-east-*):
# a clearing kick to the north-west left the ball against the north wall
# (3/3), and a bank kick into the east wall did not rebound (2/2).
SIDE_ESCAPE_X = (ROBOT_X[0] - .31, ROBOT_X[1] + .31)   # stand-off: 0.34 m from the side walls
SIDE_PUSH_X = (ROBOT_X[0] - .37, ROBOT_X[1] + .37)     # push stop: 0.28 m (12/14 x1: a stand 2 cm
                                                       # inside the stop ended every push at once)
SIDE_ESCAPE_MIN_Y = 1.25    # beside the goal (between the side net, x 6.76 / 11.74, and the side
                            # wall) the robot may go this far south. Was 2.25: a keeper-swatted
                            # ball at (12.75-12.8, 2.5-2.9) then had no run-up behind it (12/15
                            # n1/n2: all 4 FAILs). The keeper box never goes below y 2.25.
SIDE_DESCENT_X = ((ROBOT_X[0] + SIDE_ESCAPE_X[0]) / 2,    # walk down beside the goal this close to
                  (ROBOT_X[1] + SIDE_ESCAPE_X[1]) / 2)    # the wall: 12/15 k1 drifted to x 12.0 at
                                                          # y 2.5, inside the keeper's sweep
SIDE_RUNUP = 1.3            # m south of the ball before the push north
# East-wall balls: the robot can only stand west of a ball against the east
# wall, so no push moves it west (12/14-15: pushes slid it 0.1-0.6 m north
# along the wall per cycle; wall-east stress 1/12 PASS) and no kick reaches
# the goal (the kick heads ~60 deg left of the pelvis: from the wall only
# -15..135 deg). A clearing kick to the north-west puts it back in the field
# (fast kicks reach the north wall, which _escape_north_wall handles).
CLEAR_KICK_HEADING = math.radians(120.)
CLEAR_KICK_Y = (2.0, 8.0)        # ball y: room for the approach from the south
CLEAR_KICK_MAX_X = SIDE_PUSH_X[1] - .02    # kick spot at least 0.30 m from the wall
CLEAR_KICK_PRE = .60             # m south of the kick spot, walked in diagonally (low beside
                                 # the goal the localizer dropped out: 12/15 u1/u2 y 1.5-2.1)
CLEAR_KICKS_MAX = 3
CLEAR_KICK_BALL_MAX_X = 12.72    # ball touching the wall (x ~12.8): the kicking foot cannot get
                                 # past it (12/15 e1/e2: 2 misses, 1 nudge, then a fall at the wall);
                                 # balls at x 12.59-12.65 were all kicked back into the field
KICK_BOX = ((.22, .45), (-.22, .22))   # accepted pelvis-frame ball offset at the kick
KICK_STOP_LEAD = .11        # m: lead for the external sensor gait's braking distance
STANCE_GATE = False         # Off: 12/18, all logged kicks (147 old vs 89 gated) gave the same weak
                            # share (48 vs 49 %) and strong kicks no tighter (8.5 vs 11.0 deg std),
                            # while gated dev runs passed later (median ~120 vs 75 s).
STANCE_WINDOW = 0.          # m before the stop point from which the stop waits for the gait,
STANCE_OVERSHOOT = .075     # and at most this far past it (one 0.6 s gait cycle at 0.12 m/s is
                            # ~7 cm). The window sits late: closer balls kick harder. Gated dev
                            # runs 12/17-18 (53 kicks): peak ball speed < 4.5 m/s in 35 % from
                            # 0.27-0.29 m ahead, ~48 % from 0.29-0.33 m, 72 % from >= 0.33 m;
                            # .02/.055 left the ball ~0.30 m ahead.
STANCE_RISE = .40           # The kick policy was trained from the default stance only; after a
STANCE_MAX = .08            # walk the feet stay where they stopped. Official-world MuJoCo with
                            # the official walking policy (80 stops at 0.12 m/s): stopping while
                            # the left foot swings forward (stagger rising >= 0.40 m/s, below
                            # 0.08 m) left it ahead in 12/12 and the kick went 35 +- 2.5 deg vs
                            # 44.7 +- 9.2 deg for any stop. Real dev runs 12/17: s6/s7 18/18 kicks
                            # started left foot ahead (0.055-0.067 m); direction minus the
                            # heading_offset prediction 21.6 -> 11.5 deg std (6.8 below 0.33 m).
KICK_ALIGN = .05            # m lateral camera offset accepted before the blind approach
KICK_ALIGN_LAST = .15       # accepted from KICK_ALIGN_LATE_ATTEMPT on (trained box is +-0.22 m);
                            # _approach_blind shifts sideways by the remaining offset
KICK_ALIGN_LATE_ATTEMPT = 2  # in-place strafing at ~2 m oscillated: 58/261 cycles used all
                             # 5 attempts, 7 failed (e.g. -0.07,+0.07,+0.08,-0.18); 12/15
NO_KICK = object()          # _kick_cycle: conditions not met, dribble instead
KICK_SIDE_LOOK = .7         # rad: after a kick, also look this far either side of the goal
KICK_DEEP_Y = GOAL_LINE_Y - .35   # an estimate this far past the line counts as scored
# Official-sim kicks vs kick.heading_offset (12/12, 34 single-kick runs): mostly
# 5-27 deg clockwise from centre/north starts, but dev-south-west scattered
# -19..+38 deg; a global bias correction sent a 12/12 south-west kick past
# the east post. The aim stays on heading_offset; the looks cover the spread.
KICK_LOOK_LEFT = .6         # rad: after a kick, look this far counter-clockwise of the predicted line
KICK_LOOK_RIGHT = .45       # ... and this far clockwise
KICK_LOOK_RANGE = 4.        # m along those lines from the kick spot (35/40 trials rolled >= 3 m)
KICK_REACH = 6.             # m: predicted roll used to place the first look

RESPAWN_RESTARTS = 2        # README: the whole run allows two respawns; a third ends it anyway
RESPAWN_EXTENSION = 150.    # walk back from (16, 11) and search again
# Deliberate respawn: a public respawn draws a new ball placement (README 4장), so a ball the
# robot cannot recover is traded for +30 s and a fresh start. 12/16 f1: both FAILs spent
# ~450 s (540 s budget) on a keeper-swatted ball against the east wall. No per-mission time
# limit exists (README); restarting from (16, 11) took 50-140 s in dev runs.
GIVE_UP_WAIT_S = 12.        # after the collapse: fall rule needs 5 s down, then the respawn
GIVE_UP_REPEATS = 2         # rejections of the same spot before giving up elsewhere
GIVE_UP_SAME_M = .6
RESPAWN_RELOCALIZE = 20.    # wait for the localizer to re-anchor on a fresh scan
RESPAWN_POSE = (16., 11.)   # README: public respawn point, 0 deg


GOAL_CORNERS = ((12.75, 2.5), (5.75, 2.5))   # where deflected kicks stop beside the goal
CORNER_LOOK_RANGE = (1.5, 5.)


def corner_looks(viewpoint):
    """Headings from a goal-side search vantage to the corners beside the goal.

    The vantage sweep is centred on the pitch (+-77 deg), so it never looks
    at these corners. 12/16: kicks deflected by the keeper or a post stopped
    at (12.8, 2.3-2.7) in 3 runs; from (12.2, 4.2) the robot looked north,
    west and east but never south, and timed out at 540 s (mouth-east-g2).
    """
    here = np.asarray(viewpoint, dtype=float)
    looks = []
    for corner in GOAL_CORNERS:
        offset = np.asarray(corner) - here
        if CORNER_LOOK_RANGE[0] <= np.hypot(*offset) <= CORNER_LOOK_RANGE[1]:
            looks.append(math.atan2(offset[1], offset[0]))
    return looks


class RespawnRestart(RuntimeError):
    """A public /g1/respawned notification: G1 is back at (16, 11) and the
    ball has been placed again, so every ball observation is invalid."""


# The referee scores the ball centre between the inner post faces
# (README).  The margin only covers the 1-3 cm estimate error: a full
# ball radius made a ball resting at x 11.59 in the net corner look
# "not scored" and the run wasted 370 s trying to play it.
IN_GOAL_X_MARGIN = .05


CORNER_FLAGS = ((5.78, .28), (12.72, .28), (5.78, 10.45), (12.72, 10.45))
FLAG_PHANTOM_M = .8         # never give up on an estimate this close to a corner flag


def near_corner_flag(ball) -> bool:
    """Flag bases look like a ball (12/11 dev-south-east: (5.86, 10.20) for 17
    cycles; 12/16 r4: (5.97, 0.70) while the ball was in the goal, and the
    deliberate respawn that followed re-placed the scored ball)."""
    return any(math.hypot(ball[0]-fx, ball[1]-fy) < FLAG_PHANTOM_M for fx, fy in CORNER_FLAGS)


WEST_WALL_BALL_MARGIN = .06  # 12/16 wall-west-low-g2: ball at x 5.835 (est. 5.83), just
                            # inside the old 5.83 bound: two kicks missed, the third fell
WALL_BALL_X = (PITCH_XY[0] + (PITCH_XY[1] - CLEAR_KICK_BALL_MAX_X) + WEST_WALL_BALL_MARGIN,
               CLEAR_KICK_BALL_MAX_X)
                            # (5.89, 12.72): within 0.18 / 0.12 m of the west / east wall (ball radius 0.11)


def unrecoverable(ball) -> bool:
    """Ball no push or kick has ever freed: touching a side wall in front of
    the goal line. East (12/14-16): pushes slid it along the wall, clearing
    kicks missed and fell. West (12/16 w1-w3 goal-side-west 0/3, f2
    dev-south-east): every escape push stopped at the x limit at once; a ball
    slid north still hugged the wall and its kick went wide. Balls 0.35 m off
    a wall are still freed (wall-west-low/-mid 4/4). Balls behind the goal
    line are only given up after repeated rejections: a missed detection of
    a scored ball must not trigger a respawn."""
    return (ball[0] > WALL_BALL_X[1] or ball[0] < WALL_BALL_X[0]) and ball[1] > GOAL_LINE_Y


def in_goal(xy) -> bool:
    return (POST_X[0]+IN_GOAL_X_MARGIN < xy[0] < POST_X[1]-IN_GOAL_X_MARGIN
            and .66 < xy[1] < GOAL_LINE_Y-BALL_RADIUS-.06)


def kick_enters_goal(ball, direction, margin=KICK_MARGIN, target_y=GOAL_LINE_Y) -> bool:
    """A kick line from the ball crosses the goal line inside the posts."""
    if direction[1] > -.2:
        return False
    t = (target_y-ball[1])/direction[1]
    x = ball[0]+t*direction[0]
    return t >= 0 and POST_X[0]+margin < x < POST_X[1]-margin


def later_shot_enters_goal(ball, direction):
    at_entry = (POST_X[0] + KICK_MARGIN < ball[0] < POST_X[1] - KICK_MARGIN
                if ball[1] < GOAL_LINE_Y else kick_enters_goal(ball, direction))
    return at_entry and kick_enters_goal(ball, direction, target_y=SHOT_TARGET_Y)


def on_post(xy) -> bool:
    """A ball centre here would overlap a goal post: a false detection
    (12/12 p1 dev-centre: (6.73, 2.13) chased for 7 min while the real ball
    sat in the goal)."""
    return any(abs(xy[0] - px) < .10 for px in POST_X) and abs(xy[1] - GOAL_LINE_Y) < .15


def kick_landing(origin, heading, reach=KICK_REACH):
    """Follow the predicted kick line from the kick spot: (point, True) where it
    enters the goal, else (last point inside the pitch within ``reach``, False)."""
    origin = np.asarray(origin, dtype=float)
    d = np.array([math.cos(heading), math.sin(heading)])
    last = origin
    for s in np.arange(.1, reach + 1e-9, .1):
        p = origin + s*d
        if in_goal(p):
            return p, True
        inside = (PITCH_XY[0] + BALL_RADIUS < p[0] < PITCH_XY[1] - BALL_RADIUS
                  and p[1] < PITCH_XY[3] - BALL_RADIUS
                  and (p[1] > GOAL_LINE_Y or POST_X[0] < p[0] < POST_X[1]))
        if not inside:
            break
        last = p
    return last, False


def kick_plan(ball, wall=False):
    """(aim, pelvis yaw, stand-off) for a kick, or None.

    Normally only the goal centre within KICK_RANGE. For a wall ball also
    off-centre targets (nearest KICK_WALL_PREFER_X first), shorter stand-offs and
    up to KICK_RANGE_WALL."""
    ball = np.asarray(ball, dtype=float)
    offset = kick_policy.heading_offset(KICK_X, 0.)
    if wall:
        xs = sorted(np.linspace(*KICK_WALL_TARGET_X, 33), key=lambda v: abs(v - KICK_WALL_PREFER_X))
        reach, standoffs = KICK_RANGE_WALL, KICK_WALL_STANDOFFS
    elif ball[1] < MOUTH_KICK_Y:
        # In front of the goal the centre aim often needs a pelvis inside the
        # keeper's reach; any point well inside the posts will do.
        xs = sorted(np.linspace(POST_X[0] + .6, POST_X[1] - .6, 25), key=lambda v: abs(v - GOAL_CENTRE[0]))
        reach, standoffs = KICK_RANGE, (VIEW_RANGE, 2.1)
    else:
        xs, reach, standoffs = [GOAL_CENTRE[0]], KICK_RANGE, (VIEW_RANGE,)
    for x in xs:
        target = np.array([x, SHOT_TARGET_Y])
        if float(np.linalg.norm(target - ball)) > reach:
            continue
        aim = unit(target - ball)
        yaw = math.atan2(aim[1], aim[0]) - offset
        facing = np.array([math.cos(yaw), math.sin(yaw)])
        spot = ball - facing*KICK_X
        if in_keeper_x(spot[0]) and spot[1] < KEEPER_KICK_Y:
            continue        # the pelvis would kick from inside the keeper's reach
        for distance in standoffs:
            stand = ball - facing*distance
            if np.allclose(clamp_robot(stand), stand, atol=1e-6):
                return aim, yaw, stand
    return None


def in_keeper_x(x) -> bool:
    """Pelvis x within the goalkeeper's sweep (plus a body margin)."""
    return KEEPER_X[0] - .45 < x < KEEPER_X[1] + .45


def near_keeper(p) -> bool:
    """Pelvis at ``p`` within reach of the goalkeeper's sweep."""
    return in_keeper_x(p[0]) and p[1] < KEEPER_CLEAR_Y


KEEPER_SAFE_Y = KEEPER_CLEAR_Y + .25   # detour height when a walk would cross the keeper's reach


def keeper_route(start, target):
    """Waypoints ending at ``target`` that keep the pelvis out of the
    keeper's reach. A straight walk that would cross it (12/15 h2: three
    falls walking from the goal mouth to a ball beside a post) goes up to
    KEEPER_SAFE_Y, across, and down outside the sweep instead."""
    start = np.asarray(start[:2], float)
    target = np.asarray(target[:2], float)
    if not any(near_keeper(start + (target - start)*t) for t in np.linspace(0., 1., 41)):
        return [tuple(target)]
    route = []
    if start[1] < KEEPER_SAFE_Y:
        route.append((float(start[0]), KEEPER_SAFE_Y))
    if target[1] < KEEPER_SAFE_Y:
        route.append((float(target[0]), KEEPER_SAFE_Y))
    route.append(tuple(target))
    kept, last = [], start
    for point in route:
        if np.linalg.norm(np.asarray(point) - last) > .15 or point is route[-1]:
            kept.append(point)
            last = np.asarray(point)
    return kept


def side_wall_ball(ball) -> bool:
    """Too close to a side wall for any dribble stand-off inside ROBOT_X."""
    return ((ball[0] > ROBOT_X[1] - .05 or ball[0] < ROBOT_X[0] + .05)
            and ball[1] > GOAL_LINE_Y and not in_goal(ball))


BESIDE_GOAL_X = (KEEPER_X[0] - .15, KEEPER_X[1] + .15)   # the keeper box never touches the ball
BESIDE_GOAL_MAX_Y = 5.0      # from here down, _plan's only stand-offs (pelvis x <= ROBOT_X[1])
                             # push the ball south into the dead spot beside the goal (12/16 z4/z5:
                             # escaped to (12.07-12.24, 3.66), then nudged back at -83..-96 deg)
BESIDE_GOAL_SLANT = .35      # escape push: m towards the field centre per m north, so the ball
                             # lands where a goal kick spot exists (kick spots need pelvis
                             # x <= ROBOT_X[1]; a ball at x >= ~12.0 has none)
BESIDE_GOAL_CONTACT = .10    # escape push line this far wall-side of the ball centre: through the
                             # centre the ball went east as often as west (12/16 z6: to the wall)
BESIDE_GOAL_SETTLE_S = 3.   # after that push: the ball rolled 4.4 m for 3 s and was located
                             # mid-roll, 1.3 m short; the walk to the next stand-off then knocked
                             # it against the east wall (12/16 z2). At NUDGE_SPEED it moved only
                             # 0.5-1.7 m (z3-z5), so the push speed stays 0.36 m/s


def beside_goal_ball(ball) -> bool:
    """Resting in front of the goal line beside the goal: out of the keeper's
    reach, below the pelvis limit KEEPER_CLEAR_Y, and with no kick spot.
    12/16 ev1 eval-0: (12.13, 3.08), every push stopped at y 3.37 short of it.
    Up to BESIDE_GOAL_MAX_Y the escape repeats until the ball is clear."""
    return ((ball[0] > BESIDE_GOAL_X[1] or ball[0] < BESIDE_GOAL_X[0])
            and GOAL_LINE_Y < ball[1] < BESIDE_GOAL_MAX_Y and not side_wall_ball(ball))


def unit(v):
    n = float(np.linalg.norm(v))
    return v/n if n > 1e-6 else np.array([0., -1.])


def clamp_robot(p):
    return np.array([float(np.clip(p[0], *ROBOT_X)), float(np.clip(p[1], ROBOT_Y_FIELD, ROBOT_Y_MAX))])


class Mission6(Mission):
    MISSION = 6

    def __init__(self) -> None:
        super().__init__()

    def _check_run(self):
        if self.respawn_count != self._run_respawn_count:
            self.stop()
            raise RespawnRestart('Public respawn invalidated ball observations; restart required')
        if time.monotonic() >= self.deadline:
            self.stop()
            raise TimeoutError('Soccer mission deadline reached')

    def _on_public_respawn(self, message):
        super()._on_public_respawn(message)
        self.stop()

    def cmd_vel(self, vx=0., vy=0., wz=0.):
        with self._sensor_cv:
            if vx or vy or wz:
                self._check_run()
            super().cmd_vel(vx, vy, wz)

    # ------------------------------------------------------------ locomotion
    def _pose(self, wait=4.):
        """Pose that tolerates short localizer publishing gaps (0.4-1.2 s were
        measured): stop and wait instead of aborting the manoeuvre."""
        self._check_run()
        try:
            return self.nav.pose()
        except RuntimeError as exc:
            if 'Stale localization' not in str(exc):
                raise
            self.stats['localization_waits'] += 1
            self.nav.stop()
            until = min(self.deadline, time.monotonic()+wait)
            while time.monotonic() < until:
                self._check_run()
                time.sleep(.1)
                self.nav.localizer.update()
                if not self.nav.localizer.stale:
                    return self.nav.pose()
            raise

    def _face(self, yaw, timeout=12.):
        """Slow in-place turn. Fast turns produced rejected LiDAR registrations
        ("sensor reanchor") in the shared localizer, losing up to ~1 m."""
        if not math.isfinite(yaw):
            raise ValueError('Nonfinite heading rejected')
        deadline = min(self.deadline, time.monotonic()+timeout)
        try:
            while time.monotonic() < deadline:
                err = wrap(yaw-self._pose()[2])
                if abs(err) < .04:
                    return True
                # The gait can ignore tiny in-place turns. A minimum command
                # reaches the camera alignment gate instead of timing out
                # with a persistent heading error before a blind contact.
                turn = math.copysign(max(TURN_MIN, min(TURN_RATE, abs(err))), err)
                self.cmd_vel(0., 0., turn)
                time.sleep(.05)
            return False
        finally:
            self.nav.stop()

    def _goto(self, x, y, tolerance=.2, timeout=40., speed=.38):
        """Use the tested shared vector controller, not the old clipping copy."""
        self._check_run()
        until = min(time.monotonic() + timeout, self.deadline)
        route = keeper_route(self._pose()[:2], (x, y))
        for wx, wy in route[:-1]:
            self.log(f'[mission 6] keeper detour via ({wx:.2f},{wy:.2f})')
            if not self.nav.goto(wx, wy, tolerance=.3, timeout=until-time.monotonic(), speed=speed):
                return False
        return self.nav.goto(x, y, tolerance=tolerance, timeout=until-time.monotonic(), speed=speed)

    def _enter_pitch(self):
        """Clear the east-room jamb facing west before routing to the pitch."""
        px, py, _ = self._pose()
        if px > 18.:
            door_y = min((17.5, 10.5, 3.59), key=lambda center: abs(center - py))
            self.log(f'[mission 6] aligning west to leave the room at y={door_y:.2f}')
            if not self.nav.goto(19.0, door_y, tolerance=.18, timeout=20., speed=.27):
                return False
            if not self._face(math.pi, timeout=15.):
                return False
            deadline = min(self.deadline, time.monotonic() + 26.)
            try:
                while time.monotonic() < deadline:
                    x, y, yaw = self._pose()
                    if x <= 16.8:
                        break
                    offset = door_y - y
                    turn = wrap(math.pi - yaw)
                    # Recentre across the public opening before advancing west.
                    # Separating the pivot from translation avoids drifting
                    # into the jamb when coming from the classroom delivery.
                    west = -.28 if abs(offset) < .16 and abs(turn) < .18 else 0.
                    north = max(-.18, min(.18, 1.2 * offset))
                    if abs(turn) > .24:
                        north = 0.
                    c, s = math.cos(yaw), math.sin(yaw)
                    self.cmd_vel(c * west + s * north, -s * west + c * north,
                                 max(-.22, min(.22, turn)))
                    time.sleep(.06)
                else:
                    return False
            finally:
                self.nav.stop()
        return self.nav.route_to(*ENTRY, timeout=120.)

    # ------------------------------------------------------------------ vision
    def _observe(self, seconds=3., prior=None, gate=None, min_frames=2, settle=.6, enough=4,
                 creep_vx=CREEP_VX, max_back=None):
        """Median of consistent ball detections over a bounded window.

        Frames taken while the body is still turning are skipped: the image
        and the latest pose estimate are not time-matched, so heading motion
        projects a distant ball to the wrong world position.

        The robot creeps backwards meanwhile: a G1 standing still straightens
        its torso and the camera's lowest image row moves from ~1.8 m to
        3-4.5 m ahead, hiding a ball at the 2.3 m stand-off distance. While
        stepping, the torso stays leaned forward.
        """
        heading = self._pose()[2]
        origin = np.array(self._pose()[:2])

        def creep():
            herr = wrap(heading-self._pose()[2])
            self.cmd_vel(creep_vx, 0., float(np.clip(1.0*herr, -.15, .15)))

        settle_until = min(self.deadline, time.monotonic()+settle)
        while time.monotonic() < settle_until:
            creep()
            time.sleep(.05)
        deadline = min(self.deadline, time.monotonic()+seconds)
        points, rel, frame_yaws, last_stamp = [], [], [], None
        rejected = getattr(self, '_rejected', ())
        self.last_observation_yaw = None
        previous_yaw = self._pose()[2]
        frames = raw = 0
        while time.monotonic() < deadline:
            if max_back is not None and np.linalg.norm(np.array(self._pose()[:2])-origin) >= max_back:
                break
            creep()
            det = self.sensor.ball(prior=prior, gate=gate)
            pose = self._pose()
            yaw = pose[2]
            steady = abs(wrap(yaw-previous_yaw)) < .05
            previous_yaw = yaw
            if self.sensor._stamp != last_stamp:
                frames += 1
                raw += det is not None
                ball_xy = (det.x, det.y) if det is not None else None
                frame_pose = self.sensor.observation_pose(pose)
                relative = body_xy(ball_xy, frame_pose) if ball_xy is not None else None
                if det is not None and any(np.hypot(det.x-r[0], det.y-r[1]) < .5 for r in rejected):
                    det = None
                if det is not None and on_post((det.x, det.y)):
                    det = None
                if det is not None and steady:
                    points.append(ball_xy)
                    rel.append(relative)
                    frame_yaws.append(frame_pose[2])
                self.sensor.frame_event(pose, ball_xy, relative, steady)
                last_stamp = self.sensor._stamp
                if len(points) >= enough:
                    break
            time.sleep(.05)
        self.nav.stop()
        if raw:
            self.log(f'[mission 6] observe: frames={frames} detections={raw} steady={len(points)}')
        if len(points) < min_frames:
            return None
        pts = np.asarray(points)
        centre = np.median(pts, axis=0)
        keep = np.linalg.norm(pts-centre, axis=1) < .25
        near = pts[keep]
        self.last_rel = np.median(np.asarray(rel)[keep], axis=0) if keep.any() else None
        if len(near) < min_frames:
            self.log(f'[mission 6] inconsistent ball frames n={len(pts)} spread={np.ptp(pts, axis=0).round(2).tolist()}')
            return None
        # Preserve the heading reference for the capture-relative bearing.
        yaws = np.asarray(frame_yaws)[keep]
        self.last_observation_yaw = math.atan2(float(np.sin(yaws).mean()), float(np.cos(yaws).mean()))
        self.stats['observed_frames'] += len(near)
        return np.median(near, axis=0)

    def _scan(self, headings, prior=None, gate=None):
        for yaw in headings:
            if self._expired():
                return None
            self._face(yaw, timeout=8.)
            ball = self._observe(3., prior, gate)
            if ball is not None:
                return ball
        return None

    def _scan_vantage(self, viewpoint):
        x, y = viewpoint
        self.log(f'[mission 6] search vantage ({x},{y})')
        if not self._goto(x, y, tolerance=.3, timeout=35.):
            return None
        centre = math.atan2(7.0-y, 9.25-x)
        return self._scan(corner_looks((x, y)) + [centre+o for o in (0., -.45, .45, -.9, .9, -1.35, 1.35)])

    def _acquire(self, from_entry=False):
        """Move to a second viewing angle early if the entry view is blind."""
        x, y, _ = self._pose()
        ball = self._observe(3.)           # look first without turning
        if ball is not None:
            return ball
        # Centre on the public random-ball area, then sweep in half-FOV steps.
        centre = math.atan2(7.0-y, 9.25-x)
        near_offsets = (0., -.45, .45)
        far_offsets = (-.9, .9, -1.35, 1.35, math.pi)
        vantages = (EAST_VIEW, (9.25, GOAL_VIEW_Y), (6.5, 4.2), (6.5, 9.4), (12.1, 9.4))
        if from_entry:
            ball = self._scan([centre+o for o in near_offsets])
            if ball is not None:
                return ball
            ball = self._scan_vantage(EAST_VIEW)
            if ball is not None:
                return ball
            if self._goto(x, y, tolerance=.3, timeout=25.):
                ball = self._scan([centre+o for o in far_offsets])
                if ball is not None:
                    return ball
            vantages = vantages[1:]
        else:
            ball = self._scan([centre+o for o in near_offsets + far_offsets])
            if ball is not None:
                return ball
        for viewpoint in vantages:
            if self._expired():
                return None
            ball = self._scan_vantage(viewpoint)
            if ball is not None:
                return ball
        return None

    # ---------------------------------------------------------------- planning
    def _plan(self, ball):
        """Push direction and stand-off point behind the ball.

        Every push rolls the ball ~4 m (low rolling friction), so the goal
        direction is kept whenever possible: near a wall the stand-off
        distance shrinks first (down to MIN_VIEW, where the top of the ball
        is still visible while stepping). Only then is the direction rotated,
        toward the pitch centre. Returns (direction, stand, toward_goal).
        """
        goal_dir = unit(GOAL_CENTRE-ball)
        if POST_X[0] + KICK_MARGIN < ball[0] < POST_X[1] - KICK_MARGIN and ball[1] < GOAL_LINE_Y + 1.:
            # On the goal line between the posts: push straight in. Aiming at
            # GOAL_CENTRE from (10.44, 1.98) gave a diagonal stand-off the
            # robot never reached, and 53 identical pushes until the budget
            # ran out 2 cm short of the scoring line (12/12 e1 dev-north-west).
            goal_dir = np.array([0., -1.])
        base = math.atan2(goal_dir[1], goal_dir[0])
        toward_centre = 1 if np.cross(goal_dir, np.array([9.25, 5.25])-ball) > 0 else -1
        for k in (0, toward_centre, -toward_centre, 2*toward_centre, -2*toward_centre,
                  3*toward_centre, -3*toward_centre, 4*toward_centre, -4*toward_centre):
            angle = base+math.radians(15*k)
            direction = np.array([math.cos(angle), math.sin(angle)])
            # Goal-ward kicks may start as close as MIN_RUNUP: a blind stand-off
            # is observed from a diagonal view point anyway (_wall_kick), and
            # rotated pushes rolled the ball ~4 m into a side wall.
            for distance in (VIEW_RANGE, 2.0, 1.8, MIN_VIEW) + ((1.4, MIN_RUNUP) if k == 0 else ()):
                stand = ball-direction*distance
                if np.allclose(clamp_robot(stand), stand, atol=1e-6):
                    return direction, stand, k == 0
        return goal_dir, clamp_robot(ball-goal_dir*VIEW_RANGE), True

    def _go_behind(self, ball, direction, stand, tolerance=.10, timeout=40.):
        """Walk to the stand-off point without crossing the ball."""
        x, y, _ = self._pose()
        me = np.array([x, y])
        ahead = float(np.dot(me-ball, direction))   # > 0: on the goal side of the ball
        lateral = abs(float(np.cross(direction, me-ball)))
        if ahead > 0 or (ahead > -.6 and lateral < 1.):
            side = np.array([-direction[1], direction[0]])
            options = [ball+s*side*1.1-direction*.4 for s in (1, -1)]
            options = [p for p in options if np.allclose(clamp_robot(p), p, atol=1e-6)] or \
                [clamp_robot(p) for p in options]
            detour = min(options, key=lambda p: np.linalg.norm(p-me))
            self.log(f'[mission 6] detour around ball via ({detour[0]:.2f},{detour[1]:.2f})')
            self._goto(*detour, tolerance=.25, timeout=30.)
        return self._goto(*stand, tolerance=tolerance, timeout=timeout)

    # ----------------------------------------------------------------- control
    def _push(self, direction, length, speed=None, x_limits=ROBOT_X, y_field=ROBOT_Y_FIELD):
        """Walk along the line through the observed ball centre (body-frame
        cmd_vel) for ``length`` m from the current position.

        The ball sits in the camera blind zone during contact, so this loop is
        pure line following on the pose estimate. Returns True when stopped by
        the goal-mouth limit (the ball, if still in front, is at the goal).
        """
        start = np.array(self._pose()[:2])
        heading = math.atan2(direction[1], direction[0])
        event = getattr(getattr(self, 'sensor', None), 'event', None)
        if event is not None:
            event('push', index=self.stats['pushes'] + 1, heading=heading, start=start.tolist(),
                  relative=None if self.last_rel is None else list(self.last_rel),
                  length=length, speed=speed or PUSH_SPEED)
        deadline = min(self.deadline, time.monotonic()+length/.18+8.)
        at_goal = False
        try:
            while time.monotonic() < deadline:
                x, y, yaw = self._pose()
                p = np.array([x, y])
                if float(np.dot(p-start, direction)) >= length:
                    break
                mouth = POST_X[0]+.45 < x < POST_X[1]-.45
                lead = KEEPER_STOP_LEAD if in_keeper_x(x) else 0.
                # An x limit only stops a push heading further out: a pelvis
                # 1 cm past it ended every inward push at once (12/15 v2
                # dev-centre: 118 identical cycles; v1 west wall corner).
                outward = ((x <= x_limits[0] and direction[0] < -.02)
                           or (x >= x_limits[1] and direction[0] > .02))
                if y < y_field + lead or outward:
                    at_goal = mouth or y < y_field+lead+.05
                    self.log(f'[mission 6] push stopped at pitch/goal limit ({x:.2f},{y:.2f})')
                    break
                cross = float(np.cross(direction, p-start))  # ball is on this line after alignment
                herr = wrap(heading-yaw)
                vx = (speed or PUSH_SPEED) if abs(herr) < .25 else .1
                # cross > 0: pelvis left of the line; body +y is left while
                # the heading follows the line, so steer right.
                vy = float(np.clip(-1.5*cross, -.2, .2))
                self.cmd_vel(vx, vy, float(np.clip(1.5*herr, -.4, .4)))
                time.sleep(.05)
        finally:
            self.nav.stop()
        self.stats['pushes'] += 1
        return at_goal

    def _back_up(self, distance, seconds=16.):
        """Walk backwards holding the heading (open-loop backing drifted 60 deg)."""
        x0, y0, heading = self._pose()
        start = np.array([x0, y0])
        until = min(self.deadline, time.monotonic()+seconds)
        try:
            while time.monotonic() < until:
                x, y, yaw = self._pose()
                if np.linalg.norm(np.array([x, y])-start) >= distance:
                    break
                self.cmd_vel(BACKUP_VX, 0., float(np.clip(1.2*wrap(heading-yaw), -.25, .25)))
                time.sleep(.05)
        finally:
            self.nav.stop()

    def _after_push(self, ball, direction, at_goal):
        """Find the ball again after a blind dribble.

        After contact the ball usually rests 0.5-0.8 m in front of the pelvis,
        i.e. inside the blind zone, so back away before looking.
        """
        guess = ball+direction*1.5
        later_push = self.stats.get('pushes', 0) > 1
        observed_from_side = False
        if at_goal:
            # No straight back-up here: after a goal-mouth push the ball often
            # rests 1-2 m behind the robot, and backing along the line heeled
            # it north (12/11 dev-north-west ended at (8.54, 9.02), FAIL).
            if later_push:
                observed_from_side, fresh = self._look_from_goal_side(ball, direction)
            if not observed_from_side:
                fresh = self._look_back_at_goal(direction, later_push, ball)
            if fresh is None:
                # From the goal-side point (y 4.8, ~4 m) a ball deep in the
                # net was missed in two runs that had already scored (12/2
                # dev-centre, 12/11 dev-south-west: both ran on to 540 s).
                fresh = self._look_into_goal(ball, far=not observed_from_side)
            if fresh is not None:
                return fresh
        fresh = self._observe(3., prior=guess, gate=4.5, settle=.6)
        backed = 0.
        if fresh is None and not at_goal:
            fresh = self._back_and_look(direction, guess, 3.)
            backed = getattr(self, 'last_back_look', 0.)
        first_push = self.stats.get('pushes') == 1 and not at_goal
        if first_push and fresh is None:
            fresh = self._look_across_push(ball, direction)
        elif later_push and not at_goal and fresh is None:
            fresh = self._look_across_push(ball, direction, first=False)
        if first_push and fresh is None:
            # A glancing first kick can throw the ball back towards the north
            # wall. Check that sector before spending time on a full sweep.
            back = math.atan2(-direction[1], -direction[0])
            fresh = self._scan((back + .45, back - .15), prior=ball, gate=5.)
        if fresh is None:
            # The ball can deflect sideways or behind off a leg: look around
            # here (it is >2 m away unless it rests at the feet) before backing.
            yaw = self._pose()[2]
            offsets = ((.9, 1.8, math.pi, -1.8, -.9) if first_push or later_push
                       else (.9, -.9, 1.8, -1.8, math.pi))
            fresh = self._scan([yaw+o for o in offsets], prior=guess, gate=5.)
        if fresh is None and not observed_from_side and backed < 2.5:
            # Skipped after a full back-look: the push line was already seen
            # from 2.5-3.2 m back.
            self._face(math.atan2(direction[1], direction[0]), timeout=10.)
            self._back_up(2.5, seconds=22.)
            here = np.array(self._pose()[:2])
            look = math.atan2(*(guess-here)[::-1])
            fresh = self._scan([look, look-.45, look+.45, look-.9, look+.9, look-1.35, look+1.35],
                               prior=guess, gate=5.)
        if fresh is None and at_goal:
            # A scored ball is confirmed by the goal-centred look above, so an
            # unseen ball here has missed: in the 11/30 dev-default run it lay
            # at (6.99, 4.12) and the mission ended with 220 s left.
            self.stats['unseen_after_goal_push'] += 1
        if fresh is None:
            self.stats['reacquisitions'] += 1
            fresh = self._acquire()
        return fresh

    def _back_and_look(self, direction, prior, gate, distance=BACK_LOOK):
        """Walk straight back along the push line while detecting.

        After a push the ball mostly rests 0.25-0.6 m beside the robot's end
        point, inside the camera blind zone (24 pushes, 12/1-12/2 dev runs).
        Backing up BACK_LOOK m brings it into view straight ahead and leaves the
        robot behind the ball for the next kick, instead of side-view walks
        and full turns that took 23-150 s. A weak push can leave the ball up
        to ~0.75 m behind the end point (the robot walks past it), hence
        BACK_LOOK rather than 2 m. Sets ``last_back_look`` to the planned
        distance (0 when walls left no room).
        """
        # Stay inside the pitch limits (an off-wall nudge backs towards a wall).
        here = np.array(self._pose()[:2])
        distance = next((d for d in np.arange(distance, 0., -.1)
                         if np.allclose(clamp_robot(here-direction*d), here-direction*d, atol=1e-6)), 0.)
        self.last_back_look = 0.
        if distance < .5:
            return None
        self.last_back_look = float(distance)
        self._face(math.atan2(direction[1], direction[0]), timeout=6.)
        fresh = self._observe(distance/abs(BACKUP_VX)+3., prior=prior, gate=gate, settle=.2,
                              min_frames=3, creep_vx=BACKUP_VX, max_back=distance)
        self.stats['back_looks'] = self.stats.get('back_looks', 0) + 1
        if fresh is not None:
            self.stats['back_look_found'] = self.stats.get('back_look_found', 0) + 1
        self.log(f'[mission 6] back-and-look {"found" if fresh is not None else "nothing"}'
                 + ('' if fresh is None else f' ({fresh[0]:.2f},{fresh[1]:.2f})'))
        return fresh

    def _face_goal(self, here):
        """Turn to GOAL_CENTRE. The timeout covers the whole turn at TURN_RATE:
        after a kick the robot often faces away (150-180 deg = 10-13 s), and
        an 8 s limit left it observing mid-turn (12/12 h7 runs)."""
        yaw = math.atan2(*(GOAL_CENTRE - here)[::-1])
        need = abs(wrap(yaw - self._pose()[2]))/TURN_RATE
        return self._face(yaw, timeout=need + 4.)

    def _look_into_goal(self, ball, far=True):
        """A ball last seen rolling at the mouth may already be in the net.

        In the 12/11 dev-south-east run the first kick scored (ball last seen
        at (9.15, 2.36)); the stand-off view missed it and the full sweep
        locked onto a corner-flag detection until the budget ran out. The
        in-goal ball is reliably detected from ~2 m, not from 4 m.
        12/12 kick runs: from 2.6-4.4 m the in-goal ball was missed in ~7 of
        8 looks, but seen in 3 of 3 from 5.7-8.8 m, so a look from
        GOAL_FAR_VIEW_Y comes first.
        """
        x = float(np.clip(ball[0], POST_X[0] + .9, POST_X[1] - .9))
        fresh = None
        for view_y in ((GOAL_FAR_VIEW_Y, GOAL_VIEW_Y) if far else (GOAL_VIEW_Y,)):
            if not self._goto(x, view_y, tolerance=.3, timeout=20.):
                return None
            here = np.array(self._pose()[:2])
            self._face_goal(here)
            fresh = self._observe(3., prior=GOAL_CENTRE, gate=GOAL_GATE, settle=.6)
            self.log(f'[mission 6] look into goal from y={view_y:.1f}: '
                     + ('nothing' if fresh is None else f'({fresh[0]:.2f},{fresh[1]:.2f})'))
            if fresh is not None and in_goal(fresh):
                self.stats['goal_confirmed_after_push'] += 1
                return fresh
        return fresh

    def _look_from_goal_side(self, ball, direction):
        """Clear the shot line before walking back towards a missed ball."""
        here = np.array(self._pose()[:2])
        if here[1] > 2.6 or direction[1] > -.5:
            return False, None
        # Make the first step beyond the goal line, with clearance on both
        # sides of the posts. Keep the return path off the line of the kick.
        stand_y = max(2.60, here[1])
        shot_x = ball[0] + (3.35 - ball[1]) * direction[0] / direction[1]
        available = (POST_X[0] + .85, POST_X[1] - .85)
        side_x = max(available, key=lambda x: abs(x - shot_x))
        if abs(side_x - here[0]) < .9:
            return False, None
        if not self._goto(side_x, stand_y, tolerance=.25, timeout=14., speed=.33):
            return False, None
        if not self._goto(side_x, 4.80, tolerance=.25, timeout=14., speed=.38):
            return False, None
        self.log(f'[mission 6] confirm from goal side ({side_x:.2f},4.80)')
        here = np.array(self._pose()[:2])
        heading = math.atan2(*(GOAL_CENTRE - here)[::-1])
        fresh = self._scan((heading,), prior=GOAL_CENTRE, gate=GOAL_GATE)
        if fresh is None:
            miss = np.array([shot_x, 3.35])
            heading = math.atan2(*(miss - np.array(self._pose()[:2]))[::-1])
            fresh = self._scan((heading,), prior=miss, gate=3.)
        if self._confirm_goal_observation(fresh):
            self.stats['goal_confirmed_after_push'] += 1
        return True, fresh

    def _confirm_goal_observation(self, ball):
        if ball is None:
            return False
        if in_goal(ball):
            return True
        # Pose projection can put a ball held by the back net slightly past
        # its published boundary. A second RGB-D observation must agree,
        # deep inside the posts and well beyond the scoring line.
        if not (POST_X[0] + .55 < ball[0] < POST_X[1] - .55 and .46 <= ball[1] <= .66):
            return False
        confirmed = self._observe(2.5, prior=ball, gate=.4, min_frames=3, settle=.35)
        if confirmed is None or float(np.linalg.norm(confirmed - ball)) > .24:
            return False
        self.stats['back_net_goal_confirmed'] = True
        self.log(f'[mission 6] repeat RGB-D observation at back net ({confirmed[0]:.2f},{confirmed[1]:.2f})')
        return True

    def _look_back_at_goal(self, direction, allow_early, ball=None):
        heading = math.atan2(direction[1], direction[0])
        self._face(heading, timeout=10.)
        origin = np.array(self._pose()[:2])
        retreat = 3.5
        if allow_early:
            retreat = float(np.clip((4.35 - origin[1]) / max(.2, -direction[1]), 2.2, 3.5))
        self._back_up(retreat, seconds=30.)
        here = np.array(self._pose()[:2])
        self._face(math.atan2(*(GOAL_CENTRE-here)[::-1]), timeout=10.)
        fresh = self._observe(3., prior=GOAL_CENTRE, gate=GOAL_GATE, settle=.6)
        if allow_early and fresh is not None:
            if self._confirm_goal_observation(fresh):
                self.stats['goal_confirmed_after_push'] += 1
            return fresh
        if allow_early and retreat < 3.5:
            backed = float(np.dot(origin - np.array(self._pose()[:2]), direction))
            if backed < 3.4:
                self._face(heading, timeout=10.)
                self._back_up(3.5 - backed, seconds=22.)
                here = np.array(self._pose()[:2])
                self._face(math.atan2(*(GOAL_CENTRE-here)[::-1]), timeout=10.)
                fresh = self._observe(3., prior=GOAL_CENTRE, gate=GOAL_GATE, settle=.6)
        if fresh is not None and in_goal(fresh):
            self.stats['goal_confirmed_after_push'] += 1
            return fresh
        if ball is not None:
            # A push stopped at the goal limit can leave the ball behind the
            # pelvis, still in the field: 12/17 j1 dev-south-east (10.03,
            # 4.14) was 2.8 m in front of this point but 2.85 m from
            # GOAL_CENTRE, outside GOAL_GATE; the walk into the mouth then
            # stood 0.65 m from it (blind) and the search took 144 s. The
            # retreat backed along the push line, so look straight down it.
            self._face(heading, timeout=10.)
            fresh = self._observe(3., prior=ball, gate=FIELD_LOOK_GATE, settle=.6)
            if fresh is not None and fresh[1] >= GOAL_LINE_Y + .3:
                self.log(f'[mission 6] ball short of the goal, still in the field ({fresh[0]:.2f},{fresh[1]:.2f})')
                self.stats['short_of_goal_found'] = self.stats.get('short_of_goal_found', 0) + 1
                return fresh
        return None

    def _look_across_push(self, ball, direction, first=True):
        """Use a single side view of a short roll before turning a full circle."""
        here = np.array(self._pose()[:2])
        side = np.array([-direction[1], direction[0]])
        guess = ball + .9 * direction
        viewpoints = []
        for sign in (1., -1.):
            viewpoint = clamp_robot(here + sign * VIEW_RANGE * side)
            step = viewpoint - here
            gap = float(np.linalg.norm(viewpoint - guess))
            length_sq = float(np.dot(step, step))
            if length_sq < 1.5**2 or not 2.05 <= gap <= 3.8:
                continue
            fraction = float(np.clip(np.dot(ball - here, step) / length_sq, 0., 1.))
            if float(np.linalg.norm(here + fraction * step - ball)) >= .65:
                viewpoints.append(viewpoint)
        if not viewpoints:
            return None
        point = min(viewpoints, key=lambda p: float(np.linalg.norm(p - here)))
        if first:
            self.stats['first_side_view'] = 'move'
        else:
            self.stats['later_side_views'] = self.stats.get('later_side_views', 0) + 1
        if not self._goto(*point, tolerance=.25, timeout=14.):
            return None
        here = np.array(self._pose()[:2])
        look = math.atan2(*(guess - here)[::-1])
        fresh = self._scan((look,), prior=guess, gate=3.)
        if first:
            self.stats['first_side_view'] = 'found' if fresh is not None else 'unseen'
        elif fresh is not None:
            self.stats['later_side_found'] = self.stats.get('later_side_found', 0) + 1
        return fresh

    def _observe_after_push(self, ball, direction, at_goal):
        if self.stats['pushes'] != 1:
            started = time.monotonic()
            fresh = self._after_push(ball, direction, at_goal)
            self.sensor.event('after_push', index=self.stats['pushes'], at_goal=at_goal,
                              seconds=time.monotonic() - started, ball=ball.tolist(),
                              fresh=None if fresh is None else fresh.tolist())
            return fresh
        started = time.monotonic()
        try:
            fresh = self._after_push(ball, direction, at_goal)
            if fresh is not None:
                displacement = fresh - ball
                self.stats['first_push_advance_m'] = round(float(np.dot(displacement, direction)), 3)
                self.stats['first_push_cross_m'] = round(float(np.cross(direction, displacement)), 3)
            return fresh
        finally:
            used = round(time.monotonic() - started, 2)
            self.stats['first_reobserve_seconds'] = used
            self.log(f'[mission 6] first reobserve: {used:.2f} s')
            self.sensor.event('first_reobserve', seconds=used, at_goal=at_goal, ball=ball.tolist(),
                              advance=self.stats.get('first_push_advance_m'))

    def _expired(self):
        return time.monotonic() > self.deadline

    def _measured_shot(self, ball):
        if self.last_rel is None:
            return None
        ahead, lateral = (float(value) for value in self.last_rel)
        if ahead < MIN_RUNUP or abs(lateral) > TURN_ALIGN_MAX:
            return None
        azimuth = self._observation_heading() + math.atan2(lateral, ahead)
        through = np.array([math.cos(azimuth), math.sin(azimuth)])
        if not later_shot_enters_goal(ball, through):
            return None
        return math.hypot(ahead, lateral), through

    def _observation_heading(self):
        yaw = getattr(self, 'last_observation_yaw', None)
        return self._pose()[2] if yaw is None else yaw

    def _align(self, ball, direction, use_measured_line=False):
        """Put the ball straight ahead in the pelvis frame before a kick.

        Uses only the camera's ball offset relative to the body, so the
        (sometimes 0.3 m) absolute pose error does not matter. A small offset
        is absorbed by kicking along the measured line through the ball when
        that line still enters the goal mouth; only larger offsets strafe
        (every strafe pulse moved ~0.3 m and oscillated, 11/29 dev runs).
        Returns (refreshed world estimate, distance ahead, kick direction) or
        (None, None, direction).
        """
        heading = math.atan2(direction[1], direction[0])
        for attempt in range(6):
            fresh = self._observe(3., prior=ball, gate=1.0, settle=.4)
            if fresh is None or self.last_rel is None:
                return None, None, direction
            ball = fresh
            ahead, lateral = (float(v) for v in self.last_rel)
            self.log(f'[mission 6] align {attempt}: ball {ahead:.2f} m ahead, {lateral:+.2f} m left')
            if use_measured_line:
                if in_goal(ball):
                    return ball, ahead, direction
                shot = self._measured_shot(ball)
                if shot is not None:
                    self.stats['turn_aligns'] += 1
                    return ball, *shot
                if abs(lateral) < ALIGN_TOLERANCE:
                    # The shot points outside the posts. Replan from this
                    # observation rather than nudging sideways with no error.
                    return None, None, direction
            elif abs(lateral) < ALIGN_TOLERANCE:
                return ball, ahead, direction
            # Kick along the camera's body-frame line through the ball centre
            # when that line still enters the goal mouth. No in-place turn:
            # _face stops within 0.04 rad plus gait overshoot, i.e. +-0.15 m at
            # 2.2 m, and in the 11/30 dev-default run six turn rounds flipped
            # the offset sign every time; the off-centre contact then sent the
            # ball 30 deg wide. _push holds this heading while walking.
            through = self._observation_heading()+math.atan2(lateral, ahead)
            through_dir = np.array([math.cos(through), math.sin(through)])
            if not use_measured_line and abs(lateral) <= TURN_ALIGN_MAX and kick_enters_goal(ball, through_dir):
                self.stats['turn_aligns'] += 1
                return ball, math.hypot(ahead, lateral), through_dir
            # The walking policy barely responds below ~0.1 m/s.
            vy = math.copysign(min(STRAFE_MAX, max(STRAFE_MIN, abs(lateral))), lateral)
            until = min(self.deadline, time.monotonic()+min(4., max(STRAFE_PULSE_MIN, STRAFE_GAIN*abs(lateral)/abs(vy))))
            try:
                while time.monotonic() < until:
                    herr = wrap(heading-self._pose()[2])
                    self.cmd_vel(0., vy, float(np.clip(1.0*herr, -.2, .2)))
                    time.sleep(.05)
            finally:
                self.nav.stop()
            self._face(heading, timeout=6.)
        if use_measured_line:
            return None, None, direction
        ahead = max(float(self.last_rel[0]), 0.) if self.last_rel is not None else None
        return ball, ahead, direction

    def _viewpoint(self, ball, direction):
        """A pitch point VIEW_RANGE from the ball, as close to 'behind' as walls allow."""
        behind = math.atan2(-direction[1], -direction[0])
        for k in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6):
            angle = behind+math.radians(15*k)
            p = ball+VIEW_RANGE*np.array([math.cos(angle), math.sin(angle)])
            if np.allclose(clamp_robot(p), p, atol=1e-6):
                return p
        return None

    def _camera_standoff(self, ball):
        """Try a legal goal lane reachable at a visible distance."""
        targets = np.linspace(POST_X[0] + .65, POST_X[1] - .65, 65)
        for x in sorted(targets, key=lambda value: abs(value - GOAL_CENTRE[0])):
            direction = unit(np.array([x, SHOT_TARGET_Y]) - ball)
            if not later_shot_enters_goal(ball, direction):
                continue
            for distance in (VIEW_RANGE, 2.10):
                stand = ball - direction * distance
                if np.allclose(clamp_robot(stand), stand, atol=1e-6):
                    return direction, stand
        return None

    def _cycle(self, ball):
        """Stand off, align on the camera, dribble; returns the new estimate or None."""
        if getattr(self, 'kick', None) is not None and self.stats.get('kicks', 0) < KICK_MAX:
            fresh = self._kick_cycle(ball)
            if fresh is not NO_KICK:
                return fresh
        if side_wall_ball(ball) or beside_goal_ball(ball):
            if side_wall_ball(ball) and ball[0] > GOAL_CENTRE[0]:
                fresh = self._east_wall_clear(ball)
                if fresh is not NO_KICK:
                    return fresh
            return self._side_wall_escape(ball)
        direction, stand, toward_goal = self._plan(ball)
        later = self.stats['pushes'] > 0
        reuse = False
        if later and toward_goal:
            x, y, yaw = self._pose()
            relative = ball - np.array([x, y])
            distance = float(np.linalg.norm(relative))
            heading = math.atan2(relative[1], relative[0])
            if (2.05 <= distance <= 3.35 and abs(wrap(heading - yaw)) <= .35
                    and later_shot_enters_goal(ball, relative / distance)):
                direction = relative / distance
                reuse = True
                self.log('[mission 6] reuse current shooting lane')
        if later and not reuse and (not toward_goal or np.linalg.norm(stand - ball) < BLIND_STANDOFF):
            alternative = self._camera_standoff(ball)
            if alternative is not None:
                direction, stand = alternative
                toward_goal = True
                self.stats['recovered_camera_stances'] = self.stats.get('recovered_camera_stances', 0) + 1
                self.log('[mission 6] reuse a visible approach at a different goal angle')
        self.log(f'[mission 6] cycle {self.stats["cycles"]}: ball=({ball[0]:.2f},{ball[1]:.2f}) '
                 f'stand=({stand[0]:.2f},{stand[1]:.2f}) aim={math.degrees(math.atan2(direction[1], direction[0])):.0f}deg '
                 f'{"goal" if toward_goal else "off-wall"}')
        stand_distance = float(np.linalg.norm(stand - ball))
        if later and not reuse and ball[1] > ROBOT_Y_MAX - .35 and stand_distance < MIN_RUNUP - .05:
            return self._escape_north_wall(ball)
        if not reuse and stand_distance < BLIND_STANDOFF:
            return self._wall_kick(ball, direction, stand)
        if not reuse and not self._go_behind(ball, direction, stand):
            self.log('[mission 6] stand-off point not reached')
        if not reuse:
            self._face(math.atan2(direction[1], direction[0]), timeout=10.)
        fresh, ahead, direction = self._align(ball, direction, use_measured_line=later and toward_goal)
        if fresh is None:
            here = np.array(self._pose()[:2])
            look = math.atan2(*(ball-here)[::-1])
            fresh = self._scan([look, look-.45, look+.45], prior=ball, gate=2.)
            if fresh is None and ball[1] < GOAL_LINE_Y + 1.5:
                fresh = self._look_into_goal(ball)
                if fresh is not None:
                    return fresh
            if fresh is None:
                self.stats['reacquisitions'] += 1
                self.log('[mission 6] ball not visible from the stand-off point; full reacquisition')
                return self._acquire()
            shot = self._measured_shot(fresh) if later and toward_goal and not in_goal(fresh) else None
            if shot is None:
                return fresh
            self.log('[mission 6] shoot from recovered camera line')
            ahead, direction = shot
        ball = fresh
        if later and in_goal(ball):
            return ball
        to_line = float(ball[1]-GOAL_LINE_Y)
        if toward_goal:
            extra, speed = (12. if to_line < FINISH_RANGE else DRIBBLE_SEGMENT), PUSH_SPEED
            if later and to_line < FINISH_RANGE:
                extra = max(DRIBBLE_SEGMENT, (ball[1] - ROBOT_Y_FIELD + .18) / -direction[1])
        else:
            extra, speed = NUDGE_THROUGH, NUDGE_SPEED      # free it from the wall gently
        self.log(f'[mission 6] {"kick" if toward_goal else "nudge"} {ahead+extra:.1f} m at {speed:.2f} m/s, '
                 f'ball ({ball[0]:.2f},{ball[1]:.2f}) {ahead:.2f} m ahead')
        return self._observe_after_push(ball, direction, self._push(direction, ahead+extra, speed))

    # -------------------------------------------------------------------- kick
    def _kick_cycle(self, ball):
        """Line up rotated, align on the camera, walk blind to KICK_X, kick.

        Returns the new ball estimate (or None), or NO_KICK when the shot is
        out of range or the stand-off point is off the pitch.
        """
        if in_goal(ball):
            return NO_KICK
        plan = kick_plan(ball, wall=self._wall_ball(ball))
        if plan is None:
            return NO_KICK
        aim, yaw, stand = plan
        facing = np.array([math.cos(yaw), math.sin(yaw)])
        self.stats['kicks'] = self.stats.get('kicks', 0) + 1
        self.log(f'[mission 6] kick cycle: ball=({ball[0]:.2f},{ball[1]:.2f}) stand=({stand[0]:.2f},'
                 f'{stand[1]:.2f}) pelvis heading {math.degrees(yaw):.0f}deg, aim {math.degrees(math.atan2(aim[1], aim[0])):.0f}deg')
        self._go_behind(ball, facing, stand)
        self._face(yaw, timeout=10.)
        ahead = lateral = None
        for attempt in range(5):
            fresh = self._observe(3., prior=ball, gate=1.0, settle=.4)
            if fresh is None or self.last_rel is None:
                self.log('[mission 6] kick: ball not visible from the stand-off point')
                return NO_KICK
            ball = fresh
            ahead, lateral = (float(v) for v in self.last_rel)
            self.log(f'[mission 6] kick align {attempt}: ball {ahead:.2f} m ahead, {lateral:+.2f} m left')
            if abs(lateral) < KICK_ALIGN or (attempt >= KICK_ALIGN_LATE_ATTEMPT
                                             and abs(lateral) < KICK_ALIGN_LAST):
                break
            vy = math.copysign(min(STRAFE_MAX, max(STRAFE_MIN, abs(lateral))), lateral)
            until = min(self.deadline, time.monotonic()+min(4., max(STRAFE_PULSE_MIN, STRAFE_GAIN*abs(lateral)/abs(vy))))
            try:
                while time.monotonic() < until:
                    self.cmd_vel(0., vy, float(np.clip(wrap(yaw-self._pose()[2]), -.2, .2)))
                    time.sleep(.05)
            finally:
                self.nav.stop()
            self._face(yaw, timeout=6.)
        else:
            return NO_KICK
        rel = self._approach_blind(yaw, ahead, lateral)
        if rel is None:
            return NO_KICK
        x, y, now_yaw = self._pose()
        shot = now_yaw + kick_policy.heading_offset(*rel)
        self.log(f'[mission 6] kick from ({x:.2f},{y:.2f}): ball at {rel[0]:.2f} m ahead, {rel[1]:+.2f} m left, '
                 f'expected heading {math.degrees(shot):.0f}deg')
        self.stop()
        time.sleep(.3)
        origin = np.array([x, y]) + np.array([[math.cos(now_yaw), -math.sin(now_yaw)],
                                              [math.sin(now_yaw), math.cos(now_yaw)]]) @ np.array(rel)
        self._keeper_wait(origin, shot)
        started = self._sim_now()
        self.log(f'[mission 6] kick start sim t={started if started is not None else float("nan"):.3f}')
        report = self.kick.run(rel, log=self.log)
        self.stats.setdefault('kick_reports', []).append(report)
        self.stats['pushes'] += 1
        time.sleep(1.5)                     # walking resumes 0.2 s after the last joint command
        self._check_run()
        return self._after_kick(origin, shot)

    def _sim_now(self):
        """Simulator time (s) from the public /clock, or None."""
        from rosgraph_msgs.msg import Clock
        message = self.latest('/clock', Clock, timeout=.5)
        return None if message is None else message.clock.sec + message.clock.nanosec * 1e-9

    def _keeper_wait(self, origin, shot):
        """Delay a goal-bound kick so the ball passes the keeper's band away
        from the keeper (keeper.py). Without a good LiDAR fit, kick at once."""
        tracker = getattr(self, 'keeper', None)
        if tracker is None or not keeper_timing.goal_bound(origin, shot):
            return
        now = self._sim_now()
        fit = None if now is None else tracker.fit(now)
        if fit is None or not fit.good():
            self.stats['keeper_no_fit'] = self.stats.get('keeper_no_fit', 0) + 1
            self.log(f'[mission 6] keeper: no usable fit ({"no samples" if fit is None else fit.describe()}); '
                     f'kick at once')
            return
        x, y, _ = self._pose()
        delay, margin = keeper_timing.plan_fire(fit, now, origin, shot, pelvis=(x, y))
        self.log(f'[mission 6] keeper: {fit.describe()}; kick in {delay:.2f}s, margin {margin:.2f}s '
                 f'(sim t={now:.3f}, ball ({origin[0]:.2f},{origin[1]:.2f}), heading {math.degrees(shot):.0f}deg)')
        self.stats.setdefault('keeper_waits', []).append(round(delay, 2))
        target = now + delay
        until = time.monotonic() + 2 * delay + 1.
        while time.monotonic() < until:
            self._check_run()
            current = self._sim_now()
            if current is None or current >= target:
                break
            time.sleep(.005)

    def _wall_ball(self, ball):
        """The dribble plan would start from a blind stand-off (_wall_kick)."""
        _, stand, _ = self._plan(ball)
        return float(np.linalg.norm(stand - ball)) < BLIND_STANDOFF

    def _after_kick(self, origin=None, heading=None):
        """Look where the kick was predicted to go, then decide.

        The referee judges the ball only when the mission returns, and every
        kick in the 12/12 official-sim runs scored (24/24), while confirming
        an in-goal ball (often near a post) took from 10 s to the whole
        budget. So: a ball seen in the goal or behind the goal line ends the
        mission; a ball seen in the field keeps play going. Nothing in view
        is taken as a goal (stats['kick_goal_assumed']) only when the
        predicted line enters the goal; otherwise the ball is searched for.
        ``origin``/``heading``: kick spot (world) and predicted ball heading.
        """
        here = np.array(self._pose()[:2])
        into_goal, side = True, []
        if origin is not None:
            landing, into_goal = kick_landing(origin, heading)
            side = [np.asarray(origin) + KICK_LOOK_RANGE*np.array([math.cos(a), math.sin(a)])
                    for a in (heading + KICK_LOOK_LEFT, heading - KICK_LOOK_RIGHT)]
            self.log(f'[mission 6] after kick: predicted {"into the goal" if into_goal else "to"} '
                     f'({landing[0]:.2f},{landing[1]:.2f}) from ({origin[0]:.2f},{origin[1]:.2f}), '
                     f'heading {math.degrees(heading):.0f}deg')
        if into_goal:
            self._face_goal(here)
        else:
            look = math.atan2(*(landing - here)[::-1])
            self._face(look, timeout=abs(wrap(look - self._pose()[2]))/TURN_RATE + 4.)
        fresh = self._observe(3., settle=.6)
        if fresh is None and here[1] >= GOAL_FAR_VIEW_Y - 1.:
            # 12/12 p1 dev-default: a weak kick rolled 1.45 m and stopped
            # 1.3 m ahead -- below the image -- and was taken as scored (FAIL).
            line = (np.array([math.cos(heading), math.sin(heading)]) if origin is not None
                    else unit(GOAL_CENTRE - here))
            fresh = self._back_and_look(line, None, None, distance=KICK_BACK_LOOK)
        if fresh is None and into_goal and here[1] < GOAL_FAR_VIEW_Y - 1.:
            fresh = self._look_across_goal()
        if fresh is None and into_goal and here[1] < GOAL_FAR_VIEW_Y - 1.:
            # 12/12 e1 dev-default: kicked 1.8 m from the goal line, the ball
            # stopped 2.4 m from the robot in front of the goal -- below the
            # standing camera -- and "nothing in view" ended the run (FAIL).
            self.log('[mission 6] after kick: nothing in view close to the goal; stepping back to look again')
            if self._goto(float(np.clip(here[0], POST_X[0] + .9, POST_X[1] - .9)), GOAL_FAR_VIEW_Y,
                          tolerance=.3, timeout=25.):
                self._face_goal(np.array(self._pose()[:2]))
                fresh = self._observe(3., settle=.6)
        if fresh is None:
            # r2/r3 dev-south-west: the kick went ~30 deg counter-clockwise of
            # the prediction to (11.6, 3.7) -- out of view -- and "nothing in
            # view" ended both runs (FAIL). Look along both sides of the line.
            here = np.array(self._pose()[:2])
            if side:
                headings = [math.atan2(*(p - here)[::-1]) for p in side]
            else:
                goal = math.atan2(*(GOAL_CENTRE - here)[::-1])
                headings = [goal + KICK_SIDE_LOOK, goal - KICK_SIDE_LOOK]
            fresh = self._scan(headings)
        if fresh is None and not into_goal:
            self.log('[mission 6] after kick: predicted wide and nothing in view; searching')
            self.stats['reacquisitions'] += 1
            return self._acquire()
        if fresh is None and origin is not None:
            # 12/14 x2 wall-west-mid: a kick 0.4 m from the west wall moved the
            # ball 0.5 m; it lay below the image and was taken as scored (FAIL).
            fresh = self._look_at_spot(origin)
        if fresh is None:
            # Before the keeper every official-sim kick toward the goal scored,
            # so an unseen ball was taken as scored. The keeper blocks ~30 %
            # and can knock the ball out of view: check the net (detected on
            # the first look since the net mask, a489a8e), then search.
            self.log('[mission 6] after kick: no ball in view; looking into the goal before searching')
            fresh = self._look_into_goal(GOAL_CENTRE)
            if fresh is None:
                self.stats['reacquisitions'] += 1
                fresh = self._acquire()
        if fresh is None:
            self.log('[mission 6] after kick: ball not found in the goal or the field; taking the kick as scored')
            self.stats['kick_goal_assumed'] = True
            return None
        if in_goal(fresh):
            return fresh
        if fresh[1] < KICK_DEEP_Y and POST_X[0] - .3 < fresh[0] < POST_X[1] + .3:
            # Not just past the line: r2 dev-default estimated (9.16, 2.01)
            # for a ball resting on the line at (9.14, 2.02) -- FAIL.
            self.log(f'[mission 6] after kick: ball ({fresh[0]:.2f},{fresh[1]:.2f}) behind the goal line '
                     '(near a post?); taking the kick as scored')
            self.stats['kick_goal_assumed'] = True
            return fresh
        self.log(f'[mission 6] after kick: ball still in the field ({fresh[0]:.2f},{fresh[1]:.2f})')
        return fresh

    def _look_across_goal(self):
        """Close to the goal, look at its east and west halves.

        Ball detections span only +-30 deg of the heading, and from 2-3 m
        the mouth spans ~100 deg. 12/16-17 dev runs (mouth-east c1/c2/g1/h2,
        dev-south-east f4, goal-side-west v3): balls in the net at x 10.7-11.5
        were missed facing GOAL_CENTRE from y 3-4.5 (~40 deg off) and found
        only after a ~25 s walk out to GOAL_FAR_VIEW_Y. Kicks
        drift east of the prediction, so the east half comes first. Gated
        on the goal so the corner flags stay out.
        """
        here = np.array(self._pose()[:2])
        centre = math.atan2(*(GOAL_CENTRE - here)[::-1])
        for corner in GOAL_LOOK_CORNERS:
            yaw = math.atan2(*(np.array(corner) - here)[::-1])
            if abs(wrap(yaw - centre)) < GOAL_LOOK_MIN_OFFSET:
                continue                      # inside the centre look already
            self._face(yaw, timeout=abs(wrap(yaw - self._pose()[2]))/TURN_RATE + 4.)
            fresh = self._observe(3., prior=GOAL_CENTRE, gate=GOAL_GATE, settle=.6)
            self.log(f'[mission 6] after kick: look across the goal to ({corner[0]:.2f},{corner[1]:.2f}): '
                     + ('nothing' if fresh is None else f'({fresh[0]:.2f},{fresh[1]:.2f})'))
            if fresh is not None:
                self.stats['goal_side_look_found'] = self.stats.get('goal_side_look_found', 0) + 1
                return fresh
        return None

    def _look_at_spot(self, spot, distance=2.4):
        """Back off to ``distance`` from a floor point and look at it."""
        here = np.array(self._pose()[:2])
        target = clamp_robot(np.asarray(spot) + distance*unit(here - np.asarray(spot)))
        self.log(f'[mission 6] after kick: checking the kick spot ({spot[0]:.2f},{spot[1]:.2f}) '
                 f'from ({target[0]:.2f},{target[1]:.2f})')
        self._goto(float(target[0]), float(target[1]), tolerance=.3, timeout=20.)
        here = np.array(self._pose()[:2])
        self._face(math.atan2(*(np.asarray(spot) - here)[::-1]), timeout=10.)
        return self._observe(3., prior=np.asarray(spot), gate=1.5, settle=.6)

    def _approach_blind(self, yaw, ahead, lateral):
        """Walk along ``yaw`` until the ball is KICK_X ahead, drifting sideways
        onto the ball line (``lateral`` m left of the start); returns its
        pelvis-frame offset from odometry, or None if it cannot be placed in
        the trained box."""
        start = np.array(self._pose()[:2])
        shift = float(np.clip(lateral, *KICK_BOX[1]))
        facing = np.array([math.cos(yaw), math.sin(yaw)])
        goal = ahead - KICK_X - KICK_STOP_LEAD
        deadline = min(self.deadline, time.monotonic() + goal/.1 + 6.)
        try:
            while time.monotonic() < deadline:
                x, y, now = self._pose()
                d = np.array([x, y]) - start
                remaining = goal - float(np.dot(d, facing))
                if remaining <= (STANCE_WINDOW if STANCE_GATE else 0.) and self._stance_ready(remaining):
                    break
                vx = .3 if remaining > .5 else .12
                cross = float(np.cross(facing, d))
                self.cmd_vel(vx, float(np.clip(1.5*(shift-cross), -.15, .15)), float(np.clip(1.5*wrap(yaw-now), -.3, .3)))
                time.sleep(.02 if STANCE_GATE and remaining <= STANCE_WINDOW + .05 else .05)
        finally:
            self.nav.stop()
        for _ in range(2):
            time.sleep(1.)                  # standing still before the kick
            x, y, now = self._pose()
            d = np.array([x, y]) - start
            bx, by = ahead - float(np.dot(d, facing)), lateral - float(np.cross(facing, d))
            turn = wrap(now - yaw)          # express in the current pelvis frame
            rel = (math.cos(turn)*bx + math.sin(turn)*by, -math.sin(turn)*bx + math.cos(turn)*by)
            if KICK_BOX[0][0] <= rel[0] <= KICK_BOX[0][1] and KICK_BOX[1][0] <= rel[1] <= KICK_BOX[1][1]:
                return rel
            self.log(f'[mission 6] kick: ball at {rel[0]:.2f} m ahead, {rel[1]:+.2f} m left after the approach')
            if rel[0] < KICK_BOX[0][0] or abs(rel[1]) > KICK_BOX[1][1]:
                return None
            until = time.monotonic() + min(2., (rel[0] - KICK_X)/.1)
            try:
                while time.monotonic() < until:
                    self.cmd_vel(.1, 0., float(np.clip(1.5*wrap(yaw-self._pose()[2]), -.3, .3)))
                    time.sleep(.05)
            finally:
                self.nav.stop()
        return None

    def _stance_ready(self, remaining):
        """Stop the final approach now? Inside STANCE_WINDOW wait for the left
        foot to swing forward (kick.stance()); past STANCE_OVERSHOOT, or without
        joint data, stop at once (the old rule: remaining <= 0)."""
        stance = getattr(getattr(self, 'kick', None), 'stance', None)
        state = stance() if callable(stance) and STANCE_GATE else None
        if state is None:
            return remaining <= 0.
        value, rate = state
        if rate >= STANCE_RISE and value < STANCE_MAX:
            self.log(f'[mission 6] kick stop: stagger {value:+.3f} m rising {rate:.2f} m/s, '
                     f'{-remaining:+.3f} m past the stop point')
            self.stats['stance_stops'] = self.stats.get('stance_stops', 0) + 1
            return True
        if remaining <= -STANCE_OVERSHOOT:
            self.log(f'[mission 6] kick stop: no left-foot swing within {STANCE_WINDOW + STANCE_OVERSHOOT:.2f} m '
                     f'(stagger {value:+.3f} m, rate {rate:+.2f} m/s)')
            self.stats['stance_timeouts'] = self.stats.get('stance_timeouts', 0) + 1
            return True
        return False

    def _escape_north_wall(self, ball):
        """Approach from the south, then free a ball beyond the normal run-up."""
        sign = 1. if ball[0] < GOAL_CENTRE[0] else -1.
        stand_x = float(np.clip(ball[0] - sign * 1.35, *ROBOT_X))
        stand_y = min(NORTH_SIDE_STAND_Y, float(ball[1]) + .25)
        self.log(f'[mission 6] north wall escape via ({stand_x:.2f},{stand_y:.2f})')
        self.stats['north_wall_escapes'] = self.stats.get('north_wall_escapes', 0) + 1
        if not self._goto(stand_x, ball[1] - 1.20, tolerance=.30, timeout=16.):
            return ball
        if not self._goto(stand_x, stand_y, tolerance=.16, timeout=12., speed=.28):
            return ball
        here = np.array(self._pose()[:2])
        face = math.atan2(*(ball - here)[::-1])
        self._face(face, timeout=8.)
        displacement = ball - np.array(self._pose()[:2])
        distance = float(np.linalg.norm(displacement))
        # Stay lateral and away from the wall. A ball ahead of the foot is
        # required; the original clipped goal stance could drive away empty.
        if not (.48 <= distance <= 1.8 and sign * displacement[0] > .48
                and displacement[1] < .3):
            return ball
        direction = displacement / distance
        at_goal = self._push(direction, distance + NUDGE_THROUGH, .36)
        return self._observe_after_push(ball, direction, at_goal)

    def _east_wall_clear(self, ball):
        """Kick a ball off the east wall towards the north-west (see
        CLEAR_KICK_HEADING). Returns the new estimate, or NO_KICK."""
        if (getattr(self, 'kick', None) is None
                or self.stats.get('clear_kicks', 0) >= CLEAR_KICKS_MAX
                or not CLEAR_KICK_Y[0] <= ball[1] <= CLEAR_KICK_Y[1]
                or ball[0] > CLEAR_KICK_BALL_MAX_X):
            return NO_KICK
        yaw = CLEAR_KICK_HEADING - kick_policy.heading_offset(KICK_X, 0.)
        facing = np.array([math.cos(yaw), math.sin(yaw)])
        spot = ball - KICK_X * facing
        spot[0] = min(spot[0], CLEAR_KICK_MAX_X)
        pre_y = spot[1] - CLEAR_KICK_PRE
        # Beside the goal stay well east of the side net (x 11.74).
        pre_x = ROBOT_X[1] if pre_y < GOAL_LINE_Y + .3 else min(ROBOT_X[1], spot[0] - .30)
        pre = np.array([pre_x, pre_y])
        self.stats['clear_kicks'] = self.stats.get('clear_kicks', 0) + 1
        self.log(f'[mission 6] east wall: clearing kick, ball ({ball[0]:.2f},{ball[1]:.2f}) from '
                 f'({spot[0]:.2f},{spot[1]:.2f}) via ({pre[0]:.2f},{pre[1]:.2f}), pelvis heading '
                 f'{math.degrees(yaw):.0f}deg')
        if not self._goto(*pre, tolerance=.2, timeout=40.):
            return NO_KICK
        self._face(math.atan2(*(spot - pre)[::-1]), timeout=8.)
        if not self._goto(*spot, tolerance=.08, timeout=15., speed=.2):
            return NO_KICK
        self._face(yaw, timeout=8.)
        x, y, now_yaw = self._pose()
        d = ball - np.array([x, y])
        rel = (math.cos(now_yaw)*d[0] + math.sin(now_yaw)*d[1],
               -math.sin(now_yaw)*d[0] + math.cos(now_yaw)*d[1])
        if not (KICK_BOX[0][0] <= rel[0] <= KICK_BOX[0][1] and KICK_BOX[1][0] <= rel[1] <= KICK_BOX[1][1]):
            self.log(f'[mission 6] east wall: ball at {rel[0]:.2f} m ahead, {rel[1]:+.2f} m left; no clearing kick')
            return NO_KICK
        shot = now_yaw + kick_policy.heading_offset(*rel)
        self.log(f'[mission 6] east wall: kick from ({x:.2f},{y:.2f}), ball {rel[0]:.2f} m ahead, '
                 f'{rel[1]:+.2f} m left, expected heading {math.degrees(shot):.0f}deg')
        self.stop()
        time.sleep(.3)
        report = self.kick.run(rel, log=self.log)
        self.stats.setdefault('kick_reports', []).append(report)
        self.stats['pushes'] += 1
        time.sleep(1.5)
        self._check_run()
        landing = clamp_robot(ball + 4.0 * np.array([math.cos(shot), math.sin(shot)]))
        fresh = self._look_at_spot(landing)
        if fresh is None:
            self.stats['reacquisitions'] += 1
            fresh = self._acquire()
        return fresh

    def _side_wall_escape(self, ball):
        """Free a ball lying against a side wall (see SIDE_ESCAPE_X)."""
        self.stats['side_wall_escapes'] = self.stats.get('side_wall_escapes', 0) + 1
        east = ball[0] > GOAL_CENTRE[0]
        # Push north along the wall: away from the dead corner beside the goal.
        start_y = max(SIDE_ESCAPE_MIN_Y, float(ball[1]) - SIDE_RUNUP)
        approach_x = SIDE_DESCENT_X[1] if east else SIDE_DESCENT_X[0]
        # Pelvis on, or just wall-side of, the ball line: contact then rolls it off the wall.
        # A ball beside the goal but off the wall is pushed north and towards the field centre.
        slant = BESIDE_GOAL_SLANT if beside_goal_ball(ball) else 0.
        offset = .05 + slant * (float(ball[1]) - start_y)
        stand_x = (min(SIDE_ESCAPE_X[1] - .1, float(ball[0]) + offset) if east
                   else max(SIDE_ESCAPE_X[0] + .1, float(ball[0]) - offset))
        self.log(f'[mission 6] side wall escape: ball ({ball[0]:.2f},{ball[1]:.2f}) via ({stand_x:.2f},{start_y:.2f})')
        if not self._goto(approach_x, start_y, tolerance=.3, timeout=25.):
            return ball
        if not self._goto(stand_x, start_y, tolerance=.16, timeout=12., speed=.28):
            return ball
        aim = ball + np.array([(1. if east else -1.) * (BESIDE_GOAL_CONTACT if slant else 0.), 0.])
        displacement = aim - np.array(self._pose()[:2])
        distance = float(np.linalg.norm(displacement))
        if not (.48 <= distance <= 1.8 and displacement[1] > .45
                and abs(displacement[0]) < .35 + slant * displacement[1]):
            self.log('[mission 6] side wall escape: no run-up behind the ball')
            return ball
        direction = displacement / distance
        self._face(math.atan2(direction[1], direction[0]), timeout=8.)
        at_goal = self._push(direction, distance + NUDGE_THROUGH, .36,
                             x_limits=SIDE_PUSH_X, y_field=SIDE_ESCAPE_MIN_Y - .1)
        if slant:
            time.sleep(BESIDE_GOAL_SETTLE_S)
        return self._observe_after_push(ball, direction, at_goal)

    def _wall_kick(self, ball, direction, stand):
        """Ball near a wall: the stand-off point is inside the camera blind
        zone. Observe from a diagonal view point, then walk the short way to
        the stand-off point and kick on that fresh observation."""
        self.stats['blind_pushes'] += 1
        view = self._viewpoint(ball, direction)
        if view is not None:
            self.log(f'[mission 6] wall case: view from ({view[0]:.2f},{view[1]:.2f})')
            self._go_behind(ball, direction, view)
            here = np.array(self._pose()[:2])
            self._face(math.atan2(*(ball-here)[::-1]), timeout=10.)
            fresh = self._observe(3., prior=ball, gate=1.2)
            if fresh is None:
                self.stats['reacquisitions'] += 1
                return self._acquire()
            ball = fresh
            direction, stand, _ = self._plan(ball)
        # Near the north wall the shared Navigator stalled for ~40 s trying to
        # reach the stand-off point within 0.10 m (11/29 dev runs). Arrive
        # loosely, then aim the kick through the observed ball when that line
        # still enters the goal mouth.
        self._go_behind(ball, direction, stand, tolerance=.2, timeout=25.)
        here = np.array(self._pose()[:2])
        through = unit(ball-here)
        if kick_enters_goal(ball, through):
            direction = through
        self._face(math.atan2(direction[1], direction[0]), timeout=10.)
        here = np.array(self._pose()[:2])
        cross = float(np.cross(direction, here-ball))
        if abs(cross) > .06:      # put the pelvis back on the ball line
            self._goto(*(ball-direction*float(np.dot(ball-here, direction))), tolerance=.1, timeout=8.)
            self._face(math.atan2(direction[1], direction[0]), timeout=8.)
        here = np.array(self._pose()[:2])
        ahead = max(float(np.dot(ball-here, direction)), 0.)
        self.log(f'[mission 6] wall kick {ahead+DRIBBLE_SEGMENT:.1f} m, ball ({ball[0]:.2f},{ball[1]:.2f}) {ahead:.2f} m ahead (blind)')
        return self._observe_after_push(ball, direction, self._push(direction, ahead+DRIBBLE_SEGMENT))

    def _wait_for_localization(self, seconds=8.):
        self.nav.stop()
        until = min(self.deadline, time.monotonic()+seconds)
        while time.monotonic() < until:
            self.nav.localizer.update()
            if not self.nav.localizer.stale:
                return True
            time.sleep(.1)
        return False

    # --------------------------------------------------------------------- run
    def _restart_after_respawn(self, exc):
        """Forget the ball and re-enter the pitch after a public respawn.

        Returns False when no restart is left (the runner ends the whole run
        after the third respawn anyway) or the localizer does not recover."""
        self.stats['respawn_restarts'] += 1
        self._run_respawn_count = self.respawn_count
        if self.stats['respawn_restarts'] > RESPAWN_RESTARTS:
            return False
        self.deadline += RESPAWN_EXTENSION
        self.log(f'[mission 6] {exc}; restart {self.stats["respawn_restarts"]}/{RESPAWN_RESTARTS} '
                 'from the public start pose')
        # The last pre-respawn pose can still look fresh for ~1 s. Accept only a
        # pose re-anchored near the published respawn point (16, 11).
        self.nav.stop()
        until = min(self.deadline, time.monotonic()+RESPAWN_RELOCALIZE)
        while time.monotonic() < until:
            x, y, _ = self.nav.localizer.update()
            if not self.nav.localizer.stale:
                if math.hypot(x-RESPAWN_POSE[0], y-RESPAWN_POSE[1]) < 1.5:
                    return True
            time.sleep(.1)
        return False

    def _can_give_up(self):
        """A deliberate respawn needs the kick policy (it drives the joints)
        and a restart left."""
        return getattr(self, 'kick', None) is not None and self.stats['respawn_restarts'] < RESPAWN_RESTARTS

    def _give_up(self, ball):
        """After rejecting ``ball`` as unreachable: fall over on purpose for a
        new ball placement? At once for an unrecoverable spot, else when the
        same spot was rejected GIVE_UP_REPEATS times."""
        if not self._can_give_up() or near_corner_flag(ball):
            return False
        repeats = sum(1 for spot in self._rejected
                      if math.hypot(spot[0]-ball[0], spot[1]-ball[1]) < GIVE_UP_SAME_M)
        return unrecoverable(ball) or repeats >= GIVE_UP_REPEATS

    def _deliberate_respawn(self, ball, reason='unreachable'):
        """Collapse and wait for the public respawn. True once respawned."""
        self.stats['deliberate_respawns'] = self.stats.get('deliberate_respawns', 0) + 1
        where = 'unknown' if ball is None else f'({ball[0]:.2f},{ball[1]:.2f})'
        self.log(f'[mission 6] giving up ({reason}, ball {where}): falling over for a new ball '
                 f'placement and a fresh localizer start (+30 s)')
        before = self.respawn_count
        self.nav.stop()
        try:
            self.kick.collapse(log=self.log)
        except RuntimeError as exc:
            self.log(f'[mission 6] collapse failed: {exc}')
        until = time.monotonic() + GIVE_UP_WAIT_S
        while time.monotonic() < until and self.respawn_count == before:
            time.sleep(.1)
        if self.respawn_count == before:
            self.log('[mission 6] no respawn after the collapse; playing on')
            return False
        return True

    def _enable_localizer_respawn_guard(self):
        """Ask the localizer for its post-respawn scan guards (skip the first
        scans while the G1 settles, retry low-floor-support inits). They are
        off for Missions 1-5; this mission falls on purpose (and after a
        missed kick), so it needs them. Latched: never turned off again, a
        respawn may race the end of a run."""
        try:
            if getattr(self, '_respawn_guard_pub', None) is None:
                from std_msgs.msg import Bool
                from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
                self._respawn_guard_pub = self.create_publisher(
                    Bool, LOCALIZER_RESPAWN_GUARD_TOPIC,
                    QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                               durability=DurabilityPolicy.TRANSIENT_LOCAL))
                self._respawn_guard_msg = Bool(data=True)
            self._respawn_guard_pub.publish(self._respawn_guard_msg)
        except Exception as exc:          # optional: the mission runs without it
            self.log(f'[mission 6] localizer respawn guard not sent: {type(exc).__name__}: {exc}')

    def run(self) -> MissionResult:
        self._run_respawn_count = self.respawn_count
        self.deadline = time.monotonic()+BUDGET
        self.last_rel = None
        self.stats = {'observed_frames': 0, 'pushes': 0, 'blind_pushes': 0, 'reacquisitions': 0,
                      'cycles': 0, 'localization_waits': 0, 'unseen_after_goal_push': 0,
                      'respawn_restarts': 0, 'goal_confirmed_after_push': 0,
                      'turn_aligns': 0}
        ball = None
        entered = False
        self._rejected = []
        stuck = 0
        try:
            self.begin_mission(6, timeout=15.)
            self._enable_localizer_respawn_guard()
            self._check_run()
            self.kick = None
            policies = getattr(self, 'policies', None) or {}
            if 'kick' in policies and os.environ.get('RAI_M6_KICK', '1') != '0':
                self.kick = kick_policy.KickPolicy(self, policies['kick'])
                self.log(f'[mission 6] kick policy {policies["kick"].name} loaded')
            self.nav = Navigator(self, None)
            self.sensor = RGBD(self, self.nav)
            self.keeper = None
            if self.kick is not None and os.environ.get('RAI_M6_KEEPER_TIMING', '1') != '0':
                try:
                    self.keeper = keeper_timing.KeeperTracker(self)
                except Exception as exc:     # timing is optional; kicking still works
                    self.log(f'[mission 6] keeper tracker unavailable: {exc}')
            while not self._expired():
                if self.stats.get('kick_goal_assumed'):
                    return self.result(note='kick taken as scored after one look',
                                       ball_xy=None if ball is None else np.round(ball, 3).tolist(),
                                       **self.stats)
                if ball is not None and (in_goal(ball) or self.stats.get('back_net_goal_confirmed')):
                    self.log(f'[mission 6] ball observed inside goal ({ball[0]:.2f},{ball[1]:.2f})')
                    return self.result(ball_xy=np.round(ball, 3).tolist(), **self.stats)
                try:
                    if not entered:
                        if not self._enter_pitch():
                            return self.result(error='Could not enter soccer field', **self.stats)
                        entered = True
                    if ball is None:
                        started = time.monotonic()
                        try:
                            fresh = self._acquire(from_entry=True)
                        finally:
                            used = round(time.monotonic() - started, 2)
                            self.stats.setdefault('initial_search_seconds', []).append(used)
                            self.log(f'[mission 6] initial search: {used:.2f} s')
                        if fresh is None:
                            return self.result(error='Ball not found from any vantage point', **self.stats)
                        self.log(f'[mission 6] acquired ball ({fresh[0]:.2f},{fresh[1]:.2f})')
                        ball = fresh
                        continue
                    # 12/16 r1/r2 goal-side-east: one more push lost sight of a ball
                    # against the east wall for 340 s, or the localizer low beside the goal.
                    if unrecoverable(ball) and self._can_give_up() and not near_corner_flag(ball) and \
                            self._deliberate_respawn(ball, 'unrecoverable spot'):
                        raise RespawnRestart('deliberate respawn')
                    self.stats['cycles'] += 1
                    pushes_before = self.stats['pushes']
                    started = time.monotonic()
                    cycle_result = {'cycle': self.stats['cycles'], 'ball_y': round(float(ball[1]), 3)}
                    try:
                        fresh = self._cycle(ball)
                        if fresh is not None:
                            cycle_result['next_ball_y'] = round(float(fresh[1]), 3)
                    finally:
                        cycle_result['seconds'] = round(time.monotonic() - started, 2)
                        self.stats.setdefault('cycle_timings', []).append(cycle_result)
                except RespawnRestart as exc:
                    if not self._restart_after_respawn(exc):
                        return self.result(error=str(exc), restart_required=True, **self.stats)
                    ball, entered = None, False
                    continue
                except RuntimeError as exc:
                    if 'Stale localization' not in str(exc):
                        raise
                    self.stats['localization_waits'] += 1
                    self.log(f'[mission 6] {exc}; waiting for the localizer')
                    if not self._wait_for_localization():
                        # 12/16 r2: lost low beside the goal, the run ended at 310 s.
                        # A respawn re-anchors the localizer at (16, 11).
                        # Not with the ball last seen at the goal mouth: it may be scored.
                        near_goal = ball is not None and POST_X[0] < ball[0] < POST_X[1] \
                            and ball[1] < GOAL_LINE_Y + 1.5
                        if self._can_give_up() and not near_goal and \
                                self._deliberate_respawn(ball, 'localization lost'):
                            if not self._restart_after_respawn(RespawnRestart('deliberate respawn')):
                                return self.result(error='deliberate respawn: no restart', **self.stats)
                            ball, entered = None, False
                            continue
                        return self.result(error=str(exc), **self.stats)
                    continue
                if fresh is None and self.stats.get('kick_goal_assumed'):
                    continue
                if fresh is None:
                    if self.stats['unseen_after_goal_push']:
                        self.log('[mission 6] ball not visible after a dribble into the goal mouth; ending')
                        return self.result(note='ball not re-observed after goal-mouth dribble', **self.stats)
                    return self.result(error='Ball lost', **self.stats)
                # The same estimate cycling without any push is not a ball the
                # robot can reach (12/11 dev-south-east: a corner-flag
                # detection at (5.86, 10.20) for 17 cycles). Reject it and search.
                same = float(np.linalg.norm(fresh - ball)) < .2
                stuck = stuck + 1 if same and self.stats['pushes'] == pushes_before else 0
                if stuck >= STUCK_CYCLES:
                    self.log(f'[mission 6] rejecting unreachable estimate ({ball[0]:.2f},{ball[1]:.2f})')
                    self._rejected.append((float(ball[0]), float(ball[1])))
                    self.stats['rejected_estimates'] = len(self._rejected)
                    stuck = 0
                    if self._give_up(ball) and self._deliberate_respawn(ball):
                        if not self._restart_after_respawn(RespawnRestart('deliberate respawn')):
                            return self.result(error='deliberate respawn: no restart', **self.stats)
                        ball, entered = None, False
                        continue
                    fresh = self._acquire()
                    if fresh is None:
                        return self.result(error='Ball lost', **self.stats)
                ball = fresh
            return self.result(error='Time budget exhausted; referee decides success',
                               ball_xy=None if ball is None else np.round(ball, 3).tolist(), **self.stats)
        except Exception as exc:
            return self.result(error=f'{type(exc).__name__}: {exc}',
                               restart_required=self.respawn_count != self._run_respawn_count,
                               **getattr(self, 'stats', {}))
        finally:
            self.stop()
            flush = getattr(getattr(self, 'sensor', None), 'flush', None)
            if flush is not None:
                try:
                    flush()
                except (OSError, ValueError) as error:
                    self.log(f'[mission 6] could not save observation trace: {error}')


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission6))
