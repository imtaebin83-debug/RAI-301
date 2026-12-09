"""Evaluate nominal route centerlines against public simulator floor geometry."""

import ast
import itertools
import json
import sys
from pathlib import Path

import yaml
from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union

source = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(source))
from ros2_bridge.tools.cliff_course import GAP_WIDTHS, pieces

module = ast.parse((source / "custom/mission_3/mission_3.py").read_text())
mission = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "Mission3")
course = next(
    ast.literal_eval(node.value)
    for node in mission.body
    if isinstance(node, ast.Assign)
    and any(isinstance(target, ast.Name) and target.id == "COURSE" for target in node.targets)
)
room = box(5.5, 10.75, 13.0, 20.75)
track = LineString(course).intersection(room)


def measure(order):
    floor = unary_union(
        [box(x0, y0, x1, y1) for _, (x0, x1, y0, y1), _ in pieces(order)]
    )
    off_floor = track.difference(floor)
    anchors = [list(point) for point in course if room.covers(Point(point)) and not floor.covers(Point(point))]
    return {
        "order": list(order),
        "centerline_over_gap_m": round(off_floor.length, 4),
        "anchors_over_gap": anchors,
    }


configs = Path(__file__).resolve().parent
checks = {"stock": measure(GAP_WIDTHS)}
for name in ("development_309", "evaluation_1309"):
    order = yaml.safe_load((configs / f"{name}.yaml").read_text())["gap_order"]
    checks[name] = measure(order)
all_orders = [measure(order) for order in itertools.permutations(GAP_WIDTHS)]
checks["all_orders"] = len(all_orders)
checks["orders_with_centerline_over_gap"] = sum(record["centerline_over_gap_m"] > 0 for record in all_orders)
checks["orders_with_anchors_over_gap"] = sum(bool(record["anchors_over_gap"]) for record in all_orders)
checks["method"] = (
    "Evaluation-only 2D intersection of fixed course centerline and modeled floor pieces; "
    "no robot footprint, pose uncertainty or controller behavior."
)
print(json.dumps(checks, ensure_ascii=False, indent=2))
