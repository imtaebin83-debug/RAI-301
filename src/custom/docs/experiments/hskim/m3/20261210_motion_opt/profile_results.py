"""Evaluate official completion and compare controller timing by motion type."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
records = {}
for variant in ("baseline", "corner", "straight", "combined", "check"):
    attempts = list((root / variant / "evaluation").glob("web_m3_shuffle_*/run_status.json"))
    if not attempts:
        continue
    assert len(attempts) == 1, attempts
    status = attempts[0]
    verdict_files = list(status.parent.glob("run_[0-9]*.json"))
    if not verdict_files:
        continue
    raw, = verdict_files
    doc = json.loads(raw.read_text())
    plan, = doc["run"]["plans"]
    assert plan["expected"] == plan["missions"] == [1, 2, 3] and plan["matches_expected"]
    m3 = next((m for m in doc["missions"] if m["mission"] == 3), {})
    data = m3.get("data", {})
    judge = m3.get("referee", {})
    timings = data.get("segment_timings", [])
    course = [p for p in timings if p["kind"] != "entry"]
    long_legs = [p for p in course if p["kind"] in {"strip", "exit"}][1:]
    passed = (
        m3.get("verdict") == "PASS" and judge.get("crossed") and judge.get("in_exit_zone")
        and doc["total"]["respawns"] == 0 and data.get("route_waypoints_completed") == 12
    )
    records[variant] = {
        "official_missions": [(m["mission"], m["verdict"], m["seconds"]) for m in doc["missions"]],
        "passed": passed,
        "m3_s": m3.get("seconds"),
        "course_s": round(sum(p["wall_s"] for p in course), 3),
        "turn_s": round(sum(p["turn_command_s"] for p in course), 3),
        "long_translation_s": round(sum(p["translation_command_s"] for p in long_legs), 3),
        "long_legs_s": round(sum(p["wall_s"] for p in long_legs), 3),
        "respawns": doc["total"]["respawns"],
        "folder": str(raw.parent),
        "judge": judge,
    }
print(json.dumps(records, ensure_ascii=False))
if "--combined-if-better" in sys.argv:
    b, c, s = (records.get(i, {}) for i in ("baseline", "corner", "straight"))
    useful = all(v.get("passed") for v in (b, c, s)) and c["turn_s"] < b["turn_s"] and s["long_translation_s"] < b["long_translation_s"]
    raise SystemExit(0 if useful else 2)
