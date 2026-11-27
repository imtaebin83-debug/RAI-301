# M3 RGB-D floor-gating trials

- Date: 2026-11-27 (KST)
- Base: `origin/main` at `56f307d84934d3efc0076fa58a963ad9eb2204b2`
- Worktree: `/home/aril/rai-worktrees/hskim-m3-20261127`
- Branch: `opt/m3-hskim-20261127`
- Candidate implementation commit: `4f02c92` (the report-only follow-up commit records this status).
- GitHub publication: direct `git push` was attempted and stopped with `could not read Username for 'https://github.com'`; this branch currently exists only on the GPU host/local clones.
- Runtime file: `src/custom/mission_3/mission_3.py`
- Matched start: public entrance spawn `(13.75, 20.125, 180°)` using both temporary simulator config and `HAIC_INITIAL_POSE`; `begin_mission(3)` does not move G1.
- Scenario/referee: repository `scenarios/default.yaml`, official `main.py` runner; no referee ground-truth publication to mission code, `/odom`, pose reset, randomization, or forced respawn.
- Runtime: Conda `haic_rai301_v2`, ROS 2 Humble. `HAIC_ROOT`, `PYTHONPATH`, and cwd were set to this worktree because the activated environment otherwise points at `/home/aril/RAI-301/src`.
- Config snapshot: `run_config.yaml`; tracked `main_config.yaml` was not changed.

## Matched baseline

- Worktree: detached `/home/aril/rai-worktrees/hskim-m3-baseline-20261127` at `e6ce01b` (before the RGB-D gate).
- Official result: FAIL, 235.75 s, 0 falls, 0 respawns; referee pelvis `(12.275, 11.026, 0.205)`, outside the exit zone and not across the exit threshold.
- Stop cause: localizer rejected two sensor reanchors and reached its two-per-30-second recovery limit; the mission then reported stale localization.
- JSON: `baseline_run_20261127-134438.json`.

## Candidate runs

All candidate runs used the same entrance spawn, scenario, and official referee. None passed. “Route waypoints completed” is diagnostic only and is not an official success measure.

| Result JSON | Candidate | Official outcome | Progress and stop reason |
|---|---|---|---|
| `candidate_run_20261127-134948.json` | Initial RGB-D gate, 0.75 m waypoint spacing | FAIL, 1.68 s; 0 falls/respawns | Stopped before moving because no fresh synchronized RGB-D frame was available at startup. Follow-up captures identified camera TF/timestamp startup delay and floor visibility beginning around 2.5 m. |
| `candidate_run_20261127-142045.json` | RGB-D floor range 2.5–4.0 m, 0.75 m waypoint spacing; 77 segments | FAIL, 244.51 s; 0 falls/respawns | Completed 60 route segments, last target `(7.345, 13.4)`, referee pelvis `(8.458, 14.238, -0.61)`. The localizer rejected reanchors #1 and #2, hit its recovery limit, and stopped publishing a fresh pose. |
| `candidate_run_20261127-142846.json` | Same far-field gate, waypoint spacing increased to 1.5 m; 46 segments | FAIL, 60.42 s; 0 falls/respawns | Completed 10 segments; stopped at target `(9.25, 18.9)` when the 2.5–4.0 m bins had no support. The frame's broad diagnostic showed measured floor mainly in the 0.5–1.5 m range. One localization reanchor was rejected; the two-reanchor cap was not reached. |

The 0.75 m candidate did not reach the exit within the run and suffered the same localization hard stop as baseline. The 1.5 m candidate moved more quickly through the first course row, but its fixed far-field profile was too strict after a turn. The current unvalidated code retains the 1.5 m route spacing and adds a conservative near-field profile: four consecutive 0.3 m bins, beginning within 0.8 m, must confirm support at least 0.1 m beyond the next target. The shared localization limitation still requires the M1/integration owner's work; details are in `../DEPENDENCY_REQUEST.txt`.

## Current code checks

- `python -m py_compile custom/mission_3/mission_3.py`: PASS in `haic_rai301_v2` + ROS 2 Humble.
- Route geometry check: 46 movement/check segments; maximum target spacing 1.467 m.
- Synthetic bin checks: three contiguous far bins pass; a missing middle bin fails. Near-field target horizon check passes at 2.0 m support for a 1.76 m target distance and fails when the 0.1 m margin is not met.
- `git diff --check`: PASS after newline normalization in the GPU worktree.
- No common localization, navigation, runner, referee, scenario, or simulator files changed.

## Launch command

The tested standalone launcher uses the explicit public entrance start and the temporary config, under the shared simulator lock:

```bash
source /home/aril/miniconda3/etc/profile.d/conda.sh
conda activate haic_rai301_v2
source /opt/ros/humble/setup.bash
SRC=/home/aril/rai-worktrees/hskim-m3-20261127/src
export HAIC_ROOT="$SRC"
export PYTHONPATH="${PYTHONPATH/\/home\/aril\/RAI-301\/src/$SRC}"
cd "$SRC"
flock -n -E 75 /tmp/rai-gpu-simulator.lock env \
  HAIC_INITIAL_POSE=13.75,20.125,180 MUJOCO_GL=egl \
  "$CONDA_PREFIX/bin/python" main.py \
  --config /tmp/rai-m3-entry-20261127.yaml --missions 3 --no-wait
```

## Remaining validation

The near-field profile change has passed compile and synthetic checks but has not yet had an official simulator run. The last attempt could not acquire `/tmp/rai-gpu-simulator.lock`; another team's GPU workload held it. Do not stop or control that process. Once the lock is free, rerun the exact command above, copy the official JSON here, and record PASS/FAIL, elapsed time, falls/respawns, completed segments, final referee position, and any localizer messages. Also run a separate previous-mission/continuous-start trial; the entrance-spawn tests do not establish that case.
