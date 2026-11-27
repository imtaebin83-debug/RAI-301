# M3 entrance RGB-D trial

- Date: 2026-11-27 (KST)
- Base: `origin/main` at `56f307d84934d3efc0076fa58a963ad9eb2204b2`
- Worktree branch: `opt/m3-hskim-20261127`
- Code under test: current worktree `src/custom/mission_3/mission_3.py`
- Start condition: explicit public Mission 3 entrance spawn `(13.75, 20.125, 180°)`; the matching `HAIC_INITIAL_POSE` seed is required because `begin_mission(3)` does not move the robot.
- Temporary config snapshot: `run_config.yaml`; repository `main_config.yaml` remains unchanged.
- Runtime: Conda `haic_rai301_v2`, ROS 2 Humble. Before launch, set `HAIC_ROOT` and the source path in `PYTHONPATH` to this worktree; the environment activation hook otherwise points at `/home/aril/RAI-301/src`.
- Launch path: official `main.py` runner under `/tmp/rai-gpu-simulator.lock`; run is standalone at the course entrance, not a previous-mission continuous run.

## Candidate measurements

- Densified route: 77 movement/check segments, maximum segment length 0.75 m.
- Synthetic floor-profile check: five supported 0.30 m bins passed; zero points in the middle bin stopped the profile.
- Python compile and `git diff --check`: passed.

## Simulator result

Pending. No candidate simulator process was launched because another team’s all-missions evaluation held the shared GPU lock. Retry only after the lock is free. Record official referee JSON, result, elapsed time, falls/respawns, last waypoint, floor samples, and stopping reason here.
