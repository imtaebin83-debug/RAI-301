# Mission 6 standing kick: training code

Produces `custom/mission_6/kick_policy.onnx`, which `custom/mission_6/kick.py` runs.
It is trained with PPO (rsl_rl) in MJLab, using the official G1 29-DoF model, PD gains,
and physics (dt 0.002, decimation 10). The ball uses the official contact settings:
condim 6, priority 1, and friction 0.62/0.02/0.01.

## Files

| File | Purpose |
|---|---|
| `kick_env.py` | Environment, observations, and rewards. This is the final-stage (run5) version. |
| `train_kick.py` | Training entry point. Run it from an empty output directory. Writes `iteration_*/checkpoint.pt` and `kick_policy.onnx`. |
| `contract.py` | Joint order, default pose, and action scale, pinned from the official walking-policy loader. |
| `eval_official.py` | Replays an onnx policy on CPU with the official MuJoCo physics, using an 8 ms command delay (`--latency 4`) and IMU-integrated gravity. Reports falls, ball travel, and body yaw. |
| `stages/` | The `kick_env.py` versions used by the earlier training stages. |

## How the deployed policy was trained

The policy was trained in three stages. Each stage resumes from the previous stage's checkpoint, and the same seed (7) is used throughout.

1. **Stage 1 (`stages/kick_env_stage1_run1.py`):**
   - Trained from scratch with 1024 envs.
   - The run was stopped at iteration 1000.
2. **Stage 2 (`stages/kick_env_stage2_run4.py`):**
   - `--resume <stage1>/iteration_01000/checkpoint.pt --iterations 1500`.
   - Adds random command delay (0–8 physics steps), plus foot-to-ball and ball-direction shaping.
   - Iteration 2000 was kept.
3. **Stage 3 (`kick_env.py`):**
   - `--resume <stage2>/iteration_02000/checkpoint.pt --iterations 1000`.
   - Iteration 2250 was kept. **This is the deployed policy.**

Example invocation:

```
cd <empty dir>
PYTHONPATH=<this dir> python -u <this dir>/train_kick.py --iterations 1000 --envs 1024 \
    --resume <stage2>/iteration_02000/checkpoint.pt
```

## Official-physics check of the deployed policy

The deployed policy was checked with `eval_official.py --trials 40 --latency 4`:

- **Falls:** 0/40.
- **Ball travel:** 35/40 trials kicked the ball 3 m or more.
- **Ball heading:** depends on where the ball starts. It is fitted in `kick.heading_offset`, with a residual std of 9°.

## Known limitation: the kick spins the robot

The kick turns the pelvis by about 120°, at up to 400°/s or more. Later runs that penalised this rotation made the policy stop kicking:

- Bounded yaw reward, resumed from stage 3: no falls, but under 20° of rotation only when the kick was gone.
- Retraining from scratch with the yaw reward: never kicked 3 m.

Instead, Mission 6 asks the LiDAR localizer to pause during the kick by publishing `/custom/localizer_hold`. After the pause, the localizer re-registers using the gyro rotation (see `Localizer.hold`).
