# M4 single-location GPU controller — 2026-12-13

M4 passed 18/18 OMEN simulator trials below 20 seconds: 11.54–18.61 s,
mean 15.43 s. All 54 room labels and classroom deliveries were correct, with
zero respawns. This includes six room permutations, six actual M3→M4 handoffs
(12.88–17.97 s), and six standalone repeats. This is finite simulator evidence.

The controller takes two fresh middle/south doorway views from one corridor
position, uses frozen SmolVLM-500M GPU features with a small trained ridge head,
and follows a direct guarded route into the classroom. A third view is required
if the assignment margin is below 0.20. Room crops use the public camera optical
transform at the exact image timestamp. No runtime scenario/referee answers are
read. Training layouts were 0/3/4; layouts 1/2/5 were held out. The saved-image
audit passed 19/19 held-out two-view assignments.

## Configuration

The GPU controller activates when HAIC_VLM_PYTHON is set and
HAIC_M4_SINGLE_LOCATION is not 0. Without that worker setting, the previous
CPU M4 controller remains selected. HAIC_M4_SINGLE_LOCATION=0 selects the CPU
path explicitly. The same selector starts the scan-stamped localizer bundled
as m4_localizer_node; this avoids applying its behavior to ordinary CPU runs.

The simulator environment remains unchanged. Point HAIC_VLM_PYTHON at a Python
environment with CUDA-capable torch, transformers and the existing local
custom/models/SmolVLM-500M-Instruct weights. Verified worker versions:
torch 2.7.1+cu128, torchvision 0.22.1+cu128, transformers 4.57.6,
numpy 2.4.6, pillow 13.0.0, safetensors 0.8.0.

On OMEN, source the existing GPU workaround:
  /home/aril/rai-worktrees/hskim-nvidia-580.178.04.aAtsM4/use_isolated_nvidia.sh
Set HAIC_VLM_PYTHON to:
  /home/aril/rai-worktrees/ys-m4-50s-20261211/gpu-worker-env/bin/python

The simulator itself may retain CUDA_VISIBLE_DEVICES='' for its CPU walking
policy; the separate VLM worker enables CUDA device 0. Set MUJOCO_GL=egl.
Set HAIC_MAP_CORRECTION=0, as in the validation environment.
HAIC_M4_CAPTURE_DIR is optional; when supplied, raw camera images are saved there.
No model weights or large dependencies are added to Git.

custom/robot.yaml raises command ceilings to vx=1.0, vy=0.4, wz=1.0,
matching the tested gait limits. Other controllers retain their own requested
speeds. Scan freshness, crop framing, public respawn invalidation, doorway
clearance and stopped final-pose checks remain enforced.

The small room_head.npz SHA-256 is:
c14a7a9626805d31bae13187998248f8a551741cdf3f60a3e03ce59cd5559479

Official evidence is in the adjacent results JSON. The full original tests and
training evidence remain in /home/aril/rai-worktrees/ys-m4-50s-20261211.
The publication changes module names, dispatch and optional image output only;
the full latest-mission integration run is recorded separately after publication.

## Full latest-mission integration follow-up

The subsequent continuous 1→2→3→4→5→6 run passed all six missions, but M4 took
20.69 seconds after an extra camera realignment and M6 had one fall/respawn.
The score total was 569.72 seconds, including the 30-second penalty.
The earlier 18/18 sub-20-second result remains valid for those isolated trials;
it is not a guarantee for every longer mission history. See the adjacent
ys_m4_full_latest_20261213 report and evidence JSON for exact times and branches.
