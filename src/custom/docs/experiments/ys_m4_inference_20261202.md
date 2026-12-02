# Mission 4 native CPU bfloat16 inference — December 2, 2026

## Decision and implementation

Validated as an **opt-in Mission 4 speed improvement on OMEN**. No observed decline
in M4 assignment accuracy or simulator success in this sample. This does not establish
an unchanged statistical failure rate or certify the full six-mission system.

Branch `opt/m4-inference-ys-20261202`, runtime commit `26f8443`, based on `7a594a2`.
The rejected speculative-walking change is not included. No push or merge performed.
Worktree: `/home/aril/rai-worktrees/ys-m4-inference-20261202`.

Set `HAIC_VLM_PRECISION=bfloat16` on the simulator launch to opt in. The default is
`float32`; explicitly setting `HAIC_VLM_PRECISION=float32` restores the reference
precision. Native `avx512_bf16` or `amx_bf16` support is required; otherwise the
loader uses float32. Unknown settings fail explicitly. No packages were installed.

Only `custom/vlm.py` and a new Mission 4 precision test changed. The model checkpoint,
prompt, candidate descriptions, neutral-image calibration, thresholds, navigation,
localizer, robot.yaml and other mission controllers are unchanged. Weights and
floating image inputs use bfloat16; token IDs and masks retain integer types.
Log-softmax and likelihood summation remain float32. Each worker computes its own
neutral calibration using the selected precision. Observations record precision.

Environment: existing haic_rai301_v2, torch 2.14.1+cpu, AMD Ryzen AI 7 350 with
native AVX512 BF16. Same persistent lower-priority CPU worker, first-view 4 threads,
second/final views 8 threads. No GPU inference or new CUDA environment.

## Speed

Same-image isolated probe at 8 threads: float32 6.51–6.53 s vs bfloat16 3.61 s
per warmed image (about 45% faster). First image includes neutral calibration:
13.03 s vs 7.20 s. At 4 threads: about 14.4 s vs 6.6 s per warmed image.

Live simulator inference, eight-thread observations: median **8.77 → 5.05 s**,
about **42% faster**. Float32: 8 observations from five baseline M4 runs earlier
the same day; bfloat16: 16 observations from ten M4 validation runs. These are
unpaired image samples under simulator load, so use the isolated probe for a
same-image timing comparison. Camera and navigation variation affect mission time.

Five layouts with fresh same-day float32 baselines averaged 94.14 → 88.54 s
(~5.6 s faster). This is one run per layout and not a competition-wide estimate.

## Saved-image accuracy

45 of the 53 saved current-scorer surveys still had all three original images:
135 images across all six room arrangements. All available complete surveys were
included. Float32 comparisons use the recorded calibrated scores; bfloat16 recomputes
from the original pixels, with image hashes saved. The isolated probe reruns both
precisions on three identical images. No thresholds were tuned against this set.

- Full three-room assignment: 45/45 correct for both.
- Independent room labels: 95/135 (70.4%) → 108/135 (80.0%).
- Across both possible visiting directions: baseline 34 correct early decisions;
  candidate 33 correct early decisions, zero wrong early decisions.
- One previously accepted early decision falls back to the full survey because an
  older cafeteria image is labelled medical. Full assignment is still correct.
  Record: /tmp/ys-m2-m4-opt-live-1124/after-cone/record.json, south-to-north direction.

These are regression surveys from similar viewpoints, not an independent held-out
perception dataset. Numeric scores do change; only the measured decisions/accuracy
are claimed preserved or improved.

## Simulator validation

Candidate M4: **12/12 PASS**. All candidate runs had zero respawns; all M4 runs had zero pose recoveries.

| Run | M4 seconds | Early decision | Result |
|---|---:|---|---|
| sim_after-cone_0 | 79.82 | False | PASS |
| sim_from-south-m1-b_0 | 72.76 | True | PASS |
| sim_from-south-m1-c_0 | 75.00 | False | PASS |
| sim_from-south-m1_0 | 52.14 | True | PASS |
| sim_rooms-0_0 | 113.99 | False | PASS |
| sim_rooms-1_0 | 76.55 | True | PASS |
| sim_rooms-2_0 | 101.28 | False | PASS |
| sim_rooms-3_0 | 81.15 | False | PASS |
| sim_rooms-4_0 | 63.09 | True | PASS |
| sim_rooms-5_0 | 87.80 | False | PASS |

Ten dedicated runs cover all six room layouts, three M1→M4 south-start variants,
and M2→M4. Two further candidate M4 appearances are full-chain runs. All original
classification acceptance rules and motion safety gates remain enabled.

## Full-chain control and repeats

| Run | Passed missions | M4 seconds | Total seconds | Failed missions |
|---|---:|---:|---:|---|
| chain_control_bfloat16_0 | 5/6 | 78.41 | 814.81 | 6 |
| chain_control_float32_0 | 5/6 | 87.05 | 826.93 | 6 |
| full_chain | 5/6 | 79.95 | 813.38 | 6 |

The initial bfloat16 chain and the float32 control both failed Mission 6 at its
420 s budget with the ball short of the goal. All their M1–M5 missions passed,
with zero respawns. M6 is unchanged and does not import the room VLM scorer.
This reproduces a downstream failure under reference precision; it does not prove
all timing interactions impossible. No M6 fix was attempted because that mission
belongs to another owner. Full-chain reliability remains an integration concern.

## CPU checks and evidence

248 tests passed: 57 Mission 4 (including four new precision/fallback tests),
113 shared, 22 Mission 2, 56 Mission 5. Existing tests emit an unclosed-file
ResourceWarning; no final test failures. All simulator jobs respected the shared
lock and ran detached on the pinned candidate. No teammate job was stopped.

Files alongside this report: probe.json, replay_bf16.json, accuracy_summary.json,
timing_comparison.json, simulation_summary.json and candidate.patch. Scripts live
in ChatGPT/scripts/ys-m4-inference-20261202/. Raw images and simulator logs remain
on OMEN under the experiment worktree's experiments/ys/inference-20261202/.
No bulky local clone or model copy was created.

For continuation, use the pinned candidate and the explicit precision setting.
The original working branch, integration and main remain unchanged by this task.
Keep float32 available as the immediate fallback. Additional varied viewpoints
and repeated competition-order runs would strengthen the reliability evidence.
