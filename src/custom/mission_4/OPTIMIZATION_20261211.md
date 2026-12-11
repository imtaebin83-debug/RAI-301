# Middle-first M4 survey — December 11, 2026

Observe the middle doorway first, then the end nearer the initial pose. Keep the original non-medical two-room rule and additionally accept a unique two-view assignment with score gap >=8; otherwise capture the third view. Room-entry speed is 0.60 m/s and target x=19.0, inside the published classroom zone. Original model, image resolution, turn speed, freshness and respawn guards are retained.

## Validation and limits

The retained candidate passed all six room permutations with zero respawns: 39.30, 40.57, 61.65, 75.79, 59.53, 77.14 seconds (mean 59.00). An additional continuous M3→M4 run passed M4 in 41.35 seconds with 3/3 labels correct and zero respawns. These are seven development trials, not a reliability guarantee or a universal sub-50-second result.

Tests used official simulator a12f99d, the integrated c419654 runtime on OMEN, the isolated NVIDIA workaround, and HAIC_VLM_PRECISION=bfloat16. Main has older shared navigation/localization than that integrated runtime; the exact resulting main combination has not been simulator-tested. Default precision remains float32.

The new threshold was selected from 45 older surveys: of 135 view pairs, unrestricted two-view assignment made 31 errors; a gap >=8 accepted 45 pairs with zero errors. This is calibration evidence, not an independent accuracy guarantee. The first faster-turn candidate failed one layout and is rejected. Only the final candidate is published. No single-location experiment is included.

58 M4 CPU regression tests passed after updating survey-order/entry expectations and adding the score-gap boundary test. Executable controller semantics match the simulator-tested candidate; comments/docstrings were corrected for publication.

`validation_middle_first_20261211.json` retains all candidate and baseline results. `evaluation-third` is the published candidate; `evaluation-chain` is its M3→M4 test. Earlier candidates are included as evidence, not alternatives to deploy.
