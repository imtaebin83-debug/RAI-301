# Mission 4 two-room decision — ys — December 1, 2026 (KST)

Branch `opt/m24-ys-20261201`, runtime commit `d1262aa` (parent `ca1d714`; speed changes from `5f35632`). Only
`custom/mission_4/` and `custom/vlm.py` changed.

## Rule

When each room is scored on its own (53 saved surveys, current calibrated scorer), medical is
recognized 53/53 and classroom 53/53, but cafeteria only 6/53. The other 47 times the cafeteria is
labelled classroom. Within one run, though, the cafeteria still scores lower on (classroom −
cafeteria) than the classroom does.

After the second room:

1. **If the first room looks medical,** go on to the third room at once, without waiting for the
   second score.
2. **Otherwise,** wait for the second score; it is computed with 8 threads while the robot stands,
   about 8 s.
3. **If neither room is medical:** the one with the larger (classroom − cafeteria) score is the
   classroom, the other is the cafeteria, and the unseen third room is medical. This requires a gap
   of at least 1.0. The robot then skips the third room.
4. **In every other case** (medical seen, a close gap, or any worker problem), the three-room survey
   runs exactly as before.

The answer is still returned north→south.

**Also:** when Mission 4 starts before any camera frame is cached (every chain), the VLM warm-up now
waits up to 5 s in a background thread instead of being skipped.

## Offline evidence

Recorded scores of 53 saved surveys, both visiting directions:

- **Plain two-room joint assignment:** only 28/53 and 29/53 correct. Wrong answers often had large
  margins (up to 10.4), so it is rejected.
- **The rule above:** 42/42 early decisions correct (9 visiting north first, 33 south first).
  - Smallest correct gap: 1.64.
  - The medical gate never missed and never falsely fired.

These surveys cover all 6 layouts but unevenly (4–23 each), from nearly identical viewpoints. They
are regression data, not an independent test set. Script and data: `two_room_replay.py`,
`two_room_replay.json`.

## Simulator validation (14 official runs, 0.6 m/s travel)

| Case (rooms north/middle/south) | Rule should apply | Applied | M4 result | Seconds | Before (`dc860ab`, 0.6 m/s, 3 rooms) |
|---|---|---|---|---:|---:|
| rooms-1 (classroom/cafeteria/medical) | yes | yes | PASS 3/3 | 77.0, 82.9 | 119.3 |
| rooms-4 (cafeteria/classroom/medical) | yes | yes | PASS 3/3 | 62.0, 64.7 | 100.7 |
| from-south-m1, M1→M4 (medical/classroom/cafeteria) | yes | yes | PASS 3/3 | 57.5, 57.1 | 97.0 |
| from-south-m1-b, M1→M4 (medical/cafeteria/classroom) | yes | yes | PASS 3/3 | 71.9, 72.7 | — |
| rooms-0 (classroom/medical/cafeteria) | no | no | PASS 3/3 | 125.5 | 114.3 |
| rooms-2 (medical/classroom/cafeteria) | no | no | PASS 3/3 | 111.4 | 106.3 |
| rooms-3 (medical/cafeteria/classroom) | no | no | PASS 3/3 | 81.9 | 84.8 |
| rooms-5 (cafeteria/medical/classroom) | no | no | PASS 3/3 | 91.1 | 79.7 |
| from-south-m1-c, M1→M4 (classroom/medical/cafeteria) | no | no | PASS 3/3 | 85.9 | — |
| after-cone, M2→M4 (medical/cafeteria/classroom) | no | no | PASS 3/3 | 86.6 | 97.3 |

**14/14 PASS, no pose recoveries or respawns.** The rule applied in exactly the 8 runs where it
should, all correct, and in none of the other 6. Where it applies it saves about 37–42 s.

**Cost when it cannot apply.** If the first room is not medical but the second is (rooms-0, rooms-5,
from-south-m1-c), the robot waits about 7–8 s for the second score before walking on. In the table
this shows as a longer third leg.

**Rough average per layout from the default start:** −37 to −42 s for 1/3 of layouts, 0 for 1/3,
+7 to 8 s for 1/3, about −10 s overall. The single-run differences in non-applying cases also include
camera-wait noise (for example rooms-2 waited 9.7 s for a frame).

**Warm-up in the M2→M4 chain:** the first view scored in 14.5 s (previously about 30 s).

Per-run evidence: [ys_m4_two_room_20261201/summary.json](ys_m4_two_room_20261201/summary.json).
Batch script: `batch5.sh`.

## Limits and next steps

- **Avoid the 7–8 s wait** in the "second room is medical" case. Start walking to the third room
  while the second view is scored, and turn back only if the rule then applies. This needs
  interruptible navigation and was not attempted.
- **Better single-room recognition** (cafeteria vs classroom) would let the decision apply in more
  layouts. Options are description or prompt variants, a linear probe, or fine-tuning.
  - Fine-tuning needs a CUDA torch environment; `haic_rai301_v2` is CPU-only.
  - Confirm with the TAs that training the VLM on simulator images is acceptable (rule 7 only
    requires a VLM).
- **Not yet run in the full six-mission chain.**
