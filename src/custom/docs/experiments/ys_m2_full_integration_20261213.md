# M2 publication and six-mission validation — 2026-12-13 KST

Not all six missions passed the integration checks. The M2 improvement is saved on its branch; main is not updated.

The existing OMEN experiment ran headless with the isolated NVIDIA GPU workaround and a separate CUDA VLM worker. Each run executed M1→M2→M3→M4→M5→M6 continuously.
The first run used the latest draft mission versions; the second overlaid the proposed main runtime source/configuration. Both used the exact packaged M2 sources recorded in the evidence JSON.
The shared OMEN checkout was never switched or pulled. Temporary overlays were restored after each run. Other mission draft changes are not included in the proposed main update.

## Latest Drafts

| Mission | Result | Seconds |
|---|---|---:|
| M1 | PASS | 22.31 |
| M2 | PASS | 8.09 |
| M3 | PASS | 137.00 |
| M4 | FAIL | 2.98 |
| M5 | PASS | 27.16 |
| M6 | FAIL | 428.32 |

Total: {"missions": 6, "passed": 4, "failed": 2, "not_judged": 0, "mission_seconds": 625.86, "respawns": 3, "penalty_seconds": 90.0, "total_seconds": 715.86, "run_seconds": 634.18, "by_mission": ["1 PASS 22.3s", "2 PASS 8.1s", "3 PASS 137.0s", "4 FAIL 3.0s", "5 PASS 27.2s", "6 FAIL 428.3s"], "complete": true, "updated_at": "2026-12-13T14:52:47+09:00"}

Controller errors: [{"mission": 4, "error": "Stale localization: localization measurement is 1.05s behind sensor clock"}, {"mission": 6, "error": "Public respawn invalidated ball observations; restart required"}]

## Prospective Main

| Mission | Result | Seconds |
|---|---|---:|
| M1 | PASS | 21.80 |
| M2 | PASS | 8.51 |
| M3 | FAIL | 85.10 |
| M4 | FAIL | 7.34 |
| M5 | PASS | 30.22 |
| M6 | FAIL | 81.03 |

Total: {"missions": 6, "passed": 3, "failed": 3, "not_judged": 0, "mission_seconds": 234.0, "respawns": 0, "penalty_seconds": 0.0, "total_seconds": 234.0, "run_seconds": 242.67, "by_mission": ["1 PASS 21.8s", "2 PASS 8.5s", "3 FAIL 85.1s", "4 FAIL 7.3s", "5 PASS 30.2s", "6 FAIL 81.0s"], "complete": true, "updated_at": "2026-12-13T14:56:56+09:00"}

Controller errors: [{"mission": 4, "error": "VLM scores do not distinguish a room assignment"}, {"mission": 6, "error": "Push budget exhausted or ball lost; referee decides success"}]

## Failure details

Latest drafts: M4 rejected localization that was 1.05 s behind the sensor clock before producing room answers. M6 fell three times, invalidated its ball observations, and exhausted the run’s fall allowance.
Proposed main: M3 drove toward (14.0,20.125) directly from the cone room and remained near (14.4,21.2) until its navigation timeout. M4 then observed from that unfinished position and rejected a low-confidence room assignment. M6 reported zero observations and ended with push budget exhausted or ball lost.
M2 passed in both configurations. These runs do not isolate whether a particular upstream change caused the later failures; no baseline-controlled causal claim is made. The newer draft M3 passed while main’s older M3 did not. Other mission branch updates were deliberately kept out of main.

## Publication

M2 code commit: ae73e128301c87214c2fcc03472637f0b7853c7c
Main base: 24a56c180e8e104c2bda9eded9b9cf261b8bfb62
Proposed M2-only main code commit: a7d88177f167cda9815c892bfe1d5c61055294ae

The original M2 candidate separately passed 21/21 M1→M2 trials in 8.07–9.23 s, with zero respawns. Those trials are distinct from the full integrations above.
The current branch preserves the stationary-controller opt-out HAIC_M2_MOVING=0 and includes the required private navigation and scan-stamped-localizer dispatch.
