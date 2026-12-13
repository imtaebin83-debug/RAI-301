# M4 recovery fixes — 2026-12-13 (KST)

Tested on OMEN in the existing simulator folder with the isolated NVIDIA-library workaround. Tests left main and remote branches unchanged; publication was subsequently authorized.

## Changes

- M4 now stops during a transient localization outage, waits at most 8 seconds, and resumes only after at least one second of healthy, advancing sensor poses. It preserves the 1.0-second source-age gate, rejects terminal faults, and respects navigation-leg deadlines.
- Before the fast room survey, M4 verifies its starting area. From a supported corridor/cone-room position it uses public doorway geometry to reach the observation area; unsupported locations fail safely.
- The classifier, trained head, crop geometry, confidence thresholds, fresh-camera requirements, delivery guard, and respawn invalidation are unchanged.

## Results

| Test | M4 result | Time | Correct room labels |
|---|---|---:|---:|
| latest_drafts | PASS | 18.25 s | 3/3 |
| prospective_main | PASS | 44.20 s | 3/3 |
| rooms-0 | PASS | 17.52 s | 3/3 |
| rooms-1 | PASS | 16.60 s | 3/3 |
| rooms-2 | PASS | 13.97 s | 3/3 |
| rooms-3 | PASS | 16.52 s | 3/3 |
| rooms-4 | PASS | 12.56 s | 3/3 |
| rooms-5 | PASS | 16.78 s | 3/3 |
| injected_stale | PASS | 19.23 s | 3/3 |

Six room permutations: 6/6 passed; 12.56–17.52 s, mean 15.66 s.
Deterministic fault injection: 8/8 checks passed (transient, permanent, terminal, frozen timestamps, interrupted recovery, deadline, respawn, and healthy path).

The additional simulator fault-injection case temporarily forced the localization source-age value to 1.05 seconds for 0.6 seconds. It did not fabricate coordinates or change the production candidate. Its separate instrumented source hash is retained in the evidence.
Injected-outage diagnostics: `[{"reason": "TEST ONLY injected 1.05s source age", "recovered": true, "wait_seconds": 1.6174343209713697}, {"reason": "ICP motion jump: 0.018m/18.3deg dt=0.200s", "recovered": true, "wait_seconds": 1.1358323271851987}]`.

The bad-start run reproduced main M3's cone-room wall failure. M4 spent 27.19 s reaching the observation area, then completed in 44.20 s overall. This recovery is not an under-20-second result.

## Full six-mission integration

| Mission | Result | Seconds |
|---|---|---:|
| M1 | PASS | 22.13 |
| M2 | PASS | 8.48 |
| M3 | PASS | 137.22 |
| M4 | PASS | 18.25 |
| M5 | PASS | 26.42 |
| M6 | FAIL | 216.22 |

Remaining failures:

- latest_drafts M6: Stale localization: no accepted LiDAR measurement for 1.01s. This M4 patch does not fix that mission.
- prospective_main M3: referee failure; see official result. This M4 patch does not fix that mission.

## Scope and evidence

These finite tests show no observed M4 accuracy loss in the tested layouts; they do not prove reliability for all scenarios. The original transient source-age lag did not recur in the ordinary integration runs. Two room-permutation runs naturally encountered transient ICP motion-jump health faults and recovered in about 1.17 seconds; source-age recovery was also exercised explicitly in the injected-outage simulator case.
The production candidate changes only `src/custom/m4_navigation.py` and `src/custom/mission_4/single_location.py`, based on main `24a56c180e8e104c2bda9eded9b9cf261b8bfb62`. Tests include the already published M2 improvement. The latest-draft integration uses the same pinned branch composition as the preceding failed integration; it is not an automatic merge of every remote branch.
All temporary source overlays were restored with byte-hash verification. Camera images remain in the OMEN test folders; the compact local evidence bundle retains official results, source manifests, configurations, scenarios, logs, candidate, runners, and restoration records.
Evidence SHA-256: `c8fd5150d4b4949060aa4d9aa9d92635e4edcbd6db7d1607115f244b1cf35b8c`.

Candidate: `ChatGPT/work/m4-recovery-20261213/`; patch: `candidate.patch`; numerical summary: `results-summary.json`; fault tests: `fault-tests.json`. The user subsequently authorized publication of these M4 fixes and the tested M2 improvement.
