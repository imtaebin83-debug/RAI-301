# Latest six-mission simulator run — 2026-12-13 KST

All six missions passed, with one fall/respawn during M6.

| Mission | Result | Seconds |
|---|---|---:|
| M1 | PASS | 22.47 |
| M2 | PASS | 18.10 |
| M3 | PASS | 135.30 |
| M4 | PASS | 20.69 |
| M5 | PASS | 31.55 |
| M6 | PASS | 311.61 |

Mission sum: 539.72 s.
Respawn penalty: 30.00 s.
Scored total: 569.72 s.
Actual run duration including transitions: 548.30 s.

M4 identified all three rooms correctly and entered the classroom. Its 20.69 s
duration is above the 20-second target and the earlier 18-run range. A doorway
projected outside the camera image (u=732.6), requiring corrective alignment.
Recognition completed at 8.86 s and classroom entry at 20.50 s. The accuracy
guard stayed enabled; this full run does not establish an unconditional
under-20-second guarantee.

M6 fell after its third cycle, following localization motion-jump warnings.
The public respawn invalidated the old observations, the controller restarted,
and the ball subsequently reached the goal. This was a 6/6 pass with a penalty,
not a zero-respawn reliability result. The precise cause of the fall is not
established by this single run.

## Code tested

M4 code commit: 1ff781edcc0b4e3ffa383d54cfbb27943aaca29e
The runtime Python hashes match that published patch exactly.

Other mission sources were pinned to the latest available mission versions:
- M1: origin/opt/m1-CSH-20261127-02 at c68108fc5d00283305c977acc091613b9c289551
- M2: origin/main at 2cacf2f8917e23064512fd6690c20b9086c75cdb
- M3: origin/opt/m3-hskim-20261127 at c419654fc31804cf2e462db2b554fd93a57504f5
- M5: origin/opt/m5-tb-20261201 at 331c62cfb9ffd3a64f645ca6ba1498dc161dac95
- M6: origin/opt/m6-sync-recovery-tb-20261201 at 5451a536af04a1d69fa3228dd86873dba3e20d86

The full run used the existing isolated OMEN experiment with the NVIDIA GPU
workaround, headless MuJoCo, CPU simulator policy and separate CUDA VLM worker.
The scenario and runner log remain at:
  /home/aril/rai-worktrees/ys-m4-50s-20261211/integration-published-20261213

Only the M4 package and required configuration/dependencies are integrated into
main. The other missions' draft branch changes are included in this isolated
test, not merged into main. The shared OMEN checkout was not switched or pulled.
The test runner restored all temporarily overlaid files afterward.
