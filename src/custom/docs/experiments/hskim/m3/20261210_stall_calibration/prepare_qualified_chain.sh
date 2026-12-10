#!/usr/bin/env bash
set -euo pipefail
r="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
w=/home/aril/rai-worktrees/hskim-m3-20261127
prior=/home/aril/rai-worktrees/hskim-m3-motion-opt-20261210.4ky3ok/combined
base=6ad9a24b1cf771cbcb68f066a695130b160af7e9
official=a12f99d437161706bddf406999c54fd1eb4229a3
test "$(git -C "$w" rev-parse HEAD)" = "$base"
python3 - "$r/bench/qualification.json" <<'PY'
from pathlib import Path
import json,sys
p=json.loads(Path(sys.argv[1]).read_text())
assert p["candidate"]["passed"],"Candidate did not pass the turn/restart gate."
assert [len(p["candidate"][s]) for s in ("turn","low_rate","restart")] == [8,8,4]
print("Qualified on 20 turn/restart tests.")
PY
e="$r/chain"
git -C "$prior" worktree add --quiet --detach "$e" "$official"
mv "$e/src/custom" "$e/official_custom"
git -C "$w" archive "$base" src/custom | tar -x -C "$e"
ln -s "$(readlink -f "$prior/src/custom/models")" "$e/src/custom/models"
python3 - "$r" "$e/src/custom/mission_3" <<'PY'
from pathlib import Path
import json,sys
root,target=map(Path,sys.argv[1:])
profile=json.loads((root/"bench/learned_profile.json").read_text())
model=(root/"bench/command_calibration.py").read_text()
assert model.count("M3_PROFILE = BASE_PROFILE")==1
model=model.replace("M3_PROFILE = BASE_PROFILE","M3_PROFILE = "+json.dumps(profile,indent=4))
compile(model,"command_calibration.py","exec")
(target/"command_calibration.py").write_text(model)
p=target/"mission_3.py"
s=p.read_text()
s=s.replace("from custom.navigation import Navigator","from custom.navigation import Navigator\nfrom custom.mission_3.command_calibration import MotionCalibration")
s=s.replace("    CORNER_TURN_GAIN = 1.35\n","").replace("    CORNER_TURN_LIMIT_RAD_S = .65\n","")
before='''            elif wz:
                category = "turn_command_s"
                if phase["kind"] != "entry":
                    wz = math.copysign(min(abs(wz) * self.CORNER_TURN_GAIN,
                                           self.CORNER_TURN_LIMIT_RAD_S), wz)
            self._stamp_command(phase, category, time.monotonic())
'''
after='''            elif wz:
                category = "turn_command_s"
            now = time.monotonic()
            vx, vy, wz = self._motion_calibration.apply(
                phase["kind"], phase["speed_limit_mps"], now, vx, vy, wz,
            )
            self._stamp_command(phase, category, now)
'''
assert s.count(before)==1
s=s.replace(before,after)
needle='        self._last_segment_command = (None, started)\n'
assert s.count(needle)==1
s=s.replace(needle,needle+"        self._motion_calibration = MotionCalibration()\n")
compile(s,str(p),"exec")
p.write_text(s)
PY
git -C "$e" diff --exit-code "$official" -- src ':(exclude)src/custom'
cmp "$w/src/custom/robot.yaml" "$e/src/custom/robot.yaml"
grep -A2 '^walking:' "$e/src/custom/robot.yaml"
mkdir "$e/evaluation"
for file in development_shuffled_1210.yaml final_web_case.py reproduce_web.sh test_instruction.txt capture_public_rgb.py; do
    cp "$prior/evaluation/$file" "$e/evaluation/$file"
done
printf 'HSKIM=%s\nOFFICIAL=%s\nWALKING_POLICY=provided_default\n' "$base" "$official" > "$e/evaluation/source.txt"
printf 'COMMAND_PROFILE_SHA256=%s\n' "$(sha256sum "$r/bench/learned_profile.json" | cut -d' ' -f1)" >> "$e/evaluation/source.txt"
sed -i 's/web_m3_shuffle_/web_m3_calibrated_/' "$e/evaluation/final_web_case.py"
grep -F 'submitted + 30 * 60' "$e/evaluation/final_web_case.py" >/dev/null
printf 'QUALIFIED_CHAIN_WORKTREE=%s\n' "$e"
until bash "$e/evaluation/reproduce_web.sh"; do
    code=$?
    if (( code != 75 )); then exit "$code"; fi
    printf 'WAIT_SHARED_LOCK\n'
    sleep 12
done
