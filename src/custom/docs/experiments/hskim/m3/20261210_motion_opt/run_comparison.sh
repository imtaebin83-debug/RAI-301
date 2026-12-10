#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
run_profile() {
    local name="$1" outcome
    printf 'PROFILE_START=%s\n' "$name"
    until bash "$root/$name/evaluation/reproduce_web.sh"; do
        outcome=$?
        if (( outcome != 75 )); then
            printf 'PROFILE_FAILURE=%s:%s\n' "$name" "$outcome"
            return "$outcome"
        fi
        printf 'PROFILE_WAIT_LOCK=%s\n' "$name"
        sleep 12
    done
    printf 'PROFILE_END=%s\n' "$name"
}
for name in baseline corner straight; do
    run_profile "$name"
done
if python3 "$root/profile_results.py" "$root" --combined-if-better; then
    run_profile combined
fi
python3 "$root/profile_results.py" "$root" | tee "$root/profile_summary.json"
