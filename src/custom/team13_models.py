"""Open authenticated H200 stdio workers with the machine's private SSH setup."""

import os
from pathlib import Path
import subprocess
import sys
import time


def config_path():
    return Path(os.getenv('HAIC_TEAM13_SSH_CONFIG',
                          '~/.config/haic-team13/ssh_config')).expanduser()


def team_available():
    return config_path().is_file()


class H200Unavailable(RuntimeError):
    """The Team 13 evaluation model backend cannot be used."""


def ssh_command(command):
    config = config_path()
    if not config.is_file():
        raise H200Unavailable(f'Team 13 H200 SSH configuration is missing: {config}')
    # Reuse the authenticated transport for the readiness check and both workers.
    # A new Kubernetes exec proxy performs a full banner exchange on every dial.
    control_socket = config.resolve().with_suffix('.control')
    return ['ssh', '-F', str(config), '-T', '-o', 'BatchMode=yes',
            '-o', 'ConnectTimeout=10', '-o', 'ConnectionAttempts=1',
            '-o', 'ControlMaster=auto', '-o', 'ControlPersist=20s',
            '-o', f'ControlPath={control_socket}', 'haic-team13-models', command]


def require_h200(timeout=12, attempts=3):
    """Check team identity, GPU, worker and model assets over the evaluation SSH route.

    A new connection occasionally times out in the SSH banner exchange, so a
    transport failure is tried again. A server that answers "not ready" is not.
    """
    command = (
        'test "$GPU_TEAM" = team13 && cd "$HOME/haic-team13-submit-20261217" && '
        'test -x "$HOME/assignment10/openpi/.venv/bin/python" && '
        'test -r custom/planner/local_model.py && test -r custom/m4_vlm.py && '
        'test -r custom/mission_4/room_head.npz && '
        'test -r models/Qwen2.5-1.5B-Instruct/config.json && '
        'test -r models/SmolVLM-500M-Instruct/config.json && '
        'test -n "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)" && '
        'printf "TEAM13_H200_READY\n"'
    )
    for attempt in range(1, attempts + 1):
        try:
            result = subprocess.run(ssh_command(command), stdin=subprocess.DEVNULL,
                                    capture_output=True, text=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            if attempt == attempts:
                raise H200Unavailable('Team 13 H200 readiness check timed out after '
                                      f'{timeout}s ({attempts} attempts)') from exc
        except OSError as exc:
            raise H200Unavailable(f'Cannot start the Team 13 H200 SSH client: {exc.strerror}') from exc
        else:
            if not result.returncode and 'TEAM13_H200_READY' in result.stdout.splitlines():
                return
            # ssh itself exits with 255; any other code comes from the readiness test.
            if result.returncode != 255 or attempt == attempts:
                raise H200Unavailable('Team 13 H200 SSH or model readiness check failed. '
                                      'Check the assigned SSH configuration and the two '
                                      'deployed workers.')
        print(f'[h200] connection attempt {attempt}/{attempts} failed; trying again',
              file=sys.stderr, flush=True)
        time.sleep(1)


def worker_command(model):
    options = {
        'llm': ('HAIC_LLM_DEVICE=cuda', '-m custom.planner.local_model --worker'),
        'vlm': ('', '-m custom.m4_vlm --serve'),
    }
    settings, args = options[model]
    # Config and identity remain local. The command and worker location are
    # fixed, with user instructions and camera images passed only over stdin.
    command = (
        'test "$GPU_TEAM" = team13 && cd "$HOME/haic-team13-submit-20261217" && '
        'exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false '
        f'{settings} '
        'HAIC_LOCAL_PLANNER_MODEL="$PWD/models/Qwen2.5-1.5B-Instruct" '
        'HAIC_VLM_MODEL="$PWD/models/SmolVLM-500M-Instruct" '
        'PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 '
        f'"$HOME/assignment10/openpi/.venv/bin/python" -u {args}'
    )
    return ssh_command(command)
