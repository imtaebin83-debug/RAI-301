"""Open authenticated H200 stdio workers with the machine's private SSH setup."""

import os
from pathlib import Path


def config_path():
    return Path(os.getenv('HAIC_TEAM13_SSH_CONFIG',
                          '~/.config/haic-team13/ssh_config')).expanduser()


def team_available():
    return config_path().is_file()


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
    return ['ssh', '-F', str(config_path()), '-T', 'haic-team13-models', command]
