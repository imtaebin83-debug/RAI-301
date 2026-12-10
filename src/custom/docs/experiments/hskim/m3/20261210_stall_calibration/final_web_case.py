"""Developer harness for the original instruction-page request protocol."""

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import uuid

import yaml

root = Path(__file__).resolve().parent.parent / "src"
case = Path(__file__).resolve().parent
folder = case / time.strftime("web_m3_calibrated_%Y%m%d-%H%M%S")
folder.mkdir()
print("EXECUTION_OUTPUT=" + str(folder), flush=True)
config = yaml.safe_load((root / "main_config.yaml").read_text())
config["simulator"]["view"] = False
with socket.socket() as probe:
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
expected = [1, 2, 3]
config["instruction"].update(open_browser=False, web_port=port, expect=expected)
cfg = folder / "config.yaml"
cfg.write_text(yaml.safe_dump(config))
scenario = yaml.safe_load((case / "development_shuffled_1210.yaml").read_text())
scenario_path = folder / "evaluation_scenario.yaml"
scenario_path.write_text(yaml.safe_dump(scenario))
instruction = (case / "test_instruction.txt").read_text().strip()
(folder / "instruction.txt").write_text(instruction + "\n")
(folder / "source.txt").write_text((case / "source.txt").read_text())
state = root / "web" / "state"
request_id = str(uuid.uuid4())
progress = {}
status = "not-started"
run_deadline_file = folder / "run_deadline_monotonic.txt"
env = dict(os.environ, HAIC_RUN_DEADLINE_FILE=str(run_deadline_file))
before = set((root / "results").glob("run_*.json"))
with (folder / "terminal.log").open("w") as log, (folder / "capture.log").open("w") as capture_log:
    proc = subprocess.Popen(
        [sys.executable, "-u", "main.py", "--llm-web", "--config", str(cfg), "--scenario", str(scenario_path)],
        cwd=root, stdout=log, stderr=subprocess.STDOUT, env=env,
    )
    recorder = subprocess.Popen(
        [sys.executable, "-u", str(case / "capture_public_rgb.py"), str(folder)],
        cwd=root, stdout=capture_log, stderr=subprocess.STDOUT,
    )
    try:
        startup_limit = time.monotonic() + 90
        while time.monotonic() < startup_limit and proc.poll() is None:
            if "type the instruction on" in (folder / "terminal.log").read_text(errors="replace"):
                break
            time.sleep(.4)
        else:
            raise RuntimeError("official web runner did not become ready")
        state.mkdir(parents=True, exist_ok=True)
        temp = state / "hskim-request.tmp"
        temp.write_text(json.dumps({"id": request_id, "instruction": instruction}))
        submitted = time.monotonic()
        run_deadline_file.write_text(f"{submitted + 30 * 60:.9f}\n")
        os.replace(temp, state / "request.json")
        status = "deadline"
        previous = None
        while time.monotonic() < submitted + 30 * 60 and proc.poll() is None:
            try:
                snapshot = json.loads((state / "progress.json").read_text())
            except (OSError, ValueError):
                time.sleep(.4)
                continue
            if snapshot.get("id") == request_id:
                progress = snapshot
                brief = (snapshot.get("state"), tuple((m.get("mission"), m.get("verdict"), m.get("seconds"))
                                                       for m in snapshot.get("records", [])))
                if brief != previous:
                    print("progress", brief, flush=True)
                    previous = brief
                if snapshot.get("state") in ("done", "error"):
                    status = snapshot["state"]
                    break
            time.sleep(.4)
        if proc.poll() is not None and status == "deadline":
            status = f"runner-exit-{proc.returncode}"
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=24)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if recorder.poll() is None:
            recorder.send_signal(signal.SIGINT)
            try:
                recorder.wait(timeout=12)
            except subprocess.TimeoutExpired:
                recorder.kill()
                recorder.wait()
        after = set((root / "results").glob("run_*.json")) - before
        for src in after:
            (folder / src.name).write_bytes(src.read_bytes())
        (folder / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")
        (folder / "run_status.json").write_text(json.dumps({
            "status": status, "expected": expected, "runner_exit": proc.returncode,
        }, indent=2) + "\n")
        print(status, "official JSON:", sorted(p.name for p in after), flush=True)
raise SystemExit(0 if status == "done" else 1)
