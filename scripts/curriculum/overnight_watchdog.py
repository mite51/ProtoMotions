"""Independent hard stop for this overnight job; also bounds a sleep inhibitor."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.curriculum.run_overnight_curriculum import (
    DEADLINE,
    RUN,
    STOP_WORK,
    write_json,
)


def owned_process(pid: int | None, supervisor: bool = False) -> bool:
    if not pid:
        return False
    try:
        command = (
            Path(f"/proc/{pid}/cmdline")
            .read_bytes()
            .replace(b"\x00", b" ")
            .decode()
        )
        environment = (
            Path(f"/proc/{pid}/environ")
            .read_bytes()
            .split(b"\x00")
        )
        if f"PROTOMOTIONS_CURRICULUM_RUN={RUN}".encode() not in environment:
            return False
        if supervisor:
            return "-m scripts.curriculum.run_overnight_curriculum " in command
        return (
            f"-m protomotions.train_agent " in command
            and f" {RUN.name}_" in command
        ) or (
            "deployment/export_minibrain_onnx.py " in command
            and str(RUN) in command
        )
    except (OSError, UnicodeError):
        return False


def stop(pid: int | None, sig: int, supervisor: bool = False) -> None:
    if not owned_process(pid, supervisor=supervisor):
        return
    try:
        os.killpg(os.getpgid(pid), sig)
    except ProcessLookupError:
        pass
    except OSError:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def main() -> None:
    write_json(
        RUN / "watchdog.json",
        {
            "pid": os.getpid(),
            "deadline_unix": DEADLINE,
            "active": True,
        },
    )
    while True:
        try:
            status = json.loads((RUN / "status.json").read_text())
        except (OSError, ValueError):
            status = {}
        now = time.time()
        if now >= STOP_WORK:
            stop(status.get("worker_pid"), signal.SIGTERM)
        if now >= DEADLINE:
            stop(status.get("worker_pid"), signal.SIGTERM)
            stop(
                status.get("supervisor_pid"),
                signal.SIGTERM,
                supervisor=True,
            )
            time.sleep(5)
            stop(status.get("worker_pid"), signal.SIGKILL)
            stop(
                status.get("supervisor_pid"),
                signal.SIGKILL,
                supervisor=True,
            )
            write_json(
                RUN / "watchdog.json",
                {
                    "pid": os.getpid(),
                    "deadline_unix": DEADLINE,
                    "active": False,
                    "deadline_enforced_at": time.time(),
                },
            )
            return
        if status.get("phase") == "complete" and not owned_process(
            status.get("worker_pid")
        ):
            write_json(
                RUN / "watchdog.json",
                {
                    "pid": os.getpid(),
                    "deadline_unix": DEADLINE,
                    "active": False,
                    "completed_at": time.time(),
                },
            )
            return
        time.sleep(min(15, max(0.1, DEADLINE - now)))


if __name__ == "__main__":
    main()
