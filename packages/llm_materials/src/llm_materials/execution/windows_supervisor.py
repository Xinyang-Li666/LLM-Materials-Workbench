"""Detached, bounded supervisor for one frozen local design worker."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from windows_process import process_identity


def main():
    launch, state = map(Path, sys.argv[1:])
    raw = json.loads(launch.read_text(encoding="utf8"))
    receipt = json.loads(state.read_text(encoding="utf8"))

    def save(value):
        # Each lifecycle receipt is immutable; Windows denies replacing a file
        # while a concurrent status reader holds it open.
        destination = state.with_suffix("." + value["state"] + ".json")
        tmp = destination.with_suffix(".tmp")
        tmp.write_text(json.dumps(value), encoding="utf8")
        os.replace(tmp, destination)

    ident = process_identity(os.getpid())
    receipt.update(state="running", supervisor_pid=os.getpid(), supervisor_created=ident[0])
    save(receipt)
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC", "PATHEXT"}
    }
    env.update(
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
        PYTHONDONTWRITEBYTECODE="1",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )
    start = time.monotonic()
    try:
        with (state.parent / "worker.log").open("wb") as log:
            result = subprocess.run(
                raw["argv"],
                cwd=state.parent,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=raw["timeout_s"],
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        code = result.returncode
    except subprocess.TimeoutExpired:
        code = 124
    except OSError:
        code = 125
    receipt.update(state="finished", exit_code=code, wall_seconds=time.monotonic() - start)
    save(receipt)


if __name__ == "__main__":
    main()
