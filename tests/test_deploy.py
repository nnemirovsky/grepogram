"""The one piece of the deploy recipe that has behaviour of its own: the sync loop."""

import os
import subprocess
from pathlib import Path

import pytest

LOOP = Path(__file__).resolve().parent.parent / "deploy" / "sync-loop.sh"


@pytest.mark.parametrize("interval", ["15 min", "0", "-5", "1.5"])
def test_the_sync_loop_refuses_an_interval_that_would_not_pause(
    tmp_path: Path, interval: str
) -> None:
    ran = tmp_path / "ran"
    stub = tmp_path / "grepogram"
    stub.write_text(f"#!/bin/sh\necho sync >> '{ran}'\n")
    stub.chmod(0o755)
    env = {"PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "SYNC_INTERVAL_S": interval}
    completed = subprocess.run(
        ["sh", str(LOOP)], env=env, capture_output=True, text=True, timeout=10
    )
    assert completed.returncode == 2
    assert "SYNC_INTERVAL_S" in completed.stderr
    assert not ran.exists()
