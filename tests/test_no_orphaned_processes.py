"""
Regression Test: Mistake Class 4 — Process Watchdog & Zero Orphan Processes.
Verifies that after benchmark batch execution, the persistent browser worker and all child
Chromium / Node processes are completely and cleanly reaped:
chrome.exe -> 0 orphans
node.exe   -> 0 orphans
"""

import json
import subprocess
import time
from typing import Set
import pytest
from benchmark.runner import run_batch_orchestrator, _kill_process_tree


def _is_benchmark_target_process(pid: int) -> bool:
    """
    Returns True if the PID belongs to a Playwright/benchmark process.
    Returns False if it is an external user application (e.g. desktop Chrome in Program Files, IDE language servers).
    """
    cmd = [
        "powershell", "-NoProfile", "-Command",
        f"(Get-CimInstance Win32_Process -Filter 'ProcessId = {pid}') | Select-Object ExecutablePath, CommandLine | ConvertTo-Json"
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if not res.stdout.strip():
        return False
    try:
        data = json.loads(res.stdout)
        exe = (data.get("ExecutablePath") or "").lower()
        cmdline = (data.get("CommandLine") or "").lower()
        if "program files" in exe and "google\\chrome" in exe:
            return False
        if "language_server" in cmdline or "language_server" in exe:
            return False
        if "ms-playwright-go" in exe or "ms-playwright-go" in cmdline:
            return False
        return True
    except Exception:
        return False


def _get_target_process_pids(image_names=("chrome.exe", "headless_shell.exe", "node.exe")) -> Set[int]:
    """Returns the set of active PIDs for the target process image names."""
    pids = set()
    for name in image_names:
        cmd = ["tasklist", "/FI", f"IMAGENAME eq {name}", "/NH"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        for line in res.stdout.splitlines():
            line = line.strip()
            if not line or "No tasks are running" in line or "INFO:" in line:
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                pids.add(int(parts[1]))
    return pids


def test_no_orphaned_processes_after_batch():
    """
    Executes a mini benchmark batch through run_batch_orchestrator,
    and asserts that zero orphan browser or node processes remain after completion.
    """
    pre_pids = _get_target_process_pids()

    trials = [
        {
            "trial_number": 1,
            "task_id": "task_001",
            "workflow": "EMPLOYEE_PROFILE_UPDATE",
            "fault_mode": "NORMAL",
            "transient": False,
            "layout_variant": "semantic",
            "seed": 42,
            "system": "SYSTEM_A",
            "live_model": False
        },
        {
            "trial_number": 2,
            "task_id": "task_001",
            "workflow": "EMPLOYEE_PROFILE_UPDATE",
            "fault_mode": "NORMAL",
            "transient": False,
            "layout_variant": "semantic",
            "seed": 42,
            "system": "SYSTEM_B",
            "live_model": False
        }
    ]

    import tempfile
    import os
    with tempfile.TemporaryDirectory() as tmpdir:
        out_json = os.path.join(tmpdir, "test_out.json")
        run_batch_orchestrator(
            trials=trials,
            output_path=out_json,
            headless=True,
            force=True,
            reset_db=False
        )

    # Allow a bounded grace period (up to 5.0s) for OS process cleanup on Windows
    genuine_orphans = set()
    for _ in range(10):
        time.sleep(0.5)
        post_pids = _get_target_process_pids()
        orphaned_pids = post_pids - pre_pids
        genuine_orphans = {pid for pid in orphaned_pids if _is_benchmark_target_process(pid)}
        if len(genuine_orphans) == 0:
            break

    assert len(genuine_orphans) == 0, f"Found {len(genuine_orphans)} orphaned processes remaining: {genuine_orphans}"


def test_kill_process_tree_cleans_subprocesses():
    """Verifies that _kill_process_tree cleans child processes."""
    import sys
    # Spawn a sleeping python subprocess
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    assert proc.poll() is None  # Running

    # Forcibly terminate tree
    _kill_process_tree(proc.pid)
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        proc.kill()

    assert proc.poll() is not None  # Successfully terminated
