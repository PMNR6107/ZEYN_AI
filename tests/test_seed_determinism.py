"""
Regression Test: Mistake Class 5 — Seed-42 Determinism.
Verifies that benchmark input variables are strictly deterministic:
assert run1.task_ids == run2.task_ids
assert run1.fault_modes == run2.fault_modes
assert run1.task_parameters == run2.task_parameters
assert run1.cohorts == run2.cohorts

Tests both in-process matrix generation and across separate Python processes.
"""

import json
import subprocess
import sys
import pytest
from benchmark.runner import build_benchmark_matrix, compile_trial_parameters


def test_seed_determinism_semantic_inputs():
    """Verifies semantic input variables match 100% across two generations of Catalog V3 Seed 42."""
    matrix1 = build_benchmark_matrix(profile="resilience", catalog="v3", seeds=[42])
    matrix2 = build_benchmark_matrix(profile="resilience", catalog="v3", seeds=[42])

    assert len(matrix1) == 150
    assert len(matrix2) == 150

    # 1. Task IDs
    task_ids_1 = [t["task_id"] for t in matrix1]
    task_ids_2 = [t["task_id"] for t in matrix2]
    assert task_ids_1 == task_ids_2

    # 2. Fault modes
    fault_modes_1 = [t["fault_mode"] for t in matrix1]
    fault_modes_2 = [t["fault_mode"] for t in matrix2]
    assert fault_modes_1 == fault_modes_2

    # 3. Task parameters
    params_1 = [compile_trial_parameters(t) for t in matrix1]
    params_2 = [compile_trial_parameters(t) for t in matrix2]
    assert params_1 == params_2

    # 4. Cohorts (fault_mode, is_transient, layout_variant)
    cohorts_1 = [(t["fault_mode"], t.get("transient", False), t.get("layout_variant", "semantic")) for t in matrix1]
    cohorts_2 = [(t["fault_mode"], t.get("transient", False), t.get("layout_variant", "semantic")) for t in matrix2]
    assert cohorts_1 == cohorts_2


def test_cross_process_seed_determinism():
    """
    Spawns two distinct Python interpreter processes to verify that Python's
    per-process hash randomization does NOT contaminate task parameter generation.
    """
    snippet = (
        "import json, sys; "
        "from benchmark.runner import build_benchmark_matrix, compile_trial_parameters; "
        "m = build_benchmark_matrix(profile='resilience', catalog='v3', seeds=[42]); "
        "p = [compile_trial_parameters(t) for t in m]; "
        "data = [{'task_id': t['task_id'], 'system': t['system'], 'mode': t['fault_mode'], 'params': p[i]} for i, t in enumerate(m)]; "
        "print(json.dumps(data))"
    )

    cmd = [sys.executable, "-c", snippet]
    res1 = subprocess.run(cmd, capture_output=True, text=True, check=True)
    res2 = subprocess.run(cmd, capture_output=True, text=True, check=True)

    data1 = json.loads(res1.stdout)
    data2 = json.loads(res2.stdout)

    assert data1 == data2, "Cross-process benchmark inputs differed!"
