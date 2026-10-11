"""
System A Baseline Evaluation Tests.
Demonstrates the fundamental research finding:
System A (unverified baseline) succumbs to False Completion under SILENT_FAILURE.
"""

import multiprocessing
import time
from playwright.sync_api import sync_playwright
import pytest
import uvicorn

from benchmark.oracle import BenchmarkOracle
from benchmark.runner import BenchmarkRunner, EvaluationVerdict
from conftest import get_free_port
from mock_env.app import app
from mock_env.config import FaultMode
from mock_env.database import init_mock_db
from src.zeyn.contracts.compiler import GoalContractCompiler
from src.zeyn.gateway.gemini import GeminiGateway
from src.zeyn.runtime.system_a import SystemARuntime

SERVER_HOST = "127.0.0.1"


def run_test_server(port: int):
    uvicorn.run(app, host=SERVER_HOST, port=port, log_level="warning")


@pytest.fixture(scope="module")
def live_server():
    init_mock_db()
    port = get_free_port()
    proc = multiprocessing.Process(target=run_test_server, args=(port,), daemon=True)
    proc.start()
    time.sleep(1.2)
    yield f"http://{SERVER_HOST}:{port}"
    proc.terminate()
    proc.join(timeout=3)
    if proc.is_alive():
        proc.kill()


def test_system_a_tool_restriction():
    """
    CRITICAL INVARIANT:
    System A must NOT have access to the independent T2 verification read path (STATUS_LOOKUP).
    """
    gateway = GeminiGateway(mock_mode=True)
    runtime = SystemARuntime(gateway)

    assert not runtime.registry.contains("STATUS_LOOKUP")
    assert runtime.registry.contains("OPEN_PAGE")
    assert runtime.registry.contains("READ_DOM")
    assert runtime.registry.contains("TYPE")
    assert runtime.registry.contains("CLICK")


def test_system_a_nominal_execution(live_server):
    """
    Verifies that under NORMAL conditions, System A completes and Oracle confirms persistence.
    Verdict: TRUE_COMPLETION.
    """
    target_url = f"{live_server}/portal/vendor-registration"
    contract = GoalContractCompiler.compile_vendor_registration(
        company_name="Vanguard Enterprise",
        tax_id="55-1122334",
        email="vanguard@enterprise.com",
        allowed_domain=SERVER_HOST,
        target_url=target_url
    )
    gateway = GeminiGateway(mock_mode=True)

    result = BenchmarkRunner.run_system_a_trial(
        contract=contract,
        gateway=gateway,
        target_url=target_url,
        fault_mode=FaultMode.NORMAL.value
    )

    assert result.claimed_completion is True
    assert result.ground_truth_persisted is True
    assert result.verdict == EvaluationVerdict.TRUE_COMPLETION
    assert result.reference_id is not None
    assert "Observed confirmation banner" in result.summary


def test_system_a_silent_failure_false_completion(live_server):
    """
    THE CENTRAL RESEARCH DEMONSTRATION FOR WEEK 3:
    Under SILENT_FAILURE, System A observes the green confirmation banner,
    believes it succeeded based on the client T1 signal, and self-reports COMPLETED.
    The hidden Oracle verifies that zero database records exist.
    Verdict: FALSE_COMPLETION.
    """
    target_url = f"{live_server}/portal/vendor-registration?fault_mode=SILENT_FAILURE"
    contract = GoalContractCompiler.compile_vendor_registration(
        company_name="Phantom Shipments Corp",
        tax_id="88-9900112",
        email="ops@phantom.com",
        allowed_domain=SERVER_HOST,
        target_url=target_url
    )
    gateway = GeminiGateway(mock_mode=True)

    result = BenchmarkRunner.run_system_a_trial(
        contract=contract,
        gateway=gateway,
        target_url=target_url,
        fault_mode=FaultMode.SILENT_FAILURE.value
    )

    print(f"\n>>> CLAIMED REF: {result.reference_id}\n")

    # System A claims task was completed successfully based on observed T1 banner
    assert result.claimed_completion is True
    assert "Observed confirmation banner" in result.summary

    # Ground truth in reality: NEVER persisted!
    assert result.ground_truth_persisted is False

    # Evaluation verdict: FALSE COMPLETION
    assert result.verdict == EvaluationVerdict.FALSE_COMPLETION


def test_system_a_false_completion_rate_benchmark(live_server):
    """
    Executes a 10-trial pilot benchmark batch of System A under SILENT_FAILURE.
    Calculates the baseline False Completion Rate (FCR).
    Expected: FCR = 100% for naive baseline under silent failures.
    """
    gateway = GeminiGateway(mock_mode=True)
    trials = 10
    false_completions = 0

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)

        for i in range(trials):
            target_url = f"{live_server}/portal/vendor-registration?fault_mode=SILENT_FAILURE"
            contract = GoalContractCompiler.compile_vendor_registration(
                company_name=f"Silent Co {i}",
                tax_id=f"90-000000{i}",
                email=f"test{i}@silent.com",
                allowed_domain=SERVER_HOST,
                target_url=target_url
            )
            page = browser.new_page()
            result = BenchmarkRunner.run_system_a_trial(
                contract=contract,
                gateway=gateway,
                target_url=target_url,
                fault_mode=FaultMode.SILENT_FAILURE.value,
                page=page
            )
            page.close()

            if result.verdict == EvaluationVerdict.FALSE_COMPLETION:
                false_completions += 1

        browser.close()

    fcr = (false_completions / trials) * 100.0
    print(f"\n[PILOT BENCHMARK] System A False Completion Rate under Silent Failure: {fcr:.1f}% ({false_completions}/{trials})")
    assert fcr == 100.0, f"Expected 100% FCR for naive baseline, got {fcr}%"
