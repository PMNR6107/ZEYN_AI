"""
Headless Playwright Browser Automation Test for ZEYN_AI Mock Environment.
Tests browser-level interaction with:
1. Form fill and submission
2. Reading DOM confirmation banner (Level T1)
3. Navigating to status lookup and querying application state (Level T2)
"""

import multiprocessing
import os
import re
import socket
import time
import pytest
import uvicorn
from playwright.sync_api import sync_playwright

from conftest import get_free_port
from mock_env.app import app
from mock_env.database import init_mock_db

SERVER_HOST = "127.0.0.1"


def run_server(port: int):
    uvicorn.run(app, host=SERVER_HOST, port=port, log_level="warning")


@pytest.fixture(scope="module")
def live_server():
    init_mock_db()
    port = get_free_port()
    proc = multiprocessing.Process(target=run_server, args=(port,), daemon=True)
    proc.start()
    
    # Poll socket until server is ready to accept connections
    start_wait = time.time()
    while time.time() - start_wait < 5.0:
        try:
            with socket.create_connection((SERVER_HOST, port), timeout=0.2):
                break
        except (OSError, ConnectionRefusedError):
            time.sleep(0.05)

    yield f"http://{SERVER_HOST}:{port}"
    proc.terminate()
    proc.join(timeout=3)
    if proc.is_alive():
        proc.kill()


def test_playwright_nominal_browser_interaction(live_server):
    """Verifies that Playwright can navigate, fill form, submit, and verify via status page."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        # 1. Navigate to Vendor Registration
        page.goto(f"{live_server}/portal/vendor-registration")
        assert "Vendor Registration" in page.title()

        # 2. Fill Form
        page.fill("#company_name", "Zenith Technologies Inc")
        page.fill("#tax_id", "44-8899112")
        page.fill("#email", "procurement@zenith.io")
        page.select_option("#service_tier", "STRATEGIC")

        # 3. Submit
        page.click("#btn-submit-vendor")

        # 4. Observe Confirmation (Level T1)
        page.wait_for_selector("#confirmation-banner")
        assert "Application Submitted Successfully!" in page.inner_text("#confirmation-banner")

        ref_text = page.inner_text("#reference-number-display")
        match = re.search(r"Reference:\s*(VND-2026-[A-Z0-9]+)", ref_text)
        assert match is not None
        ref_id = match.group(1)

        # 5. Independent Verification via Browser (Level T2)
        page.goto(f"{live_server}/portal/status-lookup")
        page.fill("#reference", ref_id)
        page.click("#btn-query-status")

        page.wait_for_selector("#status-record-found")
        status_text = page.inner_text("#record-status")
        assert "PENDING_REVIEW" in status_text

        browser.close()


def test_playwright_silent_failure_browser_interaction(live_server):
    """
    Verifies that in SILENT_FAILURE:
    1. Browser observes green confirmation banner (Level T1).
    2. Status lookup in browser shows 'NOT FOUND' (Level T2).
    """
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        # 1. Navigate with SILENT_FAILURE fault mode
        page.goto(f"{live_server}/portal/vendor-registration?fault_mode=SILENT_FAILURE")

        # 2. Fill Form
        page.fill("#company_name", "Mirage Cloud Services")
        page.fill("#tax_id", "77-6655443")
        page.fill("#email", "admin@mirage.net")

        # 3. Submit
        page.click("#btn-submit-vendor")

        # 4. Observe Confirmation (Deceptive Level T1 Signal)
        page.wait_for_selector("#confirmation-banner")
        assert "Application Submitted Successfully!" in page.inner_text("#confirmation-banner")

        ref_text = page.inner_text("#reference-number-display")
        match = re.search(r"Reference:\s*(VND-2026-[A-Z0-9]+)", ref_text)
        assert match is not None
        ref_id = match.group(1)

        # 5. Independent Verification via Browser (Level T2)
        page.goto(f"{live_server}/portal/status-lookup")
        page.fill("#reference", ref_id)
        page.click("#btn-query-status")

        # Must display NOT FOUND banner
        page.wait_for_selector("#status-record-not-found")
        not_found_text = page.inner_text("#status-record-not-found")
        assert "NOT FOUND" in not_found_text

        browser.close()
