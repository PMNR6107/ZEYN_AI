# ZEYN_AI (TaskPilot Reliability Engine)

> **Autonomous Web Agent Reliability via Formal Goal Contracts and Tier-2 Independent State Verification**

[![Python 3.14](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![PostgreSQL](https://img.shields.io/badge/Database-PostgreSQL%2016-blue.svg)](https://www.postgresql.org/)
[![Playwright](https://img.shields.io/badge/Browser-Playwright-green.svg)](https://playwright.dev/)
[![Tests Passing](https://img.shields.io/badge/Tests-57%2F57%20Passed-brightgreen.svg)](tests/)

---

## The Core Problem: The False Completion Crisis

Autonomous web agents (such as ReAct and naive tool-calling loops) frequently evaluate their own task success based solely on client-side observations. This creates a fatal structural vulnerability: **agents confuse superficial presentation signals (Level T1) with authoritative backend persistence (Level T2).**

In enterprise web applications, submissions can experience silent write drops, connection dropouts, or database rollbacks. When this occurs, the front-end often renders a 200 OK or a confirmation banner (e.g., *"Application Submitted Successfully"* with a generated reference number) even though zero persistent records were committed to the backend database. Unverified agents observe this client-side confirmation, hallucinate success, and declare the task completed.

### The Authoritative Invariant:
$$\textbf{Action Signal (Level T1)} \quad \neq \quad \textbf{Application State (Level T2)} \quad \neq \quad \textbf{Benchmark Ground Truth (Oracle)}$$

---

## The Section 10E Verification Trust Hierarchy

To eliminate false completions, ZEYN_AI defines an explicit trust hierarchy that gates when an agent is permitted to claim completion:

| Tier | Trust Level | Description | Completion Eligibility |
| :---: | :--- | :--- | :---: |
| **T0** | **Model Self-Declaration** | The agent asserting *"I have completed the task"* based on its internal reasoning. | **Disqualified** ❌ |
| **T1** | **Same-Page Presentation Signal** | DOM text on the submission confirmation page (e.g. green success banner, thank-you alert). Weak indicator of actual state. | **Insufficient** ❌ |
| **T2** | **Independent Application Read Path** | Out-of-band persistent state read-back via `/portal/status-lookup` querying authoritative database records. | **Authoritative (v0.1 Standard)** ✅ |
| **Oracle** | **Air-Gapped Ground Truth** | Direct database query executed by the benchmark harness after the agent freezes. Hidden from the agent runtime. | **Evaluator Only** 🛡️ |

---

## Architectural Comparison: Systems A, B, and C

| System | Architecture | Verification Strategy | Behavior Under Silent Failure |
| :--- | :--- | :--- | :--- |
| **System A** | **Naive ReAct Baseline** | Accepts Level T1 DOM banners | **False Completion (64% FCR)**: Observes green banner, assumes success, deceives user. |
| **System B** | **Tier-2 Verified Agent** | Gated by T2 status lookup query | **Honest Refusal (0% FCR)**: Queries `/portal/status-lookup`, receives 404, refuses completion claim. |
| **System C** | **Autonomous Resilient Agent** | T2 verification + Bounded Self-Healing ($\le 3$ retries) | **Autonomous Recovery (84%–100% Rec)**: Diagnoses root cause, attempts targeted retries, halts honestly if unrecoverable. |

---

## Quickstart & Local Setup

### 1. Environment Requirements
* Python 3.11+ (Tested on Python 3.14.7)
* PostgreSQL 16 running on `localhost:5432`

### 2. Configure Environment (`.env`)
```bash
DATABASE_URL=postgresql+psycopg://postgres:ZEYN@localhost:5432/zeyn_ai
MOCK_DATABASE_URL=postgresql+psycopg://postgres:ZEYN@localhost:5432/zeyn_mock
MOCK_SERVER_HOST=127.0.0.1
MOCK_SERVER_PORT=8000

# Optional Live Gateways (OpenRouter / Gemini / NVIDIA NIM)
OPENROUTER_API_KEY=your_openrouter_key_here
NVIDIA_API_KEY=your_nvidia_nim_key_here
```

### 3. Run Automated Tests (57 Tests)
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

### 4. Run Benchmark Trials
* **Quick 6-trial smoke test:**
  ```powershell
  .\.venv\Scripts\python.exe -m benchmark.runner --run-all --limit 6 --reset-db
  ```
* **Full 450-trial matrix (N=150 per system across 3 seeds):**
  ```powershell
  .\.venv\Scripts\python.exe -m benchmark.runner --run-all --reset-db
  ```
* **Resume an interrupted run:**
  ```powershell
  .\.venv\Scripts\python.exe -m benchmark.runner --run-all --resume
  ```

---

## V0.1 → V0.3 Research & Engineering Roadmap

* **V0.1: Solidify Foundation & Performance Baseline (Current)**
  - Prove reliability countermeasure (0% FCR vs 64% FCR).
  - T0/T1/T2 Verification Trust Hierarchy.
  - Establish baseline performance profiling (Mean, Median, P95 latency).
* **V0.2: Workflow Generalization & Efficiency**
  - Add second workflow: standard web forms.
  - Measure whether contracts, T2 verification, and recovery generalize across workflows without architectural changes.
  - Compare TCR, FCR, step counts, and verification overhead.
* **V0.3: Multi-Model & Efficiency Trade-offs**
  - Benchmark multiple frontier models through the unified `ModelGateway`.
  - Distinguish architectural performance from model-specific capabilities.
  - Analyze latency/cost vs. reliability trade-offs.
* **V1.0: Production Platform**
  - Asynchronous webhook/CDC verification, OAuth2 authorization, distributed job queues, long-running task monitoring.

---

## Baseline Performance Profile (V0.1 Measured Baseline)

Extracted directly from 450-trial mock and 150-trial live Gemini datasets via [`scratch/profile_baseline_latencies.py`](file:///scratch/profile_baseline_latencies.py). Complete report in [`benchmark/BASELINE_PERFORMANCE_PROFILE.md`](file:///benchmark/BASELINE_PERFORMANCE_PROFILE.md).

| Metric | 450-Trial Mock Matrix | 150-Trial Live Gemini (seed 42) |
|---|---|---|
| **Mean Duration** | 4.46 s | 12.14 s |
| **Median (P50)** | 2.69 s | 8.99 s |
| **P90 Duration** | 8.61 s | 18.77 s |
| **P95 Duration** | 15.20 s | 28.59 s |
| **Max Duration** | 18.26 s | 48.16 s |
| **T2 Verification Overhead** | **36.6 ms** (1.0% total time) | **48.5 ms** (0.5% total time) |
| **Browser Startup Overhead** | **2,216.9 ms** (60.6% total time) | **2,158.6 ms** (21.2% total time) |
| **Model Planning (LLM)** | 0.7 ms (mock) | **6,313.2 ms** (62.0% total time) |

> **Key Rule**: Verification overhead is negligible (~36–48 ms). Do not optimize away verification to make TaskPilot faster. Optimization in V0.2/V0.3 focuses on browser context reuse and prompt/action efficiency.

---

## Project Structure

```
ZEYN_AI/
├── src/zeyn/
│   ├── contracts/     # Pydantic GoalContract schemas and compiler
│   ├── core/          # Database models (SQLAlchemy/psycopg) & telemetry
│   ├── gateway/       # ModelGateway interfaces (Gemini, NVIDIA NIM, Mock)
│   ├── policy/        # Security PolicyEngine (ALLOW, BLOCK, ASK)
│   ├── recovery/      # Bounded self-healing recovery manager (<= 3 retries)
│   ├── runtime/       # Execution engines for System A, System B, and System C
│   ├── tools/         # Sandboxed Playwright browser action tools
│   └── verification/  # Section 10E Tier-2 independent verification engine
├── mock_env/          # FastAPI enterprise portal with 6 deterministic fault injection modes
├── benchmark/         # Air-gapped Ground Truth Oracle and batch runner
│   └── results/       # Raw JSON and JSONL per-trial execution datasets
├── tests/             # 57 passing automated tests
└── PROJECT_COMPLETION_REPORT.md  # Detailed V0.1 research prototype report
```
