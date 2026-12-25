"""The ngspice worker process: starting, failing for a known reason, running concurrently, and ending."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gc
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import types

import pandas as pd
import psutil
import pytest

from src.optimization.candidate_optimizer import CandidateOptimizer
from src.simulation import feedback_db, ngspice_runner as module
from src.simulation.feedback_db import FeedbackDatabase
from src.simulation.ngspice_runner import NGSpiceRunner, SimulationResult
from src.simulation.ngspice_worker import is_solver_failure
from src.simulation.simulation_metrics import SimulationMetricsExtractor
from src.simulation.simulation_validator import SimulationValidator

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "V1 vin 0 DC 1 AC 1\nVDD vdd 0 1.8\nRL vdd 0 1k\n"


def divider(ohms: float) -> str:
    return f"divider\n{SOURCE}R1 vin outp 1k\nR2 outp 0 {ohms}\n.end"


@pytest.fixture
def runner():
    found = NGSpiceRunner()
    if not found.is_available_for_extraction():
        pytest.skip("ngspice DLL is not installed")
    yield found
    found.reset_session()


@pytest.fixture
def fake_worker(tmp_path, monkeypatch):
    """Replace the worker script. The script gets `conn`, the worker's end of the pipe."""
    def use(body: str) -> None:
        script = tmp_path / "worker.py"
        script.write_text(
            "import sys, time, os\nfrom multiprocessing import connection\n"
            "C = connection.PipeConnection if sys.platform == 'win32' else connection.Connection\n"
            f"conn = C(int(sys.argv[1]))\n{body}\n", encoding="utf-8")
        monkeypatch.setattr(module, "_WORKER_SCRIPT", script)
    return use


def run(runner, netlist=divider(1000), **options) -> SimulationResult:
    return runner.run_netlist(netlist, **{"run_ac": False, "run_tran": False, **options})


# --- starting ------------------------------------------------------------------------------------

def test_the_worker_does_not_run_the_main_script_again(runner, tmp_path, monkeypatch):
    """This was the start-up failure: in the app the main script is the whole Streamlit application."""
    marker = tmp_path / "main_was_run"
    script = tmp_path / "app.py"
    script.write_text(f"import time\nopen({str(marker)!r}, 'w').close()\ntime.sleep(30)\n", encoding="utf-8")
    main = types.ModuleType("__main__")
    main.__file__ = str(script)
    monkeypatch.setitem(sys.modules, "__main__", main)
    result = run(runner)
    assert result.success, result.error_message
    assert not marker.exists()


def test_the_worker_starts_from_a_folder_with_spaces_and_accents(runner, tmp_path, monkeypatch):
    folder = tmp_path / "my prüf folder"
    folder.mkdir()
    monkeypatch.setattr(module, "_WORKER_SCRIPT", Path(shutil.copy(module._WORKER_SCRIPT, folder)))
    assert run(runner).success


def test_python_variables_do_not_affect_the_worker(runner, tmp_path, monkeypatch):
    (tmp_path / "ctypes.py").write_text("raise SystemExit('wrong module')", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("PYTHONSTARTUP", str(tmp_path / "ctypes.py"))
    assert run(runner).success


# --- reasons for a failure -----------------------------------------------------------------------

@pytest.mark.parametrize("body, reason", [
    ("sys.exit(3)", "exit code 3"),
    ("os._exit(-1073741819)", "0xC0000005"),
    ("conn.send({'type': 'INIT_ERROR', 'error': 'no DLL'})", "no DLL"),
])
def test_a_worker_that_ends_at_once_is_reported_at_once(runner, fake_worker, body, reason):
    fake_worker(body)
    started = time.perf_counter()
    result = run(runner)
    assert result.failure_kind == "worker_start_failed" and reason in result.error_message
    assert result.analysis_statuses == {"worker": "SPAWN_FAILED"}
    assert "This analysis was not run" in result.error_message
    assert time.perf_counter() - started < module.WORKER_START_TIMEOUT_SEC / 2


def test_a_worker_that_is_too_slow_is_reported_and_ended(runner, fake_worker, monkeypatch):
    fake_worker("time.sleep(60)")
    monkeypatch.setattr(module, "WORKER_START_TIMEOUT_SEC", 1.0)
    launched = []
    original = module._launch_worker
    monkeypatch.setattr(module, "_launch_worker", lambda path: launched.append(original(path)) or launched[-1])
    result = run(runner)
    assert result.failure_kind == "worker_start_failed" and "not ready within 1 seconds" in result.error_message
    assert launched[0][0].poll() is not None and runner._worker_process is None
    assert len(launched) == 1, "a failed start is reported, not repeated"


def test_a_missing_dll_is_a_start_failure(runner, tmp_path):
    broken = tmp_path / "ngspice.dll"
    broken.write_bytes(b"not a library")
    runner.dll_path = str(broken)
    assert run(runner).failure_kind == "worker_start_failed"


def test_crash_and_timeout_are_not_start_failures(runner, fake_worker, monkeypatch):
    genuine = module._WORKER_SCRIPT
    fake_worker("conn.send({'type': 'READY'}); conn.recv(); os._exit(5)")
    result = run(runner)
    assert result.failure_kind == "worker_crashed" and result.analysis_statuses == {"worker": "CRASHED"}
    fake_worker("conn.send({'type': 'READY'}); conn.recv(); time.sleep(60)")
    monkeypatch.setattr(module, "SIMULATION_TIMEOUT_SEC", 1.0)
    result = run(runner)
    assert result.failure_kind == "timeout" and result.analysis_statuses == {"worker": "TIMEOUT"}
    monkeypatch.setattr(module, "_WORKER_SCRIPT", genuine)
    monkeypatch.setattr(module, "SIMULATION_TIMEOUT_SEC", 30.0)
    assert run(runner).success, "the next run starts a new worker"


@pytest.mark.parametrize("cards, kind, text", [
    ("M1 outp vin 0 0 NOPE W=1u L=1u\nR1 vdd outp 1k", "invalid_netlist", "Netlist error"),
    ("X1 outp vin nope", "invalid_netlist", "unknown subckt"),
    ("R1 vin outp {foo}", "invalid_netlist", "Netlist error"),
    ("V2 vin 0 DC 2\nR1 vin outp 1k", "no_convergence", "singular matrix"),
    ("I1 0 outp DC 1\nC1 outp 0 1n", "no_convergence", "singular matrix"),
    ("R1 vin elsewhere 1k", "missing_output", "AC output"),
])
def test_circuit_problems_are_not_simulator_problems(runner, cards, kind, text):
    result = run(runner, f"t\n{SOURCE}{cards}\n.end", run_ac=True)
    assert not result.success and result.failure_kind == kind and text in result.error_message
    assert "worker" not in result.analysis_statuses
    good = run(runner)
    assert good.success and good.failure_kind is None


@pytest.mark.parametrize("line, expected", [
    ("Warning: singular matrix:  check node x", True), ("doAnalyses: TRAN:  Timestep too small; time = 1e-9", True),
    ("Warning: source stepping failed", True), ("No convergence in DC operating point", True), ("doAnalyses: iteration limit reached", True),
    ("Error: circuit not parsed.", False), ("could not find a valid modelname", False),
])
def test_solver_messages_are_recognised(line, expected):
    assert is_solver_failure(["stdout Circuit: t", line]) == expected


@pytest.mark.parametrize("error", [KeyboardInterrupt(), OSError(5, "injected"), ValueError("injected")])
@pytest.mark.parametrize("during_start", [True, False])
def test_an_interrupted_run_never_leaves_its_reply_for_the_next_one(runner, monkeypatch, error, during_start):
    if not during_start:
        assert run(runner).success
    ends = module.connection.Pipe()
    pipe, original = type(ends[0]), type(ends[0]).poll
    armed = [True]

    def poll(self, timeout=0.0):
        ready = original(self, timeout)
        if armed:
            armed.clear()
            raise error
        return ready

    monkeypatch.setattr(pipe, "poll", poll)
    try:
        assert not run(runner, divider(1000)).success
    except KeyboardInterrupt:
        pass
    for ohms in (3000, 4000):
        result = run(runner, divider(ohms))
        assert result.success and result.op_output["v(outp)"] == pytest.approx(ohms / (1000 + ohms), rel=1e-5)


def test_a_missing_backend_has_its_own_reason(runner):
    runner._backend = None
    assert run(runner).failure_kind == "backend_unavailable"


# --- the same distinction in results, records and on the page -----------------------------------------

NOT_STARTED = SimulationResult(
    False, error_message="Could not start ngspice worker process: x.", failure_kind="worker_start_failed",
    op_status="FAILED", ac_status="FAILED", analysis_statuses={"worker": "SPAWN_FAILED"},
)
NOT_CONVERGED = SimulationResult(
    False, error_message="SPICE Convergence / Model Error: x", failure_kind="no_convergence", op_status="FAILED", ac_status="FAILED",
)


def test_a_start_failure_is_no_verdict_on_the_circuit():
    extractor, validator = SimulationMetricsExtractor(), SimulationValidator()
    metrics = extractor.extract(NOT_STARTED, None)
    report = validator.validate_candidate({}, metrics, "A", "miller_2stage")
    assert metrics.convergence_status.startswith("Not simulated") and metrics.dc_gain_db is None
    assert report.validation_verdict.startswith("NOT SIMULATED") and "nothing about the circuit" in report.engineering_summary
    metrics = extractor.extract(NOT_CONVERGED, None)
    assert metrics.convergence_status.startswith("Failed: SPICE Convergence")
    assert validator.validate_candidate({}, metrics, "A", "miller_2stage").validation_verdict.startswith("REJECTED")


OK_AC = SimulationResult(True, op_status="SUCCESS", ac_status="SUCCESS")
OK_TRAN = SimulationResult(True, tran_status="SUCCESS")
CUT_OFF = replace(OK_AC, device_op={"mn1": {"id": 0.0, "vds": 1.0, "vdsat": 0.1}})
BAD_NETLIST = replace(NOT_CONVERGED, error_message="Netlist error: x", failure_kind="invalid_netlist")


@pytest.mark.parametrize("ac, tran, status, verdict", [
    (NOT_STARTED, NOT_STARTED, "Not simulated", "NOT SIMULATED"),
    (NOT_CONVERGED, NOT_STARTED, "Failed: SPICE Convergence", "REJECTED"),
    (BAD_NETLIST, NOT_STARTED, "Failed: Netlist error", "REJECTED"),
    (NOT_STARTED, NOT_CONVERGED, "Failed: SPICE Convergence", "REJECTED"),
    (OK_AC, NOT_STARTED, "Partly simulated", "INCOMPLETE"),
    (NOT_STARTED, OK_TRAN, "Partly simulated", "INCOMPLETE"),
    (CUT_OFF, NOT_STARTED, "Partly simulated", "REJECTED"),
])
def test_a_start_failure_does_not_hide_what_the_other_analysis_found(ac, tran, status, verdict):
    metrics = SimulationMetricsExtractor().extract(ac, None, None, sim_result_tran=tran)
    assert metrics.convergence_status.startswith(status)
    assert metrics.simulator_did_not_start == (status == "Not simulated")
    assert metrics.bias_status == ("invalid" if ac is CUT_OFF else "not_checked")
    assert SimulationValidator().validate_candidate({}, metrics, "A", "miller_2stage").validation_verdict.startswith(verdict)


@pytest.mark.parametrize("result, records, words", [
    (NOT_STARTED, 0, "simulator did not start for 1 of 1"),
    (NOT_CONVERGED, 1, "Stability gating eliminated all candidates."),
])
def test_only_real_results_are_recorded(monkeypatch, tmp_path, result, records, words):
    monkeypatch.setattr(feedback_db, "DEFAULT_DB_PATH", str(tmp_path / "records.db"))
    saved = []
    monkeypatch.setattr(FeedbackDatabase, "record_simulation", lambda self, **values: saved.append(values))
    monkeypatch.setattr(NGSpiceRunner, "is_available", lambda self: True)
    monkeypatch.setattr(NGSpiceRunner, "is_available_for_extraction", lambda self: True)
    monkeypatch.setattr(NGSpiceRunner, "run_netlist", lambda self, *args, **options: result)
    candidates = pd.DataFrame([{"candidate_id": "A", "pareto_rank": 1, "transistor_width_W": 40.0, "transistor_length_L": 0.5}])
    outcome = CandidateOptimizer().run_simulation_validation(candidates, top_k=1, topology="miller_2stage", record_in_db=True)
    assert len(saved) == records and outcome["winner_id"] is None and words in outcome["winner_justification"]


def test_the_page_says_that_nothing_was_simulated(monkeypatch):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string(
        "from dashboard.pages.simulation_studio import show_simulation_status\n"
        "from src.simulation.simulation_metrics import ExtractedMetrics\n"
        "show_simulation_status(ExtractedMetrics(convergence_status='Not simulated: x'), 'miller_2stage', 0.1)"
    ).run()
    assert not app.exception and "Simulation did not run" in app.error[0].value
    assert not any("completed" in item.value for item in app.warning)


# --- concurrent use ----------------------------------------------------------------------------------

def _check_dividers(runners, jobs: int, threads: int) -> None:
    """Every job must get the answer to its own circuit, also while other jobs make the worker restart."""
    def job(index: int):
        if index % 5 == 4:
            return index, run(runners[index % len(runners)], f"bad\n{SOURCE}X1 outp vin nope{index}\n.end")
        return index, run(runners[index % len(runners)], divider(1000.0 + index))

    with ThreadPoolExecutor(threads) as pool:
        for index, result in pool.map(job, range(jobs)):
            if index % 5 == 4:
                assert result.failure_kind == "invalid_netlist" and f"nope{index}" in " ".join(result.log_messages)
                assert sum("unknown subckt" in line for line in result.log_messages) == 1, "log lines of another run"
            else:
                assert result.success, result.error_message
                ohms = 1000.0 + index
                assert result.op_output["v(outp)"] == pytest.approx(ohms / (1000.0 + ohms), rel=1e-5)


def test_threads_share_one_runner(runner):
    _check_dividers([runner], jobs=40, threads=8)


def test_runners_work_side_by_side(runner):
    runners = [NGSpiceRunner() for _ in range(4)]
    try:
        _check_dividers(runners, jobs=40, threads=8)
        assert len({item._worker_process.pid for item in runners if item._worker_process}) > 1
    finally:
        for item in runners:
            item.reset_session()


# --- ending ------------------------------------------------------------------------------------------

def test_the_worker_ends_with_its_runner(runner):
    assert run(runner).success
    first = runner._worker_process
    runner.reset_session()
    assert first.poll() is not None
    other = NGSpiceRunner()
    assert run(other).success
    second = other._worker_process
    del other
    gc.collect()
    assert second.poll() is not None


def test_a_busy_worker_ends_with_its_runner(runner, fake_worker):
    fake_worker("conn.send({'type': 'READY'}); time.sleep(60)")
    other = NGSpiceRunner()
    with other._worker_lock:
        assert other._ensure_worker_locked() is None
    process = other._worker_process
    assert not psutil.Process(process.pid).children(), "the process is the worker itself, not a launcher"
    del other
    gc.collect()
    assert process.poll() is not None


@pytest.mark.parametrize("ending", ["", "os._exit(0)"], ids=["normal exit", "killed"])
def test_no_worker_is_left_behind_when_the_app_ends(runner, ending):
    code = (
        "import os, sys\nfrom src.simulation.ngspice_runner import NGSpiceRunner\nr = NGSpiceRunner()\n"
        f"assert r.run_netlist({divider(1000)!r}, run_ac=False, run_tran=False).success\n"
        f"print('PID', r._worker_process.pid, flush=True)\n{ending}\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120, env=os.environ)
    pid = int(done.stdout.split("PID")[1].split()[0])
    deadline = time.monotonic() + 10
    while psutil.pid_exists(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not psutil.pid_exists(pid)
