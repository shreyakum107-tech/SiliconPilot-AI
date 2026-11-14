"""
SiliconPilot AI - ngspice Runner Module
Executes electrical simulations using ngspice shared library C API (via ctypes)
or ngspice CLI batch execution.
"""

import os
import sys
import time
import math
import shutil
import ctypes
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
from src.utils.logger import get_logger

logger = get_logger("src.simulation.ngspice_runner")

# Common ngspice library installation paths on Windows / Linux / macOS
DEFAULT_DLL_SEARCH_PATHS = [
    r"C:\Program Files\KiCad\9.0\bin\ngspice.dll",
    r"C:\Program Files\KiCad\8.0\bin\ngspice.dll",
    r"C:\Program Files\ngspice\bin\ngspice.dll",
    r"C:\msys64\mingw64\bin\libngspice.dll",
    "/usr/lib/x86_64-linux-gnu/libngspice.so",
    "/usr/local/lib/libngspice.so",
    "/opt/homebrew/lib/libngspice.dylib",
]


@dataclass
class SimulationResult:
    """Dataclass holding the outcome of a SPICE simulation run with per-analysis status tracking."""
    success: bool
    ac_file: Optional[str] = None
    tran_file: Optional[str] = None
    op_output: Dict[str, float] = field(default_factory=dict)
    log_messages: List[str] = field(default_factory=list)
    execution_time_sec: float = 0.0
    error_message: Optional[str] = None
    backend_info: str = "ngspice"
    op_status: str = "NOT_REQUESTED"     # "SUCCESS", "FAILED", "NOT_REQUESTED", "ERROR", "UNSUPPORTED"
    ac_status: str = "NOT_REQUESTED"     # "SUCCESS", "FAILED", "NOT_REQUESTED", "ERROR", "UNSUPPORTED"
    tran_status: str = "NOT_REQUESTED"   # "SUCCESS", "FAILED", "NOT_REQUESTED", "ERROR", "UNSUPPORTED"
    analysis_statuses: Dict[str, str] = field(default_factory=dict)
    analysis_errors: Dict[str, str] = field(default_factory=dict)


class NGSpiceRunner:
    """
    Direct interface to ngspice simulation engine.
    Supports in-memory ctypes integration with ngspice.dll as well as CLI subprocess fallback.
    """

    def __init__(self, dll_path: Optional[str] = None, cli_path: Optional[str] = None):
        self.dll_path = dll_path or os.environ.get("NGSPICE_DLL")
        self.cli_path = cli_path or os.environ.get("NGSPICE_CLI")
        self._dll: Optional[ctypes.CDLL] = None
        self._backend: Optional[str] = None  # "dll" or "cli" or None
        self._log_buffer: List[str] = []
        self._cb_char_ref = None  # Must retain reference to prevent GC crash in ctypes
        self._init_backend()

    def _init_backend(self) -> None:
        """Locates and initializes the ngspice backend."""
        # 1. Try specified or default DLL paths
        search_paths = [self.dll_path] if self.dll_path else []
        search_paths.extend(DEFAULT_DLL_SEARCH_PATHS)

        for path in search_paths:
            if path and os.path.exists(path):
                try:
                    dll = ctypes.CDLL(path)
                    if hasattr(dll, "ngSpice_Init") and hasattr(dll, "ngSpice_Command"):
                        self._setup_ctypes(dll)
                        self._dll = dll
                        self.dll_path = path
                        self._backend = "dll"
                        logger.info(f"Initialized ngspice DLL backend: {path}")
                        return
                except Exception as e:
                    logger.debug(f"Could not load ngspice DLL at {path}: {e}")

        # 2. Try CLI in PATH
        cli = self.cli_path or shutil.which("ngspice") or shutil.which("ngspice.exe")
        if cli:
            self.cli_path = cli
            self._backend = "cli"
            logger.info(f"Initialized ngspice CLI backend: {cli}")
            return

        logger.warning(
            "ngspice could not be detected. SPICE electrical simulations will be unavailable "
            "until ngspice is configured."
        )

    def _setup_ctypes(self, dll: ctypes.CDLL) -> None:
        """Sets up function prototypes and callbacks for ctypes ngspice binding."""
        SendChar = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p)

        dll.ngSpice_Init.argtypes = [
            SendChar,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        dll.ngSpice_Init.restype = ctypes.c_int

        dll.ngSpice_Command.argtypes = [ctypes.c_char_p]
        dll.ngSpice_Command.restype = ctypes.c_int

        def on_char(msg: bytes, ident: int, user_data: Any) -> int:
            if msg:
                s = msg.decode("utf-8", errors="ignore")
                self._log_buffer.append(s)
            return 0

        self._cb_char_ref = SendChar(on_char)
        dll.ngSpice_Init(self._cb_char_ref, None, None, None, None, None, None)

    def is_available(self) -> bool:
        """Returns True if a working ngspice backend is loaded."""
        return self._backend is not None

    def is_available_for_extraction(self) -> bool:
        """
        Returns True only if the active backend satisfies the full vector extraction contract.
        Currently, only the in-memory shared library DLL satisfies this contract.
        """
        return self._backend == "dll"

    def get_backend_info(self) -> str:
        """Returns human-readable info about the active ngspice backend."""
        if self._backend == "dll":
            return f"ngspice Shared Library DLL ({self.dll_path})"
        elif self._backend == "cli":
            return f"ngspice CLI Executable ({self.cli_path}) [Extraction Unsupported: DLL required]"
        return "ngspice Not Available"

    def _exec_cmd(self, cmd_str: str) -> Tuple[int, List[str]]:
        """Executes a single ngspice command and returns (return_code, new_logs)."""
        idx_start = len(self._log_buffer)
        ret = self._dll.ngSpice_Command(cmd_str.encode("utf-8"))
        new_logs = self._log_buffer[idx_start:]
        return ret, new_logs

    def run_netlist(
        self,
        netlist_content: str,
        output_node: str = "outp",
        supply_node: str = "vdd",
        supply_source: str = "VDD",
        run_ac: bool = True,
        run_tran: bool = True,
        run_op: bool = True,
        ac_sweep: str = "dec 20 1k 100Meg",
        tran_step_stop: str = "0.1n 50n",
    ) -> SimulationResult:
        """
        Executes a complete SPICE simulation run on the provided netlist string with per-analysis validation.

        Args:
            netlist_content: Full SPICE netlist string including .end.
            output_node: Signal output node for AC/Transient measurement.
            supply_node: Positive power supply node name (e.g. 'vdd').
            supply_source: Voltage source name (e.g. 'VDD').
            run_ac: Whether to execute AC frequency sweep.
            run_tran: Whether to execute transient time-domain simulation.
            run_op: Whether to execute DC operating point analysis.
            ac_sweep: Parameter string for AC sweep (e.g. 'dec 20 1k 100Meg').
            tran_step_stop: Step and stop time for transient (e.g. '0.1n 50n').

        Returns:
            SimulationResult with per-analysis statuses, error messages, and vector file paths.
        """
        if not self.is_available():
            return SimulationResult(
                success=False,
                error_message="ngspice simulation backend is not available.",
                backend_info="None",
                op_status="FAILED" if run_op else "NOT_REQUESTED",
                ac_status="FAILED" if run_ac else "NOT_REQUESTED",
                tran_status="FAILED" if run_tran else "NOT_REQUESTED",
                analysis_statuses={"backend": "NOT_AVAILABLE"},
            )

        start_time = time.perf_counter()
        self._log_buffer.clear()

        # Temporary files for netlist and output vectors
        temp_dir = tempfile.gettempdir()
        cir_fd, cir_path = tempfile.mkstemp(suffix=".cir", prefix="sp_sim_")
        os.close(cir_fd)

        ac_out_path = os.path.join(temp_dir, f"sp_ac_{os.getpid()}_{int(time.time()*1000)}.txt")
        tran_out_path = os.path.join(temp_dir, f"sp_tran_{os.getpid()}_{int(time.time()*1000)}.txt")

        try:
            # Prepare netlist
            netlist_lines = netlist_content.strip().splitlines()
            cleaned_lines = []
            for line in netlist_lines:
                sline = line.strip().lower()
                if sline == ".end":
                    continue
                if run_ac and sline.startswith(".ac"):
                    continue
                if run_tran and sline.startswith(".tran"):
                    continue
                if run_op and sline.startswith(".op"):
                    continue
                cleaned_lines.append(line)

            if run_op:
                cleaned_lines.append(".op")
            if run_ac:
                cleaned_lines.append(f".ac {ac_sweep}")
            if run_tran:
                cleaned_lines.append(f".tran {tran_step_stop}")
            cleaned_lines.append(".end\n")

            full_netlist = "\n".join(cleaned_lines)
            with open(cir_path, "w", encoding="utf-8") as f:
                f.write(full_netlist)

            # Execution via DLL backend
            if self._backend == "dll":
                return self._run_via_dll(
                    cir_path=cir_path,
                    output_node=output_node,
                    supply_node=supply_node,
                    supply_source=supply_source,
                    ac_out_path=ac_out_path if run_ac else None,
                    tran_out_path=tran_out_path if run_tran else None,
                    run_op=run_op,
                    run_ac=run_ac,
                    run_tran=run_tran,
                    start_time=start_time,
                )
            else:
                return self._run_via_cli(
                    cir_path=cir_path,
                    start_time=start_time,
                )

        except Exception as e:
            exec_time = time.perf_counter() - start_time
            logger.error(f"Simulation execution failed: {e}", exc_info=True)
            return SimulationResult(
                success=False,
                error_message=f"Simulation error: {str(e)}",
                execution_time_sec=exec_time,
                log_messages=list(self._log_buffer),
                backend_info=self.get_backend_info(),
                op_status="FAILED" if run_op else "NOT_REQUESTED",
                ac_status="FAILED" if run_ac else "NOT_REQUESTED",
                tran_status="FAILED" if run_tran else "NOT_REQUESTED",
                analysis_statuses={"exception": str(e)},
            )
        finally:
            if os.path.exists(cir_path):
                try:
                    os.remove(cir_path)
                except Exception:
                    pass

    def _run_via_dll(
        self,
        cir_path: str,
        output_node: str,
        supply_node: str,
        supply_source: str,
        ac_out_path: Optional[str],
        tran_out_path: Optional[str],
        run_op: bool,
        run_ac: bool,
        run_tran: bool,
        start_time: float,
    ) -> SimulationResult:
        """Executes simulation commands via ctypes ngspice DLL with per-command return code validation."""
        norm_cir = cir_path.replace("\\", "/")

        analysis_statuses = {}
        analysis_errors = {}
        op_status = "NOT_REQUESTED"
        ac_status = "NOT_REQUESTED"
        tran_status = "NOT_REQUESTED"

        # 1. Source netlist
        ret_source, logs_source = self._exec_cmd(f"source {norm_cir}")
        source_has_error = any("error:" in l.lower() or "cannot find" in l.lower() for l in logs_source)
        if ret_source != 0 or source_has_error:
            err_msg = next((l.strip() for l in logs_source if "error:" in l.lower()), f"Failed to source netlist (exit code {ret_source})")
            if run_op:
                op_status = "FAILED"
                analysis_errors["op"] = err_msg
            if run_ac:
                ac_status = "FAILED"
                analysis_errors["ac"] = err_msg
            if run_tran:
                tran_status = "FAILED"
                analysis_errors["tran"] = err_msg
            analysis_statuses.update({"op": op_status, "ac": ac_status, "tran": tran_status})
            return SimulationResult(
                success=False,
                error_message=err_msg,
                execution_time_sec=time.perf_counter() - start_time,
                log_messages=list(self._log_buffer),
                backend_info=self.get_backend_info(),
                op_status=op_status,
                ac_status=ac_status,
                tran_status=tran_status,
                analysis_statuses=analysis_statuses,
                analysis_errors=analysis_errors,
            )

        # 2. Run simulation solver
        ret_run, logs_run = self._exec_cmd("run")
        run_has_abort = any(
            "run simulation(s) aborted" in l.lower()
            or "timestep too small" in l.lower()
            or "singular matrix" in l.lower()
            or "error:" in l.lower()
            for l in logs_run
        )
        if ret_run != 0 or run_has_abort:
            err_msg = next(
                (l.strip() for l in logs_run if "error:" in l.lower() or "aborted" in l.lower() or "singular" in l.lower()),
                f"SPICE solver execution failed (exit code {ret_run})"
            )
            self._dll.ngSpice_Command(b"destroy all")
            if run_op:
                op_status = "FAILED"
                analysis_errors["op"] = err_msg
            if run_ac:
                ac_status = "FAILED"
                analysis_errors["ac"] = err_msg
            if run_tran:
                tran_status = "FAILED"
                analysis_errors["tran"] = err_msg
            analysis_statuses.update({"op": op_status, "ac": ac_status, "tran": tran_status})
            return SimulationResult(
                success=False,
                error_message=f"SPICE Convergence / Model Error: {err_msg}",
                execution_time_sec=time.perf_counter() - start_time,
                log_messages=list(self._log_buffer),
                backend_info=self.get_backend_info(),
                op_status=op_status,
                ac_status=ac_status,
                tran_status=tran_status,
                analysis_statuses=analysis_statuses,
                analysis_errors=analysis_errors,
            )

        # 3. Extract AC results
        ac_file = None
        if run_ac and ac_out_path:
            ret_plot, logs_plot = self._exec_cmd("setplot ac1")
            plot_err = any("error:" in l.lower() or "cannot find" in l.lower() for l in logs_plot)
            if ret_plot != 0 or plot_err:
                ac_status = "FAILED"
                analysis_errors["ac"] = f"Failed to switch to ac1 plot (exit code {ret_plot})"
            else:
                norm_ac = ac_out_path.replace("\\", "/")
                ret_wr, logs_wr = self._exec_cmd(f"wrdata {norm_ac} vdb({output_node}) vp({output_node})")
                wr_err = any("error:" in l.lower() for l in logs_wr)
                if ret_wr != 0 or wr_err or not os.path.exists(ac_out_path) or os.path.getsize(ac_out_path) == 0:
                    ac_status = "FAILED"
                    analysis_errors["ac"] = "AC output vector file missing, empty or write failed"
                else:
                    ac_status = "SUCCESS"
                    ac_file = ac_out_path

        # 4. Extract TRAN results
        tran_file = None
        if run_tran and tran_out_path:
            ret_plot, logs_plot = self._exec_cmd("setplot tran1")
            plot_err = any("error:" in l.lower() or "cannot find" in l.lower() for l in logs_plot)
            if ret_plot != 0 or plot_err:
                tran_status = "FAILED"
                analysis_errors["tran"] = f"Failed to switch to tran1 plot (exit code {ret_plot})"
            else:
                norm_tran = tran_out_path.replace("\\", "/")
                ret_wr, logs_wr = self._exec_cmd(f"wrdata {norm_tran} v(vin) v({output_node})")
                wr_err = any("error:" in l.lower() for l in logs_wr)
                if ret_wr != 0 or wr_err or not os.path.exists(tran_out_path) or os.path.getsize(tran_out_path) == 0:
                    tran_status = "FAILED"
                    analysis_errors["tran"] = "Transient output vector file missing, empty or write failed"
                else:
                    tran_status = "SUCCESS"
                    tran_file = tran_out_path

        # 5. Extract DC OP metrics
        op_dict = {}
        if run_op:
            ret_plot, logs_plot = self._exec_cmd("setplot op1")
            plot_err = any("error:" in l.lower() or "cannot find" in l.lower() for l in logs_plot)
            if ret_plot != 0 or plot_err:
                op_status = "FAILED"
                analysis_errors["op"] = f"Failed to switch to op1 plot (exit code {ret_plot})"
            else:
                # Query supply voltage, supply current, and output voltage
                ret_pr, logs_pr = self._exec_cmd(f"print v({supply_node}) i({supply_source}) v({output_node})")
                pr_err = any("error:" in l.lower() for l in logs_pr)
                op_dict = self._parse_op_from_logs(logs_pr, supply_node, supply_source, output_node)
                
                # Check for required supply current
                curr_key = f"i({supply_source.lower()})"
                if ret_pr != 0 or pr_err or curr_key not in op_dict:
                    op_status = "FAILED"
                    analysis_errors["op"] = f"Operating point query missing supply current for source '{supply_source}'"
                else:
                    op_status = "SUCCESS"

        # Clean ngspice internal plots
        self._dll.ngSpice_Command(b"destroy all")

        # Determine overall success: ALL requested analyses must be SUCCESS
        req_checks = []
        if run_ac:
            req_checks.append(ac_status == "SUCCESS")
        if run_tran:
            req_checks.append(tran_status == "SUCCESS")
        if run_op:
            req_checks.append(op_status == "SUCCESS")

        overall_success = len(req_checks) > 0 and all(req_checks)

        analysis_statuses["ac"] = ac_status
        analysis_statuses["tran"] = tran_status
        analysis_statuses["op"] = op_status

        err_summary = None
        if not overall_success and analysis_errors:
            err_summary = "; ".join(f"{k}: {v}" for k, v in analysis_errors.items())

        exec_time = time.perf_counter() - start_time
        return SimulationResult(
            success=overall_success,
            ac_file=ac_file,
            tran_file=tran_file,
            op_output=op_dict,
            log_messages=list(self._log_buffer),
            execution_time_sec=exec_time,
            error_message=err_summary,
            backend_info=self.get_backend_info(),
            op_status=op_status,
            ac_status=ac_status,
            tran_status=tran_status,
            analysis_statuses=analysis_statuses,
            analysis_errors=analysis_errors,
        )

    def _run_via_cli(self, cir_path: str, start_time: float) -> SimulationResult:
        """
        CLI backend fallback.
        Explicitly reports UNSUPPORTED for metric extraction because it does not satisfy
        the required in-memory vector/plot output contract.
        """
        exec_time = time.perf_counter() - start_time
        err_msg = (
            "ngspice CLI backend does not implement the vector output contract "
            "required for physical metric extraction. In-memory DLL backend is required."
        )
        return SimulationResult(
            success=False,
            error_message=err_msg,
            execution_time_sec=exec_time,
            backend_info=self.get_backend_info(),
            op_status="UNSUPPORTED",
            ac_status="UNSUPPORTED",
            tran_status="UNSUPPORTED",
            analysis_statuses={"op": "UNSUPPORTED", "ac": "UNSUPPORTED", "tran": "UNSUPPORTED"},
            analysis_errors={"cli": err_msg},
        )

    def _parse_op_from_logs(
        self, logs: List[str], supply_node: str, supply_source: str, output_node: str
    ) -> Dict[str, float]:
        """Parses node voltages and supply current from printed OP logs."""
        op_data: Dict[str, float] = {}
        for line in logs:
            line_str = line.strip()
            # Example: "v(vdd) = 1.800000e+00", "i(vdd) = -1.02636e-04"
            if "=" in line_str:
                parts = line_str.split("=")
                if len(parts) == 2:
                    k = parts[0].strip().lower()
                    # Strip leading stdout/stderr tags if present
                    if " " in k:
                        k = k.split()[-1]
                    try:
                        v = float(parts[1].strip())
                        if np.isfinite(v):
                            op_data[k] = v
                    except ValueError:
                        pass
        return op_data
