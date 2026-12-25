"""
SiliconPilot AI - ngspice worker process.

NGSpiceRunner starts this file as a separate Python process. It uses only the standard library and is not
started through multiprocessing.Process: on Windows that would first run the main script again in the new
process, and in the app the main script is the whole Streamlit application.
"""
import ctypes
import math
from multiprocessing import connection
import os
import sys
import time
from typing import Any, List, Tuple

# Why a simulation gave no result. The runner adds the reasons that concern the worker process itself.
INVALID_NETLIST = "invalid_netlist"
NO_CONVERGENCE = "no_convergence"
MISSING_OUTPUT = "missing_output"

# ngspice also reports some netlist mistakes, such as a missing device model, only when the run starts.
# Solver trouble always comes with one of these texts.
_SOLVER_MESSAGES = (
    "singular matrix", "timestep too small", "stepping failed", "no convergence", "failed to converge", "iteration limit",
)


def is_solver_failure(log_lines: List[str]) -> bool:
    """True if ngspice could not solve the circuit, False if it could not use the netlist."""
    return any(text in line.lower() for line in log_lines for text in _SOLVER_MESSAGES)


def run_worker(conn: Any, dll_path: str) -> None:
    """
    Worker process loop for process-isolated ngspice simulation.
    Runs in its own process, loading ngspice.dll into its own clean address space.
    If a simulation crashes or causes an unrecoverable ngspice state, the worker terminates cleanly,
    preventing any memory or static state corruption in the parent process.
    """
    # Ensure DLL directory is in PATH on Windows for dependent DLLs
    if sys.platform == "win32" and dll_path:
        bin_dir = os.path.dirname(dll_path)
        if bin_dir and bin_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory") and bin_dir and os.path.exists(bin_dir):
            try:
                os.add_dll_directory(bin_dir)
            except Exception:
                pass

    SendChar = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p)
    ExitCb = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_bool,
        ctypes.c_bool,
        ctypes.c_int,
        ctypes.c_void_p,
    )

    logs: List[str] = []

    def on_char(msg: bytes, ident: int, user_data: Any) -> int:
        if msg:
            logs.append(msg.decode("utf-8", errors="ignore"))
        return 0

    def on_exit(status: int, immediate: bool, quitexit: bool, ident: int, user_data: Any) -> int:
        logs.append(
            f"stderr ngspice ControlledExit: status={status}, immediate={immediate}, quitexit={quitexit}, ident={ident}"
        )
        return 0

    cb1 = SendChar(on_char)
    cb2 = ExitCb(on_exit)

    try:
        if sys.platform == "win32":
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.LoadLibraryW.restype = ctypes.c_void_p
            kernel32.LoadLibraryW.argtypes = [ctypes.c_wchar_p]
            handle = kernel32.LoadLibraryW(dll_path)
            dll = ctypes.CDLL(dll_path, handle=handle) if handle else ctypes.CDLL(dll_path)
        else:
            dll = ctypes.CDLL(dll_path)

        dll.ngSpice_Init.argtypes = [
            SendChar,
            ctypes.c_void_p,
            ExitCb,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        dll.ngSpice_Init.restype = ctypes.c_int
        dll.ngSpice_Command.argtypes = [ctypes.c_char_p]
        dll.ngSpice_Command.restype = ctypes.c_int
        if hasattr(dll, "ngSpice_Reset"):
            dll.ngSpice_Reset.argtypes = []
            dll.ngSpice_Reset.restype = ctypes.c_int

        r_init = dll.ngSpice_Init(cb1, None, cb2, None, None, None, None)
        if r_init != 0:
            conn.send({"type": "INIT_ERROR", "error": f"ngSpice_Init failed with code {r_init}"})
            return
    except Exception as e:
        conn.send({"type": "INIT_ERROR", "error": str(e)})
        return

    conn.send({"type": "READY", "init_ret": r_init})

    while True:
        try:
            msg = conn.recv()
        except (EOFError, BrokenPipeError):
            break
        if msg == "SHUTDOWN":
            break

        cmd_type = msg.get("type")
        if cmd_type == "RUN_SIM":
            cir_path = msg["cir_path"]
            output_node = msg["output_node"]
            supply_node = msg["supply_node"]
            supply_source = msg["supply_source"]
            ac_out_path = msg.get("ac_out_path")
            tran_out_path = msg.get("tran_out_path")
            run_op = msg.get("run_op", True)
            run_ac = msg.get("run_ac", True)
            run_tran = msg.get("run_tran", True)
            input_node = msg.get("input_node", "vin")
            mosfets = msg.get("mosfets", [])

            logs.clear()
            norm_cir = cir_path.replace("\\", "/")

            def exec_cmd(c_str: str) -> Tuple[int, List[str]]:
                idx = len(logs)
                r = dll.ngSpice_Command(c_str.encode("utf-8"))
                return r, logs[idx:]

            analysis_statuses = {}
            analysis_errors = {}
            op_status = "NOT_REQUESTED"
            ac_status = "NOT_REQUESTED"
            tran_status = "NOT_REQUESTED"

            # 1. Source netlist
            ret_src, l_src = exec_cmd(f"source {norm_cir}")
            src_err = any("error:" in l.lower() or "cannot find" in l.lower() for l in l_src)
            unrec = any("cannot recover and awaits to be reset or detached" in l.lower() for l in l_src)

            if ret_src != 0 or src_err or unrec:
                err_msg = next(
                    (l.strip() for l in l_src if "error:" in l.lower() or "cannot find" in l.lower()),
                    f"Failed to source netlist (exit code {ret_src})",
                )
                exec_cmd("remcirc")
                exec_cmd("destroy all")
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
                conn.send({
                    "success": False,
                    "failure_kind": INVALID_NETLIST,
                    "error_message": f"Netlist error: {err_msg}",
                    "op_status": op_status,
                    "ac_status": ac_status,
                    "tran_status": tran_status,
                    "analysis_statuses": analysis_statuses,
                    "analysis_errors": analysis_errors,
                    "op_output": {},
                    "ac_file": None,
                    "tran_file": None,
                    "logs": list(logs),
                    "must_restart": True,
                })
                continue

            # 2. Run solver
            ret_run, l_run = exec_cmd("run")
            run_abort = any(
                "run simulation(s) aborted" in l.lower()
                or "timestep too small" in l.lower()
                or "singular matrix" in l.lower()
                or "error:" in l.lower()
                for l in l_run
            )
            unrec = unrec or any(
                "cannot recover and awaits to be reset or detached" in l.lower() for l in l_run
            )

            if ret_run != 0 or run_abort or unrec:
                err_msg = next(
                    (l.strip() for l in l_run if "error:" in l.lower() or "aborted" in l.lower() or "singular" in l.lower()),
                    f"SPICE solver execution failed (exit code {ret_run})",
                )
                solver_failed = is_solver_failure(l_run)
                exec_cmd("remcirc")
                exec_cmd("destroy all")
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
                conn.send({
                    "success": False,
                    "failure_kind": NO_CONVERGENCE if solver_failed else INVALID_NETLIST,
                    "error_message": (
                        f"SPICE Convergence / Model Error: {err_msg}" if solver_failed else f"Netlist error: {err_msg}"
                    ),
                    "op_status": op_status,
                    "ac_status": ac_status,
                    "tran_status": tran_status,
                    "analysis_statuses": analysis_statuses,
                    "analysis_errors": analysis_errors,
                    "op_output": {},
                    "ac_file": None,
                    "tran_file": None,
                    "logs": list(logs),
                    "must_restart": True,
                })
                continue

            # 3. Extract AC
            ac_file = None
            if run_ac and ac_out_path:
                ret_pl, l_pl = exec_cmd("setplot ac1")
                plot_err = any("error:" in l.lower() or "cannot find" in l.lower() for l in l_pl)
                if ret_pl != 0 or plot_err:
                    ac_status = "FAILED"
                    analysis_errors["ac"] = f"Failed to switch to ac1 plot (exit code {ret_pl})"
                else:
                    norm_ac = ac_out_path.replace("\\", "/")
                    t_wr_start = time.time()
                    ret_wr, l_wr = exec_cmd(f"wrdata {norm_ac} vdb({output_node}) vp({output_node})")
                    wr_err = any("error:" in l.lower() for l in l_wr)
                    if (
                        ret_wr != 0
                        or wr_err
                        or not os.path.exists(ac_out_path)
                        or os.path.getsize(ac_out_path) == 0
                        or os.path.getmtime(ac_out_path) < (t_wr_start - 1.0)
                    ):
                        ac_status = "FAILED"
                        analysis_errors["ac"] = "AC output vector file missing, empty, stale, or write failed"
                    else:
                        ac_status = "SUCCESS"
                        ac_file = ac_out_path

            # 4. Extract TRAN
            tran_file = None
            if run_tran and tran_out_path:
                ret_pl, l_pl = exec_cmd("setplot tran1")
                plot_err = any("error:" in l.lower() or "cannot find" in l.lower() for l in l_pl)
                if ret_pl != 0 or plot_err:
                    tran_status = "FAILED"
                    analysis_errors["tran"] = f"Failed to switch to tran1 plot (exit code {ret_pl})"
                else:
                    norm_tran = tran_out_path.replace("\\", "/")
                    t_wr_start = time.time()
                    ret_wr, l_wr = exec_cmd(f"wrdata {norm_tran} v({input_node}) v({output_node})")
                    wr_err = any("error:" in l.lower() for l in l_wr)
                    if (
                        ret_wr != 0
                        or wr_err
                        or not os.path.exists(tran_out_path)
                        or os.path.getsize(tran_out_path) == 0
                        or os.path.getmtime(tran_out_path) < (t_wr_start - 1.0)
                    ):
                        tran_status = "FAILED"
                        analysis_errors["tran"] = "Transient output vector file missing, empty, stale, or write failed"
                    else:
                        tran_status = "SUCCESS"
                        tran_file = tran_out_path

            # 5. Extract OP
            op_dict = {}
            if run_op:
                ret_pl, l_pl = exec_cmd("setplot op1")
                plot_err = any("error:" in l.lower() or "cannot find" in l.lower() for l in l_pl)
                if ret_pl != 0 or plot_err:
                    ret_pl2, l_pl2 = exec_cmd("setplot op2")
                    plot_err2 = any("error:" in l.lower() or "cannot find" in l.lower() for l in l_pl2)
                    if ret_pl2 != 0 or plot_err2:
                        op_status = "FAILED"
                        analysis_errors["op"] = f"Failed to switch to op plot (exit code {ret_pl})"
                    else:
                        plot_err = False
                if not plot_err:
                    ret_pr, l_pr = exec_cmd(f"print v({supply_node}) i({supply_source}) v({output_node})")
                    pr_err = any("error:" in l.lower() for l in l_pr)
                    # Parse OP
                    for line in l_pr:
                        line_str = line.strip()
                        if "=" in line_str:
                            parts = line_str.split("=")
                            if len(parts) == 2:
                                k = parts[0].strip().lower()
                                if " " in k:
                                    k = k.split()[-1]
                                try:
                                    v = float(parts[1].strip().split()[0])
                                    if math.isfinite(v):
                                        op_dict[k] = v
                                except Exception:
                                    pass
                    curr_key = f"i({supply_source.lower()})"
                    if ret_pr != 0 or pr_err or curr_key not in op_dict:
                        op_status = "FAILED"
                        analysis_errors["op"] = f"Operating point query missing supply current for source '{supply_source}'"
                    else:
                        op_status = "SUCCESS"

            # 6. Extract MOSFET operating points. Device values follow the last analysis run, so
            # solve the operating point again before reading them.
            device_op = {}
            if op_status == "SUCCESS" and mosfets:
                ret_op, l_op = exec_cmd("op")
                # On failure the device values would be left over from another analysis: read none.
                op_solved = ret_op == 0 and not any("error" in l.lower() for l in l_op)
                for name in mosfets if op_solved else []:
                    values = {}
                    _, l_dev = exec_cmd(f"print @{name}[id] @{name}[vds] @{name}[vdsat]")
                    for line in l_dev:
                        key, _, value = line.partition("=")
                        for quantity in ("id", "vds", "vdsat"):
                            if key.strip().lower().endswith(f"@{name}[{quantity}]"):
                                try:
                                    values[quantity] = float(value.split()[0])
                                except (IndexError, ValueError):
                                    pass
                    if len(values) == 3 and all(math.isfinite(v) for v in values.values()):
                        device_op[name] = values

            # Clean memory plots and circuits
            exec_cmd("remcirc")
            exec_cmd("destroy all")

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

            conn.send({
                "success": overall_success,
                "failure_kind": None if overall_success else MISSING_OUTPUT,
                "error_message": err_summary,
                "op_status": op_status,
                "ac_status": ac_status,
                "tran_status": tran_status,
                "analysis_statuses": analysis_statuses,
                "analysis_errors": analysis_errors,
                "op_output": op_dict,
                "device_op": device_op,
                "unread_devices": [n for n in mosfets if n not in device_op] if run_op else [],
                "ac_file": ac_file,
                "tran_file": tran_file,
                "logs": list(logs),
                "must_restart": not overall_success,
            })


def main() -> None:
    """Connect to the runner through the pipe handle given on the command line."""
    handle, dll_path = int(sys.argv[1]), sys.argv[2]
    connection_type = connection.PipeConnection if sys.platform == "win32" else connection.Connection
    try:
        with connection_type(handle) as conn:
            run_worker(conn, dll_path)
    except (BrokenPipeError, ConnectionResetError):
        pass  # the runner has closed its end


if __name__ == "__main__":
    main()
