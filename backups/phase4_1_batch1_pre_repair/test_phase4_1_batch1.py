"""
Phase 4.1 Batch 1 Test Suite — Simulation Reliability and Power Measurement Repair
Tests:
- Failed ngspice commands and per-analysis status tracking
- Missing AC or transient outputs and incomplete simulation rejection
- Empty or malformed simulation files
- Missing operating-point current and removal of 80 µA fallback
- Wrong supply-source name handling
- Positive and negative current conventions under SPICE polarity
- NaN and infinite values handling in vectors and OP
- Prevention of incomplete results entering the feedback database
- CLI backend contract disclosure
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.simulation.ngspice_runner import NGSpiceRunner, SimulationResult
from src.simulation.netlist_manager import NetlistManager
from src.simulation.simulation_parser import SimulationParser, ACSimulationData, TranSimulationData
from src.simulation.simulation_metrics import SimulationMetricsExtractor, ExtractedMetrics
from src.simulation.simulation_validator import SimulationValidator
from src.simulation.feedback_db import FeedbackDatabase
from src.optimization.candidate_optimizer import CandidateOptimizer


class TestPhase41Batch1(unittest.TestCase):
    """Unit and integration tests for Phase 4.1 Batch 1 repairs."""

    @classmethod
    def setUpClass(cls):
        cls.runner = NGSpiceRunner()
        cls.net_mgr = NetlistManager()
        cls.parser = SimulationParser()
        cls.extractor = SimulationMetricsExtractor()
        cls.validator = SimulationValidator()
        cls.db_path = os.path.join(tempfile.gettempdir(), f"test_p41_db_{os.getpid()}.db")
        cls.db = FeedbackDatabase(db_path=cls.db_path)
        cls.optimizer = CandidateOptimizer()

    @classmethod
    def tearDownClass(cls):
        if os.path.exists(cls.db_path):
            try:
                os.remove(cls.db_path)
            except Exception:
                pass

    def test_01_failed_ngspice_command_reporting(self):
        """Validates that a syntax error or failed command marks analysis as FAILED and success=False."""
        bad_netlist = """* Malformed Netlist Test
V1 in 0 DC 1 AC 1
R1 in out INVALID_SYNTAX_VALUE
.ac dec 10 1 10k
.end
"""
        res = self.runner.run_netlist(bad_netlist, run_ac=True, run_tran=False, run_op=True)
        self.assertFalse(res.success, "Simulation with syntax error must fail.")
        self.assertEqual(res.ac_status, "FAILED")
        self.assertIsNotNone(res.error_message)

    def test_02_missing_ac_output_handling(self):
        """Validates that missing or ungenerated AC output is flagged as invalid and metrics are None."""
        data = self.parser.parse_ac_file(None)
        self.assertFalse(data.is_valid)
        self.assertIn("does not exist", data.error_message)

        dummy_sim = SimulationResult(
            success=False,
            ac_status="FAILED",
            op_status="SUCCESS",
            analysis_statuses={"ac": "FAILED", "op": "SUCCESS"},
            error_message="AC vector missing"
        )
        metrics = self.extractor.extract(dummy_sim, ac_data=data, tran_data=None)
        self.assertIsNone(metrics.dc_gain_db, "DC Gain must be None when AC data missing.")
        self.assertIsNone(metrics.gain_bandwidth_product_hz, "GBW must be None when AC data missing.")
        self.assertIsNone(metrics.phase_margin_deg, "Phase margin must be None when AC data missing.")
        self.assertNotEqual(metrics.convergence_status, "Converged", "Incomplete AC must never be labeled Converged.")
        self.assertIn("Failed", metrics.convergence_status)

    def test_03_missing_transient_output_handling(self):
        """Validates that missing or ungenerated transient output marks slew rate and settling time as None."""
        data = self.parser.parse_tran_file("non_existent_file_path_12345.txt")
        self.assertFalse(data.is_valid)

        dummy_sim = SimulationResult(
            success=False,
            tran_status="FAILED",
            analysis_statuses={"tran": "FAILED"},
            error_message="Transient output missing"
        )
        metrics = self.extractor.extract(dummy_sim, ac_data=None, tran_data=data)
        self.assertIsNone(metrics.slew_rate_v_per_us, "Slew rate must be None when transient data missing.")
        self.assertIsNone(metrics.settling_time_ns, "Settling time must be None when transient data missing.")
        self.assertNotEqual(metrics.convergence_status, "Converged", "Incomplete transient must never be labeled Converged.")

    def test_04_empty_or_malformed_simulation_files(self):
        """Validates parser rejection of empty files, text-only files, or non-numeric contents."""
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("")  # 0 bytes
            empty_path = f.name

        try:
            ac_res = self.parser.parse_ac_file(empty_path)
            self.assertFalse(ac_res.is_valid)
            self.assertIn("empty", ac_res.error_message)

            tran_res = self.parser.parse_tran_file(empty_path)
            self.assertFalse(tran_res.is_valid)
            self.assertIn("empty", tran_res.error_message)
        finally:
            os.remove(empty_path)

        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("text_header only without numbers\nanother header line\n")
            text_path = f.name

        try:
            ac_res = self.parser.parse_ac_file(text_path)
            self.assertFalse(ac_res.is_valid)
            self.assertIn("Insufficient", ac_res.error_message)
        finally:
            os.remove(text_path)

    def test_05_nan_and_infinite_values_rejection(self):
        """Validates that NaN or Inf in vectors or OP results are caught and marked unavailable."""
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("100.0  50.0  100.0  180.0\n1000.0  NaN  1000.0  160.0\n")
            nan_path = f.name

        try:
            ac_res = self.parser.parse_ac_file(nan_path)
            self.assertFalse(ac_res.is_valid)
            self.assertIn("non-finite", ac_res.error_message)
        finally:
            os.remove(nan_path)

        # Test NaN in OP dict
        op_nan = {"v(vdd)": 1.8, "i(vdd)": float("nan")}
        p_w, p_mw, i_ua, prov, note = self.extractor._extract_power_metrics(op_nan, supply_source="VDD")
        self.assertIsNone(p_w)
        self.assertIsNone(p_mw)
        self.assertIsNone(i_ua)
        self.assertEqual(prov, "unavailable")
        self.assertIn("non-finite", note)

    def test_06_missing_operating_point_current_no_fallback(self):
        """
        Validates that missing OP current marks power as unavailable (None)
        and absolutely does NOT substitute the old 80 µA fallback.
        """
        op_no_current = {"v(vdd)": 1.8, "v(outp)": 0.9}
        p_w, p_mw, i_ua, prov, note = self.extractor._extract_power_metrics(op_no_current, supply_source="VDD")
        self.assertIsNone(p_w, "Power must be None when current is missing.")
        self.assertIsNone(p_mw, "Power mW must be None when current is missing.")
        self.assertIsNone(i_ua, "Supply current must be None when current is missing.")
        self.assertEqual(prov, "unavailable")
        self.assertIn("not found", note)
        # Explicit check: old fallback was 80 µA * 1.8 V = 0.144 mW
        self.assertNotEqual(p_mw, 0.144, "Old 80 µA fallback must never be returned.")

    def test_07_wrong_supply_source_name(self):
        """Validates that querying a non-existent supply source name fails cleanly with explanation."""
        op_data = {"v(vdd)": 1.8, "i(vdd)": -1.0e-4}
        # netlist specifies supply_source="VCC_AUX", which does not exist in op_data
        p_w, p_mw, i_ua, prov, note = self.extractor._extract_power_metrics(op_data, supply_source="VCC_AUX")
        self.assertIsNone(p_w)
        self.assertEqual(prov, "unavailable")
        self.assertIn("VCC_AUX", note)

    def test_08_positive_and_negative_current_conventions(self):
        """
        Validates SPICE branch current polarity:
        In SPICE, current leaving positive terminal of source has i_source < 0.
        i_delivered = -i_source.
        """
        # Power delivery to circuit: i(vdd) = -1.5e-4 A (150 µA delivered) at 1.8 V
        op_delivering = {"v(vdd)": 1.8, "i(vdd)": -1.5e-4}
        p_w, p_mw, i_ua, prov, note = self.extractor._extract_power_metrics(op_delivering, supply_source="VDD")
        self.assertAlmostEqual(p_w, 1.8 * 1.5e-4, places=6)
        self.assertAlmostEqual(p_mw, 0.27, places=4)
        self.assertAlmostEqual(i_ua, 150.0, places=2)
        self.assertEqual(prov, "spice_op_simulation")
        self.assertIsNone(note)

        # Current pushed into supply: i(vdd) = +5.0e-5 A
        op_sink = {"v(vdd)": 1.8, "i(vdd)": 5.0e-5}
        p_w, p_mw, i_ua, prov, note = self.extractor._extract_power_metrics(op_sink, supply_source="VDD")
        self.assertAlmostEqual(p_mw, -0.09, places=4)
        self.assertAlmostEqual(i_ua, -50.0, places=2)

    def test_09_cli_backend_unsupported_contract(self):
        """Validates that CLI backend is truthfully reported as unsupported for vector extraction."""
        res_cli = self.runner._run_via_cli("dummy.cir", start_time=0.0)
        self.assertFalse(res_cli.success)
        self.assertEqual(res_cli.op_status, "UNSUPPORTED")
        self.assertEqual(res_cli.ac_status, "UNSUPPORTED")
        self.assertEqual(res_cli.tran_status, "UNSUPPORTED")
        self.assertIn("CLI backend does not implement the vector output contract", res_cli.error_message)
        self.assertFalse(self.runner.is_available_for_extraction() if self.runner._backend == "cli" else False)

    def test_10_prevention_of_incomplete_results_in_feedback_db(self):
        """Validates that non-converged or incomplete simulations CANNOT be marked verified for retraining."""
        # 1. Direct record attempt with failed status and verified=True
        rec_id = self.db.record_simulation(
            circuit_id="INCOMPLETE_TEST",
            topology="miller_2stage",
            parameters={"w": 30},
            ml_predictions={"gain": 50},
            spice_results={},
            errors={},
            simulation_status="Incomplete: AC invalid",
            verified_for_training=True,  # Caller asks to verify
        )

        all_recs = self.db.get_all_records()
        row = all_recs[all_recs["record_id"] == rec_id].iloc[0]
        self.assertEqual(row["verified_for_training"], 0, "Incomplete simulation must be forced to verified=0.")

        verified_recs = self.db.get_verified_records_for_retraining()
        self.assertNotIn(rec_id, verified_recs["record_id"].values)

        # 2. Attempt manual mark_as_verified on un-converged record
        res_mark = self.db.mark_as_verified(rec_id, verified=True)
        self.assertFalse(res_mark, "mark_as_verified must reject non-converged records.")

        all_recs_after = self.db.get_all_records()
        row_after = all_recs_after[all_recs_after["record_id"] == rec_id].iloc[0]
        self.assertEqual(row_after["verified_for_training"], 0)

    def test_11_real_ngspice_power_measurement_parity(self):
        """
        Integration test with live ngspice DLL on Two-Stage Miller OTA.
        Verifies actual measured supply current is negative, power is calculated accurately,
        and differs from the old 0.144 mW fallback.
        """
        if not self.runner.is_available():
            self.skipTest("ngspice DLL not available")

        params = {"transistor_width_W": 40.0, "transistor_length_L": 0.5, "multiplicity": 2, "ibias_ua": 20.0}
        cir = self.net_mgr.generate_netlist("miller_2stage", params, mode="ac")
        res = self.runner.run_netlist(cir, run_ac=True, run_tran=False, run_op=True, supply_source="VDD")

        self.assertTrue(res.success)
        self.assertEqual(res.op_status, "SUCCESS")
        self.assertIn("i(vdd)", res.op_output)
        i_vdd = res.op_output["i(vdd)"]
        self.assertLess(i_vdd, 0.0, "i(vdd) must be negative under SPICE delivery convention.")

        ac_data = self.parser.parse_ac_file(res.ac_file)
        metrics = self.extractor.extract(res, ac_data=ac_data, supply_source="VDD")

        self.assertIsNotNone(metrics.power_consumption_mw)
        self.assertGreater(metrics.power_consumption_mw, 0.15, "Miller OTA with 20uA bias draws >0.15 mW.")
        self.assertNotEqual(metrics.power_consumption_mw, 0.144, "Must not equal the old 0.144 mW fallback.")


if __name__ == "__main__":
    unittest.main()

