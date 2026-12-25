"""
Validity of simulated op-amp results: operating points, explicit result states, the folded-cascode
load, the settling-time measurement and output parasitics.

Tests using the `spice` fixture run real ngspice and are skipped, never mocked, without it.
"""

import json
import math
import re
import sys

import numpy as np
import pandas as pd
import pytest

from src.optimization.candidate_optimizer import CandidateOptimizer
from src.simulation import feedback_db as feedback_db_module
from src.simulation.feedback_db import FeedbackDatabase
from src.simulation.netlist_manager import NetlistManager
from src.simulation.ngspice_runner import NGSpiceRunner, SimulationResult
from src.simulation.simulation_metrics import METRICS_REVISION, ExtractedMetrics, SimulationMetricsExtractor
from src.simulation.simulation_parser import SimulationParser, TranSimulationData
from src.simulation.simulation_validator import SimulationValidator

NOMINAL = {
    "transistor_width_W": 40.0, "transistor_length_L": 0.5, "multiplicity": 2,
    "ibias_ua": 20.0, "cload_pf": 1.5, "vdd": 1.8,
}
# 100 uA through a 5/2 input pair: VGS alone uses up the 0.9 V common-mode voltage.
NO_HEADROOM = {**NOMINAL, "transistor_width_W": 5.0, "transistor_length_L": 2.0, "multiplicity": 1, "ibias_ua": 100.0}
UNSTABLE = {**NOMINAL, "transistor_width_W": 100.0, "multiplicity": 8, "cload_pf": 3.0, "ccomp_pf": 0.2}

manager = NetlistManager()
parser = SimulationParser()
extractor = SimulationMetricsExtractor()


@pytest.fixture(scope="module")
def spice():
    runner = NGSpiceRunner()
    if not runner.is_available_for_extraction():
        pytest.skip("ngspice shared library not available: real simulation not run")
    return runner


def simulate(runner, topology, params, pex=None):
    """The same AC + transient sequence as Simulation Studio and the optimizer."""
    ac = runner.run_netlist(manager.generate_netlist(topology, params, mode="ac", pex_parasitics=pex), run_tran=False)
    tran = runner.run_netlist(
        manager.generate_netlist(topology, params, mode="tran", pex_parasitics=pex), run_ac=False, run_op=False,
    )
    assert ac.success and tran.success, (ac.error_message, tran.error_message)
    tran_data = parser.parse_tran_file(tran.tran_file)
    metrics = extractor.extract(ac, parser.parse_ac_file(ac.ac_file), tran_data, sim_result_tran=tran)
    return ac, tran_data, metrics


# --------------------------------------------------------------------------
# 1. Operating points
# --------------------------------------------------------------------------

def test_runner_reports_every_transistor(spice):
    ac, _, metrics = simulate(spice, "miller_2stage", NOMINAL)
    assert set(ac.device_op) == {"mnb", "mnt", "mn1", "mn2", "mp1", "mp2", "mp6", "mn7"}
    assert ac.device_op["mnb"]["id"] == pytest.approx(20e-6, rel=1e-3)
    assert abs(ac.device_op["mp6"]["id"]) == pytest.approx(abs(ac.device_op["mn7"]["id"]), rel=1e-3)
    assert metrics.bias_status == "valid" and metrics.convergence_status == "Converged"


def test_device_values_are_the_dc_point_even_after_a_transient(spice):
    netlist = manager.generate_netlist("miller_2stage", NOMINAL, mode="tran")
    alone = spice.run_netlist(netlist, run_ac=False, run_tran=False)
    # Stop while the output is still slewing, far from its DC level.
    both = spice.run_netlist(netlist, run_ac=False, run_tran=True, tran_step_stop="0.1n 15n")
    for name, values in alone.device_op.items():
        assert both.device_op[name] == pytest.approx(values, rel=1e-3, abs=1e-9)


def test_invalid_bias_withholds_misleading_figures(spice):
    ac, _, metrics = simulate(spice, "miller_2stage", NO_HEADROOM)
    assert ac.success  # the solver itself is happy, which is why the check is needed
    assert metrics.bias_status == "invalid" and "MNT" in metrics.bias_issues
    assert metrics.convergence_status.startswith("Invalid bias")
    for value in (metrics.dc_gain_db, metrics.gain_bandwidth_product_hz, metrics.phase_margin_deg,
                  metrics.cutoff_freq_3db_hz, metrics.slew_rate_v_per_us, metrics.settling_time_ns):
        assert value is None
    assert metrics.metric_provenance["dc_gain"] == "unavailable"
    assert metrics.power_consumption_mw > 0  # the supply current is still a real result


def device_width(netlist, name):
    return float(re.search(rf"^{name} .*W=([\d.]+)u", netlist, re.M).group(1))


def test_bias_devices_widen_only_above_the_nominal_current():
    widths = {i: device_width(manager.generate_netlist("miller_2stage", {**NOMINAL, "ibias_ua": i}), "MNT") for i in (5, 20, 100)}
    assert widths == {5: 20.0, 20: 20.0, 100: 100.0}


@pytest.mark.parametrize("ibias, ratio", [(50.0, 15.0), (100.0, 40.0)])
def test_wider_bias_devices_recover_high_current_designs(spice, ibias, ratio):
    """Unscaled bias devices left these designs with an unsaturated tail."""
    params = {**NOMINAL, "transistor_width_W": ratio * 0.5, "multiplicity": 1, "ibias_ua": ibias}
    netlist = manager.generate_netlist("miller_2stage", params)
    ac, _, metrics = simulate(spice, "miller_2stage", params)
    assert metrics.bias_status == "valid"
    assert 0.3 < ac.op_output["v(outp)"] < 1.5
    unscaled = netlist
    for name, width in (("MNB", 10), ("MNT", 20), ("MN7", 40)):
        unscaled = re.sub(rf"(?m)^({name} .*W=)[\d.]+u", rf"\g<1>{width}u", unscaled)
    assert extractor._check_bias(spice.run_netlist(unscaled, run_ac=False, run_tran=False))[0] == "invalid"


@pytest.mark.parametrize("op, expected", [
    ({"id": 1e-5, "vds": 0.3, "vdsat": 0.2}, "valid"),
    ({"id": -1e-5, "vds": -0.3, "vdsat": -0.2}, "valid"),
    ({"id": 1e-5, "vds": 0.1, "vdsat": 0.2}, "invalid"),
    ({"id": 1e-12, "vds": 0.9, "vdsat": 0.0}, "invalid"),
])
def test_region_classification(op, expected):
    assert extractor._check_bias(SimulationResult(success=True, device_op={"m1": op}))[0] == expected


def test_missing_device_data_is_not_called_valid():
    assert extractor._check_bias(SimulationResult(success=True)) == ("not_checked", "")
    good = {"id": 1e-5, "vds": 0.3, "vdsat": 0.2}
    partial = SimulationResult(success=True, device_op={"m1": good}, unread_devices=["m2"])
    assert extractor._check_bias(partial) == ("not_checked", "")


@pytest.mark.parametrize("lost", [["mnt"], ["mnt", "mn7"], None])
def test_unread_devices_make_a_run_incomplete(spice, lost):
    """Losing the very devices that are out of saturation must not turn the result into a valid one."""
    netlist = manager.generate_netlist("miller_2stage", NO_HEADROOM)
    ac = spice.run_netlist(netlist, run_tran=False)
    assert ac.unread_devices == []
    ac.unread_devices = lost or list(ac.device_op)
    ac.device_op = {n: d for n, d in ac.device_op.items() if n not in ac.unread_devices}
    metrics = extractor.extract(ac, parser.parse_ac_file(ac.ac_file), None)
    assert metrics.bias_status != "valid"
    assert metrics.convergence_status != "Converged"
    assert SimulationValidator().validate_candidate({"dc_gain": 17.0}, metrics).validation_verdict.startswith("REJECTED")


def test_runner_names_devices_it_could_not_read(spice):
    # The device exists only inside a subcircuit instance, so "m1" itself cannot be read.
    netlist = """* unreadable device
.model N NMOS (LEVEL=1 VTO=0.45 KP=170U)
.subckt cell d
M1 d d 0 0 N W=10u L=1u
.ends
VDD vdd 0 DC 1.8
R1 vdd outp 10k
X1 outp cell
.op
.end"""
    result = spice.run_netlist(netlist, run_ac=False, run_tran=False)
    assert result.device_op == {} and result.unread_devices == ["m1"]


# --------------------------------------------------------------------------
# 2. Ranking, saving and display
# --------------------------------------------------------------------------

GOOD_RESULTS = {
    "dc_gain_db": 60.0, "phase_margin_deg": 65.0, "power_consumption_mw": 0.2,
    "bias_status": "valid", "analysis_statuses": {"ac": "SUCCESS"},
}


@pytest.mark.parametrize("change, status, saved_as_verified", [
    ({}, "Converged", 1),
    ({"phase_margin_deg": -5.0}, "Converged", 0),
    ({"phase_margin_deg": 0.0}, "Converged", 0),
    ({"bias_status": "invalid", "bias_issues": "MNT not saturated"}, "Converged", 0),
    ({}, "Invalid bias: MNT not saturated", 0),
    ({"metrics_revision": METRICS_REVISION}, "Converged", 1),
    ({"metrics_revision": METRICS_REVISION, "phase_margin_deg": None}, "Converged", 0),
    ({"metrics_revision": METRICS_REVISION, "bias_status": "not_checked"}, "Converged", 0),
])
def test_invalid_and_unstable_runs_cannot_be_verified_for_training(tmp_path, change, status, saved_as_verified):
    db = FeedbackDatabase(str(tmp_path / "records.db"))
    record = db.record_simulation(
        "C1", "miller_2stage", {"W": 40.0}, {}, {**GOOD_RESULTS, **change},
        {"mean_relative_error_pct": 5.0}, simulation_status=status, verified_for_training=True,
    )
    assert db.get_all_records().iloc[0]["verified_for_training"] == saved_as_verified
    assert db.mark_as_verified(record) is bool(saved_as_verified)


@pytest.mark.parametrize("margin, status, verdict", [
    (-20.0, "Converged", "REJECTED (Unstable"),
    (None, "Converged", "INCOMPLETE"),
    (None, "Invalid bias: MNT not saturated", "REJECTED (Invalid bias"),
    (60.0, "Converged", "VALIDATED"),
])
def test_validator_never_validates_unstable_or_invalid_runs(margin, status, verdict):
    metrics = ExtractedMetrics(dc_gain_db=60.0, phase_margin_deg=margin, convergence_status=status)
    report = SimulationValidator().validate_candidate({"dc_gain": 60.0, "phase_margin": 60.0}, metrics)
    assert report.validation_verdict.startswith(verdict)


def test_ranking_and_saving_reject_invalid_and_unstable_candidates(spice, tmp_path, monkeypatch):
    monkeypatch.setattr(feedback_db_module, "DEFAULT_DB_PATH", str(tmp_path / "records.db"))
    predictions = {"dc_gain": 98.0, "gain_bandwidth_product": 60e6, "phase_margin": 65.0, "slew_rate": 17.0,
                   "power_consumption": 0.00025, "pareto_rank": 1}
    candidates = pd.DataFrame([
        {"candidate_id": "invalid", "composite_score": 0.9, **NO_HEADROOM, "ccomp_pf": 2.4, **predictions},
        {"candidate_id": "unstable", "composite_score": 0.8, **UNSTABLE, **predictions},
        {"candidate_id": "low_margin", "composite_score": 0.75, **UNSTABLE, "ccomp_pf": 2.5, **predictions,
         "dc_gain": 112.0, "gain_bandwidth_product": 136e6, "phase_margin": 23.0, "slew_rate": 47.0},
        {"candidate_id": "good", "composite_score": 0.7, **NOMINAL, "ccomp_pf": 2.4, **predictions},
    ])
    result = CandidateOptimizer().run_simulation_validation(candidates, top_k=4, record_in_db=True)
    assert result["winner_id"] == "good"
    verdicts = {c["candidate_id"]: c["verdict"] for c in result["evaluated_candidates"]}
    assert verdicts["invalid"].startswith("REJECTED (Invalid bias")
    assert verdicts["unstable"].startswith("REJECTED (Unstable")
    low = next(c for c in result["evaluated_candidates"] if c["candidate_id"] == "low_margin")
    assert 0 < low["spice_phase_margin"] < 40 and low["mean_rel_error_pct"] < 25
    records = FeedbackDatabase().get_all_records().set_index("circuit_id")
    assert dict(records["verified_for_training"]) == {"invalid": 0, "unstable": 0, "low_margin": 0, "good": 1}
    assert json.loads(records.loc["good", "spice_results_json"])["metrics_revision"] == METRICS_REVISION


@pytest.fixture
def studio(tmp_path, monkeypatch):
    """Simulation Studio on a temporary database, so stored records are never touched."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(feedback_db_module, "DEFAULT_DB_PATH", str(tmp_path / "records.db"))
    st.cache_resource.clear()
    yield AppTest.from_string("from dashboard.pages.simulation_studio import render\nrender()", default_timeout=120)
    st.cache_resource.clear()


def run_studio(app, topology="miller_2stage", sliders=None, parasitics=None):
    app.run()
    app.selectbox[0].set_value(topology)
    for label, value in (sliders or {}).items():
        next(s for s in app.slider if s.label.startswith(label)).set_value(value)
    for label, value in (parasitics or {}).items():
        next(n for n in app.number_input if n.label.startswith(label)).set_value(value)
    next(b for b in app.button if "Run SPICE Simulation" in b.label).click().run()
    assert not app.exception
    return {m.label: m.value for m in app.metric}


def test_studio_withholds_an_invalid_operating_point(spice, studio):
    cards = run_studio(studio, sliders={"Bias": 100.0, "Transistor Width": 5.0, "Channel Length": 1.98, "Multiplicity": 1})
    assert cards["DC Gain"] == cards["Phase Margin"] == cards["Unity-Gain BW"] == "Withheld"
    assert any("Invalid operating point" in e.value for e in studio.error)
    assert not any("completed successfully" in s.value for s in studio.success)
    assert not studio.get("plotly_chart")


def test_studio_shows_a_valid_result(spice, studio):
    cards = run_studio(studio)
    assert cards["DC Gain"] == "98.0 dB" and cards["Phase Margin"] == "67.2°"
    assert float(cards["Settling Time (2%)"].split()[0]) == pytest.approx(25.7, abs=0.5)
    assert any("completed successfully" in s.value for s in studio.success)
    assert len(studio.get("plotly_chart")) == 2


def test_studio_says_when_a_parasitic_is_not_modelled(spice, studio):
    run_studio(studio, "folded_cascode", parasitics={"Output Parasitic Cap": 1.0, "Output Parasitic Res": 50.0})
    assert any("R_pex and C_pex not included" in w.value for w in studio.warning)


@pytest.mark.parametrize("metrics, kind, text", [
    (ExtractedMetrics(phase_margin_deg=-12.0, stability_status="unstable", bias_status="valid"), "error", "Unstable"),
    (ExtractedMetrics(bias_status="valid"), "warning", "stability is not established"),
    (ExtractedMetrics(phase_margin_deg=30.0, stability_status="stable", bias_status="valid"), "warning", "below the 40"),
    (ExtractedMetrics(convergence_status="Failed: x", bias_status="valid"), "warning", "Failed: x"),
    (ExtractedMetrics(phase_margin_deg=60.0, stability_status="stable"), "warning", "were not checked"),
])
def test_studio_status_messages(metrics, kind, text, monkeypatch):
    # AppTest replaces __main__, which later ngspice worker processes would try to import.
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])
    from streamlit.testing.v1 import AppTest

    def page(metrics):
        from dashboard.pages.simulation_studio import show_metric_cards, show_simulation_status
        show_simulation_status(metrics, "miller_2stage", 0.1)
        show_metric_cards(metrics)

    app = AppTest.from_function(page, args=(metrics,)).run()
    assert not app.exception and not app.success
    assert any(text in element.value for element in getattr(app, kind))
    if metrics.stability_status == "unstable":
        assert {m.label: m.value for m in app.metric}["Phase Margin (unstable)"] == "-12.0°"


def test_studio_warns_about_records_of_an_earlier_method(studio):
    FeedbackDatabase().record_simulation(
        "OLD", "miller_2stage", {"W": 40.0}, {}, GOOD_RESULTS, {"mean_relative_error_pct": 5.0}, verified_for_training=True,
    )
    before = FeedbackDatabase().get_all_records()
    studio.run()
    assert not studio.exception
    assert any("1 stored record(s) use an earlier metric method" in w.value for w in studio.warning)
    pd.testing.assert_frame_equal(before, FeedbackDatabase().get_all_records())


def test_older_records_are_recognised():
    from dashboard.pages.simulation_studio import metrics_revision
    assert metrics_revision(json.dumps({"dc_gain_db": 55.0})) == 0
    assert metrics_revision("not json") == metrics_revision(None) == 0
    assert metrics_revision(json.dumps(ExtractedMetrics().to_dict())) == METRICS_REVISION


# --------------------------------------------------------------------------
# 3. Folded cascode
# --------------------------------------------------------------------------

@pytest.mark.parametrize("width", [5.0, 100.0])
@pytest.mark.parametrize("length", [0.18, 2.0])
@pytest.mark.parametrize("mult", [1, 8])
def test_folded_cascode_is_fully_saturated(spice, width, length, mult):
    params = {**NOMINAL, "transistor_width_W": width, "transistor_length_L": length, "multiplicity": mult}
    result = spice.run_netlist(manager.generate_netlist("folded_cascode", params), run_ac=False, run_tran=False)
    margins = {n: abs(d["vds"]) - abs(d["vdsat"]) for n, d in result.device_op.items()}
    assert len(margins) == 11
    assert min(margins.values()) > 0.05, margins
    assert abs(result.device_op["mpc2"]["vds"]) > 0.3  # headroom not all given to the mirror


def test_folded_cascode_gain_matches_cascode_theory(spice):
    """Gain = gm1 * (Rn || Rp), each branch being a cascode: R = gmc * roc * ros."""
    ac, _, metrics = simulate(spice, "folded_cascode", NOMINAL)
    op = ac.device_op

    def gm(name):
        return 2 * abs(op[name]["id"]) / abs(op[name]["vdsat"])

    def ro(name, lam):
        return (1 + lam * abs(op[name]["vds"])) / (lam * abs(op[name]["id"]))

    r_fold = 1 / (1 / ro("mnb2", 0.05) + 1 / ro("mp2", 0.08))
    r_n = gm("mnc2") * ro("mnc2", 0.05) * r_fold
    r_p = gm("mpc2") * ro("mpc2", 0.08) * ro("mpb2", 0.08)
    expected = 20 * math.log10(gm("mp1") * r_n * r_p / (r_n + r_p))
    assert metrics.dc_gain_db == pytest.approx(expected, abs=2.0)
    assert metrics.phase_margin_deg > 40


# --------------------------------------------------------------------------
# 4. Settling time
# --------------------------------------------------------------------------

def step_response(tau, plateau=1e-6, points=20001, ring=0.0, gain=1.0, tail=0.0):
    t = np.linspace(0, 5e-9 + 2 * plateau, points)
    up, down = 5e-9, 5e-9 + plateau
    vin = np.where((t > up) & (t <= down), 0.2, -0.2)
    x = np.clip(t - up, 0, None)
    rise = -0.2 + 0.4 * gain * (1 - np.exp(-x / tau) * np.cos(2 * np.pi * ring * x))
    rise = rise - 0.4 * tail * np.exp(-x / plateau) * (x > 0)  # slow tail, not finished in the window
    after = np.interp(down, t, rise)
    fall = -0.2 + (after + 0.2) * np.exp(-(t - down) / tau)
    return TranSimulationData(t, vin, np.where(t <= down, rise, fall))


@pytest.mark.parametrize("tau", [2e-9, 20e-9, 100e-9])
def test_settling_of_a_first_order_step_is_exact(tau):
    settling, reason = extractor._measure_settling(step_response(tau))
    assert reason is None
    assert settling == pytest.approx(tau * math.log(50) * 1e9, abs=0.3)


@pytest.mark.parametrize("data, reason", [
    (step_response(400e-9), "did not settle"),
    (step_response(1.0, ring=0.0), "does not follow"),
    (step_response(20e-9, gain=0.5), "does not follow"),
    (step_response(500e-9, ring=50e6), "did not settle"),
    (step_response(20e-9, gain=0.85), "does not follow"),
    (step_response(5e-9, tail=0.03), "still drifting"),
    (TranSimulationData(np.linspace(0, 1e-6, 100), np.zeros(100), np.zeros(100)), "no input step"),
])
def test_settling_is_unavailable_when_not_observed(data, reason):
    settling, why = extractor._measure_settling(data)
    assert settling is None and reason in why


def test_settling_ignores_the_falling_edge_and_the_run_length():
    short = extractor._measure_settling(step_response(20e-9, plateau=0.5e-6))[0]
    long = extractor._measure_settling(step_response(20e-9, plateau=5e-6, points=100001))[0]
    assert short == pytest.approx(long, abs=0.3)


def test_ngspice_rc_step_matches_theory(spice):
    netlist = "* RC\nVSTEP drive 0 pulse(-0.2 0.2 5n 0.01n 0.01n 1u 5u)\nR1 drive outp 1k\nC1 outp 0 20p\n.tran 0.1n 2.005u\n.end"
    result = spice.run_netlist(netlist, run_ac=False, run_op=False)
    data = parser.parse_tran_file(result.tran_file)
    assert np.ptp(data.vin_v) == pytest.approx(0.4, rel=1e-3)  # the driven node, whatever its name
    assert data.time_s[-1] == pytest.approx(2.005e-6, rel=1e-3)  # the netlist's own .tran card
    assert extractor._measure_settling(data)[0] == pytest.approx(20 * math.log(50), abs=0.3)


SIZES = [(40.0, 0.5, 2), (5.0, 0.63, 8), (100.0, 0.18, 8), (5.0, 1.98, 1)]


@pytest.mark.parametrize("topology", manager.get_supported_topologies())
@pytest.mark.parametrize("cload", [0.5, 1.5, 10.0])
@pytest.mark.parametrize("width, length, mult", SIZES)
def test_settling_does_not_depend_on_the_test_window(spice, topology, cload, width, length, mult):
    params = {**NOMINAL, "cload_pf": cload, "transistor_width_W": width, "transistor_length_L": length, "multiplicity": mult}
    if width / length < 5:
        params["ibias_ua"] = 5.0  # 20 uA leaves this small a device without headroom
    _, data, metrics = simulate(spice, topology, params)
    step = 0.2 if topology == "telescopic" else 0.4
    assert np.ptp(data.vin_v) == pytest.approx(step, rel=1e-3)
    assert metrics.settling_time_ns is not None, metrics.notes
    netlist = manager.generate_netlist(topology, params, mode="tran")
    half = float(re.search(r"0.5n 0.5n ([\d.e+]+)n", netlist).group(1))
    longer = re.sub(r"pulse\([^)]*\)", f"pulse(-{step / 2} {step / 2} 5n 0.5n 0.5n {8 * half}n {32 * half}n)", netlist)
    result = spice.run_netlist(longer, run_ac=False, run_op=False, tran_step_stop=f"{half / 2000}n {8 * half}n")
    reference, reason = extractor._measure_settling(parser.parse_tran_file(result.tran_file))
    assert reason is None
    assert metrics.settling_time_ns == pytest.approx(reference, rel=0.03, abs=0.6)


@pytest.mark.parametrize("topology", manager.get_supported_topologies())
def test_step_test_keeps_every_transistor_saturated(spice, topology):
    netlist = manager.generate_netlist(topology, NOMINAL, mode="tran")
    level = float(re.search(r"pulse\(-([\d.]+)", netlist).group(1))
    for value in (-level, level):
        result = spice.run_netlist(re.sub(r"pulse\([^)]*\)", f"DC {value}", netlist), run_ac=False, run_tran=False)
        assert extractor._check_bias(result) == ("valid", "")


def test_unstable_amplifier_has_no_speed_figures(spice):
    _, _, metrics = simulate(spice, "miller_2stage", UNSTABLE)
    assert metrics.stability_status == "unstable" and metrics.phase_margin_deg < 0
    assert metrics.slew_rate_v_per_us is None and metrics.settling_time_ns is None


# --------------------------------------------------------------------------
# 5. Output parasitic capacitance
# --------------------------------------------------------------------------

@pytest.mark.parametrize("cload", [0.5, 1.5, 10.0])
@pytest.mark.parametrize("width, length, mult, ibias", [(5.0, 1.23, 3, 5.0), (5.0, 0.18, 1, 5.0), (40.0, 0.5, 2, 20.0), (100.0, 0.18, 8, 5.0)])
def test_miller_keeps_its_margin_with_maximum_parasitic(spice, width, length, mult, ibias, cload):
    params = {**NOMINAL, "transistor_width_W": width, "transistor_length_L": length,
              "multiplicity": mult, "ibias_ua": ibias, "cload_pf": cload}
    _, _, metrics = simulate(spice, "miller_2stage", params, pex={"c_pex_out": 2.0})
    assert metrics.bias_status == "valid"
    assert metrics.phase_margin_deg >= 40.0


def test_own_compensation_capacitor_still_shows_the_cost_of_a_parasitic(spice):
    params = {**NOMINAL, "ccomp_pf": 1.0}
    clean = simulate(spice, "miller_2stage", params)[2].phase_margin_deg
    loaded = simulate(spice, "miller_2stage", params, pex={"c_pex_out": 2.0})[2].phase_margin_deg
    assert loaded < clean - 5
