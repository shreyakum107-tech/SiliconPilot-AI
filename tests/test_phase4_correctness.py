"""
Phase 4 correctness tests: Miller op-amp bias, phase margin and AC sweep range.

Reference values are the exact transfer functions of ideal pole/zero circuits, or textbook
two-stage op-amp equations. Tests using the `spice` fixture run real ngspice and are skipped,
never mocked, when the shared library is missing.
"""

import math
import re

import numpy as np
import pytest

from src.simulation.netlist_manager import (
    KP_NMOS_180, KP_PMOS_180, NetlistManager, STANDARD_180NM_MODELS,
)
from src.simulation.ngspice_runner import DEFAULT_AC_SWEEP, NGSpiceRunner, SimulationResult
from src.simulation.simulation_metrics import SimulationMetricsExtractor
from src.simulation.simulation_parser import ACSimulationData, SimulationParser

NOMINAL = {
    "transistor_width_W": 40.0, "transistor_length_L": 0.5, "multiplicity": 2,
    "ibias_ua": 20.0, "cload_pf": 1.5, "vdd": 1.8,
}
MIN_PHASE_MARGIN = 40.0  # run_simulation_validation default

manager = NetlistManager()
extractor = SimulationMetricsExtractor()
parser = SimulationParser()


@pytest.fixture(scope="module")
def spice():
    runner = NGSpiceRunner()
    if not runner.is_available_for_extraction():
        pytest.skip("ngspice shared library not available: real simulation not run")
    return runner


def simulate_ac(runner, netlist, run_op=True, **kwargs):
    result = runner.run_netlist(netlist, run_ac=True, run_tran=False, run_op=run_op, **kwargs)
    assert result.success, result.error_message
    data = parser.parse_ac_file(result.ac_file)
    assert data.is_valid, data.error_message
    return result, data, extractor.extract(result, data)


# --------------------------------------------------------------------------
# Exact references
# --------------------------------------------------------------------------

def exact_crossover_and_margin(gain, poles, rhp_zero=None):
    """Exact unity-gain frequency and phase margin of gain / prod(1 + jf/p) * (1 - jf/z)."""
    def magnitude(f):
        m = gain / math.prod(math.hypot(1.0, f / p) for p in poles)
        return m * math.hypot(1.0, f / rhp_zero) if rhp_zero else m

    low, high = 1e-3, 1e13
    for _ in range(300):
        mid = math.sqrt(low * high)
        low, high = (mid, high) if magnitude(mid) > 1.0 else (low, mid)
    lag = sum(math.degrees(math.atan(low / p)) for p in poles)
    if rhp_zero:
        lag += math.degrees(math.atan(low / rhp_zero))
    return low, 180.0 - lag


def pole_circuit(gain, poles):
    """Cascade of isolated RC low-pass sections driven by an ideal gain."""
    lines = ["* Ideal multi-pole amplifier", "VIN in 0 DC 0 AC 1", f"E0 n0 0 in 0 {gain}", "RIN in 0 1k"]
    for k, pole in enumerate(poles):
        lines += [
            f"R{k} n{k} m{k} 1k",
            f"C{k} m{k} 0 {1.0 / (2 * math.pi * 1e3 * pole):.12e}",
            f"EB{k} n{k + 1} 0 m{k} 0 1",
        ]
    lines += [f"ROUT n{len(poles)} outp 1", "RL outp 0 1G", ".end"]
    return "\n".join(lines)


POLE_CASES = [
    pytest.param(1e3, [1e3], id="one-pole-stable"),
    pytest.param(1e4, [1e3, 2e7], id="two-pole-stable"),
    pytest.param(1e4, [1e3, 1e6], id="two-pole-low-margin"),
    pytest.param(1e4, [1e3, 1e6, 1e6], id="three-pole-unstable"),
    pytest.param(1e5, [1e3, 1e6, 1e6, 1e6], id="four-pole-unstable"),
    pytest.param(-1e4, [1e3, 2e7], id="inverting-stable"),
    pytest.param(-1e4, [1e3, 1e6, 1e6], id="inverting-unstable"),
]


@pytest.mark.parametrize("gain, poles", POLE_CASES)
def test_ngspice_pole_circuits_match_exact_theory(spice, gain, poles):
    fu, margin = exact_crossover_and_margin(abs(gain), poles)
    _, _, metrics = simulate_ac(spice, pole_circuit(gain, poles), run_op=False)
    assert metrics.dc_gain_db == pytest.approx(20 * math.log10(abs(gain)), abs=0.02)
    assert metrics.cutoff_freq_3db_hz == pytest.approx(poles[0], rel=0.01)
    assert metrics.gain_bandwidth_product_hz == pytest.approx(fu, rel=0.002)
    assert metrics.phase_margin_deg == pytest.approx(margin, abs=0.1)


# --------------------------------------------------------------------------
# Phase-margin calculation without a simulator
# --------------------------------------------------------------------------

def sampled_response(gain, poles, rhp_zero=None, f_start=1.0, wrap=True):
    freqs = np.logspace(math.log10(f_start), 10, 1000)
    h = gain / np.prod([1 + 1j * freqs / p for p in poles], axis=0)
    if rhp_zero:
        h = h * (1 - 1j * freqs / rhp_zero)
    phase = np.degrees(np.angle(h))
    return ACSimulationData(freqs, 20 * np.log10(np.abs(h)), phase if wrap else np.degrees(np.unwrap(np.angle(h))))


@pytest.mark.parametrize("wrap", [True, False])
@pytest.mark.parametrize("gain", [1e4, -1e4])
@pytest.mark.parametrize("poles, zero", [
    ([1e3, 2e7], None), ([1e3, 1e6, 1e6], None), ([1e3, 5e6], 5e6), ([1e3, 1e5, 1e5, 1e5], None),
])
def test_phase_margin_formula(gain, poles, zero, wrap):
    fu, margin = exact_crossover_and_margin(abs(gain), poles, zero)
    _, gbw, pm, _ = extractor._extract_ac_metrics(sampled_response(gain, poles, zero, wrap=wrap))
    assert gbw == pytest.approx(fu, rel=0.002)
    assert pm == pytest.approx(margin, abs=0.1)


@pytest.mark.parametrize("poles", [[1e3, 1e6, 1e6], [1e3, 4.4e6, 4.4e6]], ids=["clearly", "slightly"])
def test_unstable_response_is_reported_negative_with_note(poles):
    data = sampled_response(1e4, poles)
    metrics = extractor.extract(SimulationResult(success=True, ac_status="SUCCESS"), data)
    assert metrics.phase_margin_deg < 0
    assert "unstable" in metrics.notes


def test_smallest_margin_is_used_when_gain_crosses_unity_repeatedly():
    freqs = np.logspace(0, 6, 7)
    gains = np.array([20.0, 20.0, 10.0, -10.0, 10.0, -10.0, -30.0])
    phase = np.array([0.0, 0.0, -80.0, -100.0, -150.0, -190.0, -200.0])
    _, gbw, pm, _ = extractor._extract_ac_metrics(ACSimulationData(freqs, gains, phase))
    assert gbw == pytest.approx(10 ** 2.5)
    assert pm == pytest.approx(10.0)


def test_exact_zero_db_sample_and_no_starting_gain():
    freqs = np.logspace(0, 4, 5)
    phase = np.array([0.0, 0.0, -45.0, -90.0, -120.0])
    _, gbw, pm, _ = extractor._extract_ac_metrics(ACSimulationData(freqs, np.array([20.0, 20.0, 10.0, 0.0, -20.0]), phase))
    assert gbw == pytest.approx(1e3)
    assert pm == pytest.approx(90.0)
    _, gbw, pm, _ = extractor._extract_ac_metrics(ACSimulationData(freqs, np.array([-5.0, -5.0, 5.0, -5.0, -20.0]), phase))
    assert gbw is None and pm is None


def test_right_half_plane_pole_is_not_given_a_phase_margin(spice):
    """Net negative output conductance: the open loop is unstable, so a margin would mislead."""
    netlist = "* RHP pole\nVIN in 0 DC 0 AC 1\nRIN in 0 1k\nG1 0 outp in 0 1m\nRO outp 0 100k\nGN 0 outp outp 0 20u\nCL outp 0 1p\n.end"
    _, _, metrics = simulate_ac(spice, netlist, run_op=False)
    assert metrics.gain_bandwidth_product_hz is not None
    assert metrics.phase_margin_deg is None
    assert "open-loop instability" in metrics.notes


@pytest.mark.parametrize("f_start, observed", [(1.0, True), (10.0, True), (30.0, False), (100.0, False)])
def test_dc_gain_is_only_reported_when_accurate(f_start, observed):
    gain = extractor._extract_ac_metrics(sampled_response(1e4, [1e2], f_start=f_start))[0]
    assert (gain is not None) is observed
    if observed:
        assert gain == pytest.approx(80.0, abs=0.15)


def test_sweep_that_misses_dc_does_not_invent_dc_metrics():
    data = sampled_response(1e5, [1e2, 1e8], f_start=1e3)
    gain, gbw, pm, f_3db = extractor._extract_ac_metrics(data)
    assert gain is None and pm is None and f_3db is None
    assert gbw == pytest.approx(exact_crossover_and_margin(1e5, [1e2, 1e8])[0], rel=0.002)
    metrics = extractor.extract(SimulationResult(success=True, ac_status="SUCCESS"), data)
    assert "dominant pole" in metrics.notes


# --------------------------------------------------------------------------
# AC sweep range
# --------------------------------------------------------------------------

def test_displayed_netlist_uses_the_sweep_that_is_run():
    for topology in manager.get_supported_topologies():
        assert f".ac {DEFAULT_AC_SWEEP}\n" in manager.generate_netlist(topology, NOMINAL)


@pytest.mark.parametrize("card, argument, first, last", [
    ("", None, 0.01, 1e10),
    (".ac dec 10 10 1Meg", None, 10.0, 1e6),
    (".ac dec 10 10 1Meg\n.ac dec 10 1 10k", None, 10.0, 1e6),
    (".AC dec 10 10 1Meg", "dec 10 100 10k", 100.0, 1e4),
])
def test_sweep_selection(spice, card, argument, first, last):
    netlist = pole_circuit(10.0, [1e3]).replace(".end", f"{card}\n.end")
    _, data, _ = simulate_ac(spice, netlist, run_op=False, ac_sweep=argument)
    assert data.frequencies[0] == pytest.approx(first)
    assert data.frequencies[-1] == pytest.approx(last, rel=1e-3)


@pytest.mark.parametrize("topology", manager.get_supported_topologies())
def test_every_topology_reports_complete_ac_metrics(spice, topology):
    _, _, metrics = simulate_ac(spice, manager.generate_netlist(topology, NOMINAL))
    assert metrics.phase_margin_deg >= MIN_PHASE_MARGIN
    assert metrics.cutoff_freq_3db_hz < metrics.gain_bandwidth_product_hz
    assert metrics.dc_gain_db is not None


# --------------------------------------------------------------------------
# Miller op-amp
# --------------------------------------------------------------------------

def device(netlist, name):
    line = re.search(rf"^{name} .*W=([\d.]+)u L=([\d.]+)u", netlist, re.M)
    return float(line.group(1)), float(line.group(2))


def component(netlist, pattern):
    return float(re.search(pattern, netlist, re.M).group(1))


def test_design_equations_use_the_model_kp():
    kp = [float(k) * 1e-6 for k in re.findall(r"KP=(\d+)U", STANDARD_180NM_MODELS)]
    assert kp == pytest.approx([KP_NMOS_180, KP_PMOS_180])


def test_second_stage_currents_balance_by_geometry():
    net = manager.generate_netlist("miller_2stage", NOMINAL)
    ratio_p = device(net, "MP6")[0] / device(net, "MP1")[0]
    ratio_n = device(net, "MN7")[0] / device(net, "MNT")[0]
    assert ratio_p == pytest.approx(2 * ratio_n)


@pytest.mark.parametrize("ibias", [5.0, 20.0, 50.0])
def test_miller_output_is_biased_in_the_linear_region(spice, ibias):
    result, _, _ = simulate_ac(spice, manager.generate_netlist("miller_2stage", {**NOMINAL, "ibias_ua": ibias}))
    assert 0.6 < result.op_output["v(outp)"] < 1.2


def test_miller_matches_textbook_two_stage_equations(spice):
    """Hand analysis: Av = gm1*(ro2||ro4)*gm6*(ro6||ro7), GBW = gm1/Cc, p2 = gm6/CL."""
    net = manager.generate_netlist("miller_2stage", NOMINAL)
    w1, l1 = device(net, "MN1")
    w6, l6 = device(net, "MP6")
    cc = component(net, r"^CC nz outp ([\d.]+)p") * 1e-12
    i1, i6 = 20e-6, 80e-6
    gm1 = math.sqrt(2 * KP_NMOS_180 * w1 / l1 * i1)
    gm6 = math.sqrt(2 * KP_PMOS_180 * w6 / l6 * i6)
    gain_db = 20 * math.log10(gm1 / (0.13 * i1) * gm6 / (0.13 * i6))
    gbw = gm1 / (2 * math.pi * cc)
    p2 = gm6 / (2 * math.pi * NOMINAL["cload_pf"] * 1e-12)
    crossover, margin = exact_crossover_and_margin(10 ** (gain_db / 20), [gbw / 10 ** (gain_db / 20), p2])

    _, _, metrics = simulate_ac(spice, net)
    assert metrics.dc_gain_db == pytest.approx(gain_db, abs=2.0)
    assert metrics.gain_bandwidth_product_hz == pytest.approx(crossover, rel=0.15)
    assert metrics.phase_margin_deg == pytest.approx(margin, abs=6.0)
    assert component(net, r"^RZ out2 nz ([\d.]+)") == pytest.approx(1 / gm6, rel=1e-3)


def test_load_sized_compensation_lands_on_the_two_pole_design_target(spice):
    """p2 = 1.73*GBW is the usual 60 deg rule, which assumes crossover at GBW. The second pole
    pulls crossover below GBW, so the exact two-pole margin is about 63 deg."""
    gain, gbw = 1e5, 1e7
    _, target = exact_crossover_and_margin(gain, [gbw / gain, 1.73 * gbw])
    assert 60.0 < target < 65.0
    params = {**NOMINAL, "multiplicity": 1, "cload_pf": 10.0}
    _, _, metrics = simulate_ac(spice, manager.generate_netlist("miller_2stage", params))
    assert metrics.phase_margin_deg == pytest.approx(target, abs=1.5)


def test_zero_bias_current_still_generates_a_netlist():
    assert "IBIAS vdd nbias DC 0.0u" in manager.generate_netlist("miller_2stage", {**NOMINAL, "ibias_ua": 0})


@pytest.mark.parametrize("cload", [0.5, 1.5, 10.0])
@pytest.mark.parametrize("ibias", [5.0, 100.0])
@pytest.mark.parametrize("width, length, mult", [(5.0, 0.18, 1), (5.0, 2.0, 8), (40.0, 0.5, 1), (100.0, 0.18, 8), (100.0, 2.0, 1)])
def test_miller_default_compensation_meets_minimum_margin(spice, width, length, mult, ibias, cload):
    params = {**NOMINAL, "transistor_width_W": width, "transistor_length_L": length,
              "multiplicity": mult, "ibias_ua": ibias, "cload_pf": cload}
    _, _, metrics = simulate_ac(spice, manager.generate_netlist("miller_2stage", params))
    assert metrics.phase_margin_deg >= MIN_PHASE_MARGIN


def test_explicit_compensation_capacitor_is_respected():
    net = manager.generate_netlist("miller_2stage", {**NOMINAL, "cload_pf": 10.0, "ccomp_pf": 0.7})
    assert "CC nz outp 0.700p" in net


@pytest.mark.parametrize("ccomp, stable", [(None, True), (0.2, False)])
def test_phase_margin_sign_agrees_with_closed_loop_transient(spice, ccomp, stable):
    """Independent check: a negative margin must oscillate in unity feedback, a positive one settle."""
    params = {**NOMINAL, "transistor_width_W": 100.0, "multiplicity": 8, "cload_pf": 3.0}
    if ccomp:
        params["ccomp_pf"] = ccomp
    _, _, metrics = simulate_ac(spice, manager.generate_netlist("miller_2stage", params))
    assert (metrics.phase_margin_deg > 0) is stable

    step = manager.generate_netlist("miller_2stage", params, mode="tran")
    step, count = re.subn(r"pulse\([^)]*\)", "pulse(0 0.01 5n 0.5n 0.5n 1 2)", step)
    assert count == 1
    result = spice.run_netlist(step, run_ac=False, run_tran=True, run_op=False, tran_step_stop="0.1n 1u")
    data = parser.parse_tran_file(result.tran_file)
    assert data.is_valid, data.error_message
    ripple = np.ptp(data.vout_v[data.time_s > 0.9e-6])
    if stable:
        assert ripple < 1e-4
    else:
        assert ripple > 0.02
