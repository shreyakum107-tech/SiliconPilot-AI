"""
SiliconPilot AI - Netlist Manager Module
Generates parameterized SPICE netlists for analog IC topologies, mapping candidate
sizing parameters to transistor devices, bias networks, compensation, and parasitic loads.
"""

import math
from typing import Dict, Any, Optional
from src.simulation.ngspice_runner import DEFAULT_AC_SWEEP
from src.utils.logger import get_logger

logger = get_logger("src.simulation.netlist_manager")

# Generic 180nm CMOS model library for SPICE simulation.
# NOTE: These are generic Level-1 device models, not calibrated to a foundry process and not a foundry PDK.
STANDARD_180NM_MODELS = """
* ==============================================================================
* SiliconPilot generic 180nm CMOS model library
* Type: Generic Level-1 device models, not calibrated to a foundry process
* NOTE: For comparing circuits. Not a foundry PDK.
* ==============================================================================
.model NMOS_180 NMOS (
+ LEVEL=1 
+ VTO=0.45 
+ KP=170U 
+ GAMMA=0.4 
+ LAMBDA=0.05 
+ CJ=0.0008 
+ CJSW=0.0003 
+ PB=0.8
+ CGSO=2.5E-10
+ CGDO=2.5E-10
)

.model PMOS_180 PMOS (
+ LEVEL=1 
+ VTO=-0.45 
+ KP=50U 
+ GAMMA=0.4 
+ LAMBDA=0.08 
+ CJ=0.0008 
+ CJSW=0.0003 
+ PB=0.8
+ CGSO=2.5E-10
+ CGDO=2.5E-10
)
"""

# KP of the models above [A/V^2], used only for first-order (square-law) design equations.
KP_NMOS_180 = 170e-6
KP_PMOS_180 = 50e-6

# p2/GBW = tan(60 deg): two-pole design target for the default Miller capacitor.
MILLER_P2_TO_GBW_RATIO = 1.73

# Closed-loop step test: total step, centred on the common-mode voltage. The telescopic stage has
# little common-mode range (0.4 V steps push its tail and input pair out of saturation).
STEP_VOLTS = 0.4
TELESCOPIC_STEP_VOLTS = 0.2
STEP_DELAY_S = 5e-9


class NetlistManager:
    """
    Manages parameterized analog IC SPICE netlist generation for circuit simulation.
    Maps ML candidate features to physical circuit devices and testbenches.
    """

    SUPPORTED_TOPOLOGIES = [
        "miller_2stage",
        "five_transistors_ota",
        "folded_cascode",
        "telescopic",
    ]

    def __init__(self):
        pass

    def get_supported_topologies(self) -> list:
        """Returns the list of topologies with valid netlist templates."""
        return list(self.SUPPORTED_TOPOLOGIES)

    def generate_netlist(
        self,
        topology: str,
        params: Dict[str, Any],
        mode: str = "ac",
        ac_sweep: str = DEFAULT_AC_SWEEP,
        tran_params: Optional[str] = None,
        pex_parasitics: Optional[Dict[str, float]] = None,
    ) -> str:
        """
        Generates a complete, ready-to-run SPICE netlist for the given circuit topology and parameters.

        Args:
            topology: Circuit topology name ('miller_2stage', 'five_transistors_ota', etc.)
            params: Dictionary containing sizing parameters:
                    - transistor_width_W: float (microns)
                    - transistor_length_L: float (microns)
                    - finger_count: int
                    - multiplicity: int
                    - ibias_ua: optional float (microamps)
                    - cload_pf: optional float (picofarads)
                    - ccomp_pf: optional float (picofarads, for 2-stage). Used as given; when
                      omitted, a default is sized for the load capacitance.
                    - vdd: optional float (Volts)
            mode: 'ac' (open-loop frequency sweep), 'tran' (closed-loop step response), or 'both'.
            ac_sweep: SPICE AC sweep arguments.
            tran_params: SPICE TRAN analysis arguments. When omitted, the run length is set from
                the estimated slewing and settling time of the design.
            pex_parasitics: Optional dictionary of layout parasitics (e.g. c_pex_out, r_pex_out).

        Returns:
            SPICE netlist string.
        """
        top = topology.lower().strip()
        if top not in self.SUPPORTED_TOPOLOGIES:
            if "miller" in top:
                top = "miller_2stage"
            elif "5t" in top or "five" in top or "ota_ff" in top or "ota_lpf" in top:
                top = "five_transistors_ota"
            elif "folded" in top:
                top = "folded_cascode"
            elif "telescopic" in top:
                top = "telescopic"
            else:
                top = "miller_2stage"

        if top == "miller_2stage":
            return self._build_miller_2stage(params, mode, ac_sweep, tran_params, pex_parasitics)
        elif top == "five_transistors_ota":
            return self._build_five_transistors_ota(params, mode, ac_sweep, tran_params, pex_parasitics)
        elif top == "folded_cascode":
            return self._build_folded_cascode(params, mode, ac_sweep, tran_params, pex_parasitics)
        elif top == "telescopic":
            return self._build_telescopic(params, mode, ac_sweep, tran_params, pex_parasitics)
        else:
            return self._build_miller_2stage(params, mode, ac_sweep, tran_params, pex_parasitics)

    def _extract_sizes(self, params: Dict[str, Any]) -> Dict[str, float]:
        """Safely extracts and standardizes sizing parameters."""
        w = float(params.get("transistor_width_W", 35.0))
        l = float(params.get("transistor_length_L", 0.5))
        m = float(params.get("multiplicity", 2.0))
        nf = float(params.get("finger_count", 4.0))

        # Clamp to realistic analog IC fabrication limits
        w = max(2.0, min(200.0, w))
        l = max(0.18, min(5.0, l))
        m = max(1.0, min(16.0, m))
        nf = max(1.0, min(32.0, nf))

        ibias_ua = float(params.get("ibias_ua", 20.0))
        cload_pf = float(params.get("cload_pf", 1.5))
        ccomp_pf = float(params.get("ccomp_pf", max(0.5, 0.03 * w * m)))
        vdd = float(params.get("vdd", 1.8))

        return {
            "w": w,
            "l": l,
            "m": m,
            "nf": nf,
            "ibias_ua": ibias_ua,
            "cload_pf": cload_pf,
            "ccomp_pf": ccomp_pf,
            "vdd": vdd,
            "vcm": vdd / 2.0,
        }

    @staticmethod
    def _step_test(tran_params: Optional[str], slew_v_per_s: float, bandwidth_rad_s: float,
                   step_volts: float = STEP_VOLTS) -> tuple:
        """
        Returns (pulse source, .tran arguments) for the closed-loop step response.

        Each half of the pulse lasts five times the first-order estimate of slewing plus linear
        settling (six time constants), so the output can settle before the input changes again.
        """
        half = max(20e-9, 5.0 * (step_volts / slew_v_per_s + 6.0 / bandwidth_rad_s))
        level = step_volts / 2.0
        pulse = f"pulse(-{level} {level} {STEP_DELAY_S * 1e9:g}n 0.5n 0.5n {half * 1e9:.4g}n {4 * half * 1e9:.4g}n)"
        if tran_params is None:
            # 0.1 ns resolves the input edges; at most 20,000 steps per half keeps slow designs quick.
            step = max(half / 20000, min(half / 2000, 0.1e-9))
            tran_params = f"{step * 1e9:.4g}n {(STEP_DELAY_S + 2 * half) * 1e9:.4g}n"
        return pulse, tran_params

    def _build_miller_2stage(
        self,
        params: Dict[str, Any],
        mode: str,
        ac_sweep: str,
        tran_params: Optional[str],
        pex: Optional[Dict[str, float]],
    ) -> str:
        """Constructs Two-Stage Miller Compensated Operational Amplifier Netlist."""
        s = self._extract_sizes(params)
        w_in = s["w"] * s["m"]
        w_load = max(15.0, s["w"] * 1.2)
        l_tail = 1.0
        # Above 20 uA the bias devices widen with the current. This holds their overdrive near
        # 0.15 V, which leaves the tail device headroom below the input pair.
        bias_scale = max(1.0, s["ibias_ua"] / 20.0)
        w_mirror = 10.0 * bias_scale
        w_tail = 2.0 * w_mirror
        w_stage2_n = 2.0 * w_tail

        # Bias: at balance VSG6 = VSG1, so MP6 carries (W6/W_load) * Itail/2. It must equal the
        # MN7 current, (W7/W_tail) * Itail, or the output rails: W6/W_load = 2 * W7/W_tail.
        # This holds while the tail device is saturated. A high bias current through a small
        # input W/L still leaves it no headroom at this common-mode voltage; the operating-point
        # check in SimulationMetricsExtractor reports those designs as invalid.
        w_stage2_p = 2.0 * w_load * (w_stage2_n / w_tail)

        # Compensation (square-law estimates at the nominal bias point).
        ibias = max(s["ibias_ua"], 1e-3) * 1e-6  # keeps the estimates finite at zero bias
        i_tail = ibias * (w_tail / w_mirror)
        i_stage2 = ibias * (w_stage2_n / w_mirror)
        gm1 = math.sqrt(2.0 * KP_NMOS_180 * (w_in / s["l"]) * (i_tail / 2.0))
        gm6 = math.sqrt(2.0 * KP_PMOS_180 * (w_stage2_p / s["l"]) * i_stage2)
        # Rz = 1/gm6 cancels the feed-forward current that causes the right-half-plane zero.
        r_zero = 1.0 / gm6
        c_out_pf = s["cload_pf"] + max(0.0, (pex or {}).get("c_pex_out", 0.0))
        ccomp_pf = s["ccomp_pf"]
        if "ccomp_pf" not in params:
            # GBW = gm1/Cc and p2 = gm6/CL, so Cc >= ratio * (gm1/gm6) * CL sets p2/GBW.
            # CL includes the entered output parasitic, which loads the amplifier the same way.
            ccomp_pf = max(ccomp_pf, MILLER_P2_TO_GBW_RATIO * (gm1 / gm6) * c_out_pf)

        # Slewing is limited by Itail into Cc, or by the second stage into Cc + CL.
        pulse, tran_params = self._step_test(
            tran_params,
            slew_v_per_s=1e12 * min(i_tail / ccomp_pf, i_stage2 / (ccomp_pf + c_out_pf)),
            bandwidth_rad_s=gm1 / (ccomp_pf * 1e-12),
        )

        pex_block = ""
        out_node = "outp"
        if pex:
            c_pex = pex.get("c_pex_out", 0.0)
            if c_pex > 0:
                pex_block += f"CPEX_OUT outp 0 {c_pex:.4e}p\n"

        # Signal sources based on mode
        if mode == "tran":
            sources = f"""* Closed-Loop Step Response Sources
VIN vin vcm {pulse}
RFB outp vip 10
"""
        else:
            sources = """* Open-Loop Differential AC Sources
VIP vip vcm DC 0 AC -0.5
VIN vin vcm DC 0 AC 0.5
"""

        netlist = f"""* SiliconPilot AI - Two-Stage Miller OTA ({mode.upper()})
{STANDARD_180NM_MODELS}

* Power Supplies & Bias
VDD vdd 0 DC {s['vdd']}
VSS vss 0 DC 0.0
VCM vcm 0 DC {s['vcm']}
IBIAS vdd nbias DC {s['ibias_ua']}u

{sources}

* Bias Current Mirror
MNB nbias nbias vss vss NMOS_180 W={w_mirror:.2f}u L={l_tail}u
MNT tail  nbias vss vss NMOS_180 W={w_tail:.2f}u L={l_tail}u

* Stage 1: Differential Input Pair (vip=inverting, vin=non-inverting)
MN1 out1 vip tail vss NMOS_180 W={w_in:.2f}u L={s['l']:.2f}u
MN2 out2 vin tail vss NMOS_180 W={w_in:.2f}u L={s['l']:.2f}u

* Stage 1: Active PMOS Current Mirror Load
MP1 out1 out1 vdd vdd PMOS_180 W={w_load:.2f}u L={s['l']:.2f}u
MP2 out2 out1 vdd vdd PMOS_180 W={w_load:.2f}u L={s['l']:.2f}u

* Stage 2: PMOS Common Source Driver & NMOS Current Load
MP6 outp out2 vdd vdd PMOS_180 W={w_stage2_p:.2f}u L={s['l']:.2f}u
MN7 outp nbias vss vss NMOS_180 W={w_stage2_n:.2f}u L={l_tail}u

* Miller Compensation (nulling resistor RZ = 1/gm6) & Load Capacitance
RZ out2 nz {r_zero:.3f}
CC nz outp {ccomp_pf:.3f}p
CL {out_node} 0 {s['cload_pf']:.3f}p

* Layout Parasitics (PEX Injection)
{pex_block}

* Analyses
.op
"""
        if mode in ("ac", "both"):
            netlist += f".ac {ac_sweep}\n"
        if mode in ("tran", "both"):
            netlist += f".tran {tran_params}\n"
        netlist += ".end\n"
        return netlist

    def _single_stage_step_test(self, tran_params, input_beta, i_tail, w_in, s, pex, step_volts=STEP_VOLTS) -> tuple:
        """Step test for a one-stage OTA: Itail and gm1 drive the output capacitance."""
        c_out = (s["cload_pf"] + max(0.0, (pex or {}).get("c_pex_out", 0.0))) * 1e-12
        c_out += w_in * 1e-15  # overlap capacitance of the wide devices, about 1 fF/um in total
        gm1 = math.sqrt(input_beta * i_tail)
        return self._step_test(tran_params, i_tail / c_out, gm1 / c_out, step_volts)

    def _build_five_transistors_ota(
        self,
        params: Dict[str, Any],
        mode: str,
        ac_sweep: str,
        tran_params: Optional[str],
        pex: Optional[Dict[str, float]],
    ) -> str:
        """Constructs Classic Five-Transistor Single-Stage Differential OTA Netlist."""
        s = self._extract_sizes(params)
        w_in = s["w"] * s["m"]
        w_load = max(15.0, s["w"] * 1.5)
        w_tail = 25.0
        l_tail = 1.0
        i_tail = max(s["ibias_ua"], 1e-3) * 1e-6 * (w_tail / 10.0)
        pulse, tran_params = self._single_stage_step_test(tran_params, KP_NMOS_180 * w_in / s["l"], i_tail, w_in, s, pex)

        pex_block = ""
        out_node = "outp"
        if pex:
            c_pex = pex.get("c_pex_out", 0.0)
            if c_pex > 0:
                pex_block += f"CPEX_OUT outp 0 {c_pex:.4e}p\n"

        if mode == "tran":
            sources = f"""* Closed-Loop Step Response Sources
VIP vip vcm {pulse}
RFB outp vin 10
"""
        else:
            sources = """* Open-Loop Differential AC Sources
VIP vip vcm DC 0 AC 0.5
VIN vin vcm DC 0 AC -0.5
"""

        netlist = f"""* SiliconPilot AI - Five-Transistor OTA ({mode.upper()})
{STANDARD_180NM_MODELS}

* Power Supplies & Bias
VDD vdd 0 DC {s['vdd']}
VSS vss 0 DC 0.0
VCM vcm 0 DC {s['vcm']}
IBIAS vdd nbias DC {s['ibias_ua']}u

{sources}

* Bias Current Mirror & Tail
MNB nbias nbias vss vss NMOS_180 W=10u L={l_tail}u
MNT tail  nbias vss vss NMOS_180 W={w_tail}u L={l_tail}u

* Differential Input Pair
MN1 outn vip tail vss NMOS_180 W={w_in:.2f}u L={s['l']:.2f}u
MN2 outp vin tail vss NMOS_180 W={w_in:.2f}u L={s['l']:.2f}u

* PMOS Current Mirror Load
MP1 outn outn vdd vdd PMOS_180 W={w_load:.2f}u L={s['l']:.2f}u
MP2 outp outn vdd vdd PMOS_180 W={w_load:.2f}u L={s['l']:.2f}u

* Load Capacitance
CL {out_node} 0 {s['cload_pf']:.3f}p

* Layout Parasitics (PEX Injection)
{pex_block}

* Analyses
.op
"""
        if mode in ("ac", "both"):
            netlist += f".ac {ac_sweep}\n"
        if mode in ("tran", "both"):
            netlist += f".tran {tran_params}\n"
        netlist += ".end\n"
        return netlist

    def _build_folded_cascode(
        self,
        params: Dict[str, Any],
        mode: str,
        ac_sweep: str,
        tran_params: Optional[str],
        pex: Optional[Dict[str, float]],
    ) -> str:
        """Constructs Folded Cascode OTA Netlist."""
        s = self._extract_sizes(params)
        w_in = s["w"] * s["m"]
        w_cas = s["w"] * 1.2
        w_load = s["w"] * 1.5
        i_tail = 0.5 * KP_PMOS_180 * (2.0 * w_load / s["l"]) * 0.05**2  # VSG - |VTO| = 50 mV
        pulse, tran_params = self._single_stage_step_test(tran_params, KP_PMOS_180 * w_in / s["l"], i_tail, w_in, s, pex)

        # Wide-swing mirror: the drain of MPB sits at VBP2 + VSG(MPC). Keeping it saturated needs
        # VDD - VBP2 >= |VTP| + Vov(MPC) + Vov(MPB) = 0.50 (with body effect) + 0.25 + 0.23 V.
        # All these widths scale with W, so the overdrives do not depend on the sizing.
        vbp2 = s["vdd"] - 1.08

        if mode == "tran":
            sources = f"""* Closed-Loop Step Response Sources
VIP vip vcm {pulse}
RFB outp vin 10
"""
        else:
            sources = """* Open-Loop Differential AC Sources
VIP vip vcm DC 0 AC 0.5
VIN vin vcm DC 0 AC -0.5
"""

        netlist = f"""* SiliconPilot AI - Folded Cascode OTA ({mode.upper()})
{STANDARD_180NM_MODELS}

* Supplies
VDD vdd 0 DC {s['vdd']}
VSS vss 0 DC 0.0
VCM vcm 0 DC {s['vcm']}

* Bias Voltages
VBP1 vbp1 0 DC {s['vdd'] - 0.5}
VBP2 vbp2 0 DC {vbp2:.3f}
VBN1 vbn1 0 DC 0.9
VBN2 vbn2 0 DC 0.6

{sources}

* PMOS Differential Input Pair
MP1 fold1 vip tailp vdd PMOS_180 W={w_in:.2f}u L={s['l']:.2f}u
MP2 fold2 vin tailp vdd PMOS_180 W={w_in:.2f}u L={s['l']:.2f}u
MPT tailp vbp1 vdd vdd PMOS_180 W={w_load*2:.2f}u L={s['l']:.2f}u

* Folding NMOS Current Sources & Cascodes
MNB1 fold1 vbn2 vss vss NMOS_180 W={w_load:.2f}u L={s['l']:.2f}u
MNB2 fold2 vbn2 vss vss NMOS_180 W={w_load:.2f}u L={s['l']:.2f}u
MNC1 outn  vbn1 fold1 vss NMOS_180 W={w_cas:.2f}u L={s['l']:.2f}u
MNC2 outp  vbn1 fold2 vss NMOS_180 W={w_cas:.2f}u L={s['l']:.2f}u

* PMOS Cascode Active Load
MPC1 outn  vbp2 nodep1 vdd PMOS_180 W={w_cas*1.5:.2f}u L={s['l']:.2f}u
MPC2 outp  vbp2 nodep2 vdd PMOS_180 W={w_cas*1.5:.2f}u L={s['l']:.2f}u
MPB1 nodep1 outn vdd vdd PMOS_180 W={w_load*1.5:.2f}u L={s['l']:.2f}u
MPB2 nodep2 outn vdd vdd PMOS_180 W={w_load*1.5:.2f}u L={s['l']:.2f}u

* Load
CL outp 0 {s['cload_pf']:.3f}p

.op
"""
        if mode in ("ac", "both"):
            netlist += f".ac {ac_sweep}\n"
        if mode in ("tran", "both"):
            netlist += f".tran {tran_params}\n"
        netlist += ".end\n"
        return netlist

    def _build_telescopic(
        self,
        params: Dict[str, Any],
        mode: str,
        ac_sweep: str,
        tran_params: Optional[str],
        pex: Optional[Dict[str, float]],
    ) -> str:
        """Constructs Telescopic Cascode OTA Netlist."""
        s = self._extract_sizes(params)
        w_in = s["w"] * s["m"]
        w_cas = s["w"] * 1.2
        w_load = s["w"] * 1.5
        i_tail = 0.5 * KP_NMOS_180 * (2.0 * w_load / s["l"]) * 0.05**2  # VGS - VTO = 50 mV
        pulse, tran_params = self._single_stage_step_test(tran_params, KP_NMOS_180 * w_in / s["l"], i_tail, w_in, s, pex,
                                                           TELESCOPIC_STEP_VOLTS)

        if mode == "tran":
            sources = f"""* Closed-Loop Step Response Sources
VIP vip vcm {pulse}
RFB outp vin 10
"""
        else:
            sources = """* Open-Loop Differential AC Sources
VIP vip vcm DC 0 AC 0.5
VIN vin vcm DC 0 AC -0.5
"""

        netlist = f"""* SiliconPilot AI - Telescopic Cascode OTA ({mode.upper()})
{STANDARD_180NM_MODELS}

* Supplies
VDD vdd 0 DC {s['vdd']}
VSS vss 0 DC 0.0
VCM vcm 0 DC 0.7

* Bias Voltages
VBN_TAIL vbn_tail 0 DC 0.5
VBN_CAS  vbn_cas  0 DC 0.9
VBP_CAS  vbp_cas  0 DC {s['vdd'] - 0.7}
VBP_LOAD vbp_load 0 DC {s['vdd'] - 0.4}

{sources}

* Tail
MNT tail vbn_tail vss vss NMOS_180 W={w_load*2:.2f}u L={s['l']:.2f}u

* Input Differential Pair
MN1 d1 vip tail vss NMOS_180 W={w_in:.2f}u L={s['l']:.2f}u
MN2 d2 vin tail vss NMOS_180 W={w_in:.2f}u L={s['l']:.2f}u

* NMOS Cascodes
MNC1 outn vbn_cas d1 vss NMOS_180 W={w_cas:.2f}u L={s['l']:.2f}u
MNC2 outp vbn_cas d2 vss NMOS_180 W={w_cas:.2f}u L={s['l']:.2f}u

* PMOS Active Cascode Mirror Load
MPC1 outn vbp_cas s1 vdd PMOS_180 W={w_cas*1.5:.2f}u L={s['l']:.2f}u
MPC2 outp vbp_cas s2 vdd PMOS_180 W={w_cas*1.5:.2f}u L={s['l']:.2f}u
MPL1 s1 outn vdd vdd PMOS_180 W={w_load*1.5:.2f}u L={s['l']:.2f}u
MPL2 s2 outn vdd vdd PMOS_180 W={w_load*1.5:.2f}u L={s['l']:.2f}u

* Load
CL outp 0 {s['cload_pf']:.3f}p

.op
"""
        if mode in ("ac", "both"):
            netlist += f".ac {ac_sweep}\n"
        if mode in ("tran", "both"):
            netlist += f".tran {tran_params}\n"
        netlist += ".end\n"
        return netlist
