# SiliconPilot AI ⚡
**An AI-Assisted Analog IC Layout Analysis, Prediction and Optimization System**

Demonstration Deadline: **16 November 2026**  
Status: **Phase 4 Complete — SPICE-in-the-Loop Electrical Validation & Intelligent Optimization**  
Simulation Backend: **ngspice-46 Native 64-Bit Shared Library (DLL C API via `ctypes`)**  

---

## 1. Project Overview

**SiliconPilot AI** is an engineering-grade analog IC layout analysis, prediction, and optimization system designed to bridge the gap between machine learning layout synthesis and physical SPICE signoff verification. Unlike digital IC design, analog integrated circuit design is dominated by continuous transistor sizing, layout-dependent effects (LDE), and parasitic interconnect resistance and capacitance (RC), which cause severe post-layout electrical performance degradation.

SiliconPilot AI provides:
1. **Physical Layout Characteristic Prediction:** Predicts bounding-box area, signal metal length, power metal length, and intermetal cut counts from high-level layout action representations.
2. **Parasitic-Aware Electrical QoS Prediction:** Predicts post-layout DC gain, Gain-Bandwidth Product (GBW), Phase Margin, Slew Rate, and CMRR directly from transistor sizing and component placements.
3. **Physical Verification Classification:** Predicts DRC/LVS clean probability before invoking heavy foundry physical verification decks.
4. **N-Dimensional Pareto Frontier Optimization:** Evaluates arbitrary combinations of maximization (Gain, GBW, Phase Margin, Slew Rate, DRC probability) and minimization (Area, Displacement, Parasitics) objectives using multi-objective non-dominated sorting.
5. **Model Prediction Uncertainty Estimation:** Computes tree-ensemble standard deviation ($\pm \sigma$) across Random Forest and Extra Trees estimators for every candidate prediction.
6. **2D Layout Geometry Floorplan Visualizer:** Renders authentic floorplan bounding boxes, substrate well guard rings, active diffusion areas ($W \times L$), polysilicon gate fingers, and spatial perturbation displacement vectors ($\vec{\Delta}$).
7. **SPICE-in-the-Loop Electrical Validation:** Direct in-memory C integration with `ngspice-46` shared library (`ngspice.dll`) to simulate DC Operating Point, AC Frequency Response, and Closed-Loop Transient Step Response.
8. **Top-3 Pareto Candidate Closed-Loop Verification:** Automatically extracts SPICE netlists for the top three Pareto-optimal candidates, simulates them in real time, and identifies the simulation-verified winner based on physical stability ($PM \ge 40^\circ$).
9. **Feedback Learning Database:** Persistent SQLite storage (`data/simulation_results.db`) tracking all simulation runs, parameters, errors, and curation flags to safely train future ML iterations without synthetic data pollution.
10. **Interactive Streamlit Cockpit:** 8-page dark-themed engineering dashboard.

---

## 2. Integrated Datasets

SiliconPilot AI integrates two independent official dataset pipelines without feature contamination or data leakage:

### Dataset A: ICLR-ADAPT
- **Source:** [`xin-xi-xiao/ICLR-ADAPT`](https://github.com/xin-xi-xiao/ICLR-ADAPT)
- **Observations:** 3,760 verified complete-geometry observations across 40 circuits and 3 PDK domains (14nm, 65nm, SKY130).
- **Features:** 35-dimensional continuous/discrete layout action vectors (`normalized35`, `requested35`).
- **Physical Metrics:** Area (`Aeval`), signal metal geometry (`Leq_signal`), power metal geometry (`Leq_power`), and intermetal cut count (`Ncut_intermetal`).
- **Quality Labels:** DRC total count, open/short checks, and ALIGN verification tiers (`G`, `C`, `L`).

### Dataset B: OSIRIS
- **Source:** [`hardware-fab/osiris`](https://huggingface.co/datasets/hardware-fab/osiris) (Accepted at ICLR 2026)
- **Observations:** 89,108 analog layout variants across 5 amplifier families (`ota_ff`, `ota_lpf`, `miller_ota`, `ahuja_ota`, `five_transistors_ota`).
- **Features:** Transistor width ($W$), length ($L$), finger counts, multiplicity ($M$), orientation, and spatial perturbation offsets ($\Delta X, \Delta Y$).
- **Targets:** Post-layout parasitic extraction (PEX) scores, low-frequency DC Gain (dB), GBW (Hz), Phase Margin (°), Slew Rate (V/µs), CMRR (dB), Power (W), and Area (µm²).

---

## 3. SPICE Electrical Simulation Engine (Phase 4)

### 3.1 ngspice Integration Architecture
- **Engine:** Official 64-bit `ngspice-46` shared library (`C:\Program Files\KiCad\9.0\bin\ngspice.dll`).
- **Binding:** Native Python `ctypes` wrapper calling `ngSpice_Init` and `ngSpice_Command` with persistent callbacks to prevent GC memory faults.
- **Topologies Supported:**
  1. `miller_2stage`: Two-Stage Miller Compensated OTA with systematic current matching ratio $(W/L)_6 / (W/L)_2 = 2 \times (W/L)_7 / (W/L)_{\text{tail}}$.
  2. `five_transistors_ota`: Classic 5T single-stage differential operational amplifier.
  3. `folded_cascode`: Folded cascode operational amplifier with active cascode mirror load.
  4. `telescopic`: High-gain telescopic cascode differential amplifier.
- **Transistor Models:** Calibrated standard 180nm CMOS empirical Level-1 / BSIM SPICE device models.
- **Extraction Figures of Merit:**
  - DC Gain ($A_{v0}$) [dB]
  - Unity-Gain Bandwidth ($f_u$ / GBW) [MHz]
  - Phase Margin ($PM$) [°]
  - Slew Rate ($SR$) [V/µs]
  - Quiescent Power Dissipation ($P_{\text{diss}}$) [mW]
  - 10%–90% Settling Time ($t_s$) [ns]
- **Speed:** ~45 ms per multi-analysis run (AC sweep + Transient step + DC OP).

---

## 4. Machine Learning Models & Evaluation

| Model | Algorithm | Dataset | Primary Targets | Key Test Metric |
|---|---|---|---|---|
| **Layout Geometry Predictor** | Random Forest Regressor | ICLR-ADAPT | `Aeval`, `Leq_signal`, `Leq_power`, `Ncut_intermetal` | MAE: 3,849 |
| **Electrical QoS Predictor** | Extra Trees Regressor | OSIRIS | `dc_gain`, `GBW`, `phase_margin`, `slew_rate`, `cmrr` | **Mean R²: 0.581** (Gain R²: **0.794**, GBW R²: **0.782**) |
| **Layout Verification Classifier** | Random Forest Classifier | OSIRIS | `drc_clean` (Pass/Fail) | **Accuracy: 84.76%**, **F1: 0.9175** |
| **Area & PEX Score Predictor** | Random Forest Regressor | OSIRIS Parquet | `area`, `pex_score_low`, `pex_score_mid`, `pex_score_high` | **Mid PEX R²: 0.9137**, Area R²: **0.8217** |

---

## 5. Project Directory Structure

```
SiliconPilot-AI/
├── app.py                         # Streamlit multi-page application entrypoint (8 Pages)
├── requirements.txt               # Pinned production dependencies
├── README.md                      # Project documentation
├── .gitignore                     # Safe repository ignore rules
│
├── config/
│   ├── __init__.py
│   └── settings.py                # Central path & hyperparameter configuration
│
├── data/
│   ├── raw/
│   │   ├── iclr_adapt/            # Cached ICLR-ADAPT index.csv (~9 MB)
│   │   └── osiris/                # Cached OSIRIS variants.parquet (~3.7 MB)
│   ├── processed/                 # Cleaned & transformed datasets
│   ├── sample/                    # Physics-correlated sample benchmark datasets
│   └── simulation_results.db      # SQLite feedback learning simulation archive
│
├── src/
│   ├── data/
│   │   ├── iclr_loader.py         # ICLR-ADAPT download, parser & adapter
│   │   ├── osiris_loader.py       # OSIRIS download, parser & adapter
│   │   ├── schema_inspector.py    # Automatic schema & data quality auditing
│   │   └── preprocessing.py       # Robust scaling & group-safe splitting
│   │
│   ├── features/
│   │   └── feature_engineering.py # Aspect ratios, gate area, perturbation magnitude
│   │
│   ├── models/
│   │   ├── layout_predictor.py    # Physical geometry multi-target regressor
│   │   ├── performance_predictor.py# Parasitic-aware electrical QoS regressor
│   │   ├── quality_classifier.py  # DRC/LVS layout verification classifier
│   │   └── model_registry.py      # Artifact serialization & version tracking
│   │
│   ├── evaluation/
│   │   └── model_evaluator.py     # Target-independent metrics & NMAE
│   │
│   ├── optimization/
│   │   └── candidate_optimizer.py # Multi-objective Pareto, bounds & SPICE-in-the-loop
│   │
│   ├── simulation/
│   │   ├── __init__.py
│   │   ├── ngspice_runner.py      # Native ngspice DLL C API wrapper
│   │   ├── netlist_manager.py     # Parametric netlist templates & sizing injector
│   │   ├── simulation_parser.py   # AC/TRAN vector parser & plot context switcher
│   │   ├── simulation_metrics.py  # DC gain, GBW, PM, slew rate & power extractor
│   │   ├── simulation_validator.py# ML vs SPICE error delta & validation engine
│   │   └── feedback_db.py         # Persistent SQLite feedback learning database
│   │
│   └── utils/
│       └── logger.py              # Colored console + rotating file handler
│
├── dashboard/
│   ├── components/
│   │   ├── header.py              # Unified dark theme header
│   │   ├── layout_visualizer.py   # 2D floorplan & diffusion visualizer
│   │   └── plots.py               # Interactive Plotly charts
│   ├── pages/
│   │   ├── overview.py            # Page 1: Project Overview
│   │   ├── dataset_explorer.py    # Page 2: Dual Dataset Explorer
│   │   ├── model_training.py      # Page 3: Model Training & Evaluation
│   │   ├── layout_prediction.py   # Page 4: Layout Prediction Studio
│   │   ├── candidate_comparison.py# Page 5: Candidate Comparison & Pareto Optimizer
│   │   ├── ai_assistant.py        # Page 6: AI Engineering Assistant
│   │   ├── system_info.py         # Page 7: System Information & Audit
│   │   └── simulation_studio.py   # Page 8: Electrical Simulation & SPICE Validation
│   └── chat.py                    # Engineering assistant conversation logic
│
├── models/
│   └── saved_models/              # Versioned joblib model bundles & manifest
│
├── reports/
│   ├── PHASE_2_AUDIT.md           # Full Phase 2 technical audit report
│   ├── PHASE_3_REPORT.md          # Multi-objective Pareto & visualizer report
│   └── PHASE_4_REPORT.md          # SPICE-in-the-loop electrical validation report
│
├── scripts/                       # Training automation scripts
└── tests/
    ├── test_pipeline.py           # Core pipeline tests (7/7 passed)
    ├── test_phase3_optimizer.py   # Advanced Pareto optimizer tests (6/6 passed)
    └── test_phase4_simulation.py  # SPICE simulation engine tests (10/10 passed)
```

---

## 6. Installation & Quickstart

### Prerequisites
- Python 3.10 or higher (Tested on Python 3.15.2 AMD64)
- ngspice shared library (`ngspice.dll` or CLI) — included automatically in KiCad or standalone ngspice

### Step 1: Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### Step 2: Run All Automated Test Suites
Run the comprehensive test suite (all 23 tests):
```bash
python tests/test_pipeline.py
python tests/test_phase3_optimizer.py
python tests/test_phase4_simulation.py
```

### Step 3: Launch the SiliconPilot AI Dashboard
Launch the interactive Streamlit engineering cockpit:
```bash
streamlit run app.py
```
Or with specific Python interpreter:
```bash
python3.15 -m streamlit run app.py
```

---

## 7. Dashboard Navigation Guide

1. **1. Project Overview:** Problem statement, dual pipeline architecture, KPIs, and 2026 roadmap.
2. **2. Dataset Explorer:** Live schema viewer, missingness check, correlation heatmaps for ICLR-ADAPT and OSIRIS.
3. **3. Model Training & Evaluation:** Test metrics, target-independent R² and NMAE bar charts, and model registry inspector.
4. **4. Layout Prediction:** Interactive studio with sliders for W, L, fingers, M, and spatial perturbations with 2D floorplan visualization.
5. **5. Candidate Comparison:** Multi-objective scoring, N-dimensional Pareto frontier (Area vs DC Gain), and explainability delta checklist.
6. **6. AI Engineering Assistant:** Domain knowledge assistant explaining differential pairs, current mirrors, DRC/LVS, and parasitics.
7. **7. System Information:** Host runtime environment, storage inventory, and Phase 1–4 completion audit.
8. **8. Electrical Simulation & SPICE Validation:**
   - **Tab 1:** Interactive SPICE netlist synthesis, real-time AC Bode plots, and Transient step response charts.
   - **Tab 2:** SPICE-in-the-Loop closed-loop validation on top 3 Pareto candidates with stability gating ($PM \ge 40^\circ$) and winner declaration.
   - **Tab 3:** Feedback Learning Archive viewer with one-click CSV export.
   - **Tab 4:** Physics vs ML diagnostics detailing non-linear pole-zero doublet migration and mismatch physics.

---

## 8. Verification & Test Audit

```
================================================================================
SILICONPILOT AI — TEST SUITE AUDIT (23 / 23 TESTS PASSING)
================================================================================
1. test_config                                      [PASSED]
2. test_schema_inspector                            [PASSED]
3. test_feature_engineering                         [PASSED]
4. test_data_preprocessor_and_split                 [PASSED]
5. test_model_registry_and_evaluator                [PASSED]
6. test_candidate_optimizer                         [PASSED]
7. test_ai_assistant                                [PASSED]
8. test_parameter_bounds_and_ood                    [PASSED]
9. test_pareto_dominance_correctness                [PASSED]
10. test_candidate_generation_and_uncertainty       [PASSED]
11. test_constraint_filtering_and_ranking           [PASSED]
12. test_optimization_explainability                [PASSED]
13. test_layout_visualizers                         [PASSED]
14. test_01_ngspice_availability                    [PASSED]
15. test_02_netlist_generation_all_topologies       [PASSED]
16. test_03_simulation_execution_ac_and_tran        [PASSED]
17. test_04_simulation_parsing                      [PASSED]
18. test_05_metric_extraction                       [PASSED]
19. test_06_failure_handling                        [PASSED]
20. test_07_prediction_vs_simulation_validation     [PASSED]
21. test_08_simulation_in_the_loop_selection        [PASSED]
22. test_09_feedback_database                       [PASSED]
23. test_10_dashboard_pages_importable              [PASSED]
================================================================================
```
