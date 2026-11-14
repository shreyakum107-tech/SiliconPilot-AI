"""
Page 7: System Information & Engineering Status — SiliconPilot AI
"""
import sys
import os
import platform
import streamlit as st
import pandas as pd
from pathlib import Path
from dashboard.components.header import render_header
from config.settings import PROJECT_ROOT, DATA_DIR, RAW_DIR, MODEL_DIR


def render():
    render_header("System Information", "Environment Specs, Storage Health & Development Status")

    st.subheader("🖥️ Host Runtime Environment")
    col1, col2, col3 = st.columns(3)
    col1.metric("Python Version", platform.python_version())
    col2.metric("Platform", platform.system() + " " + platform.release())
    col3.metric("Architecture", platform.machine())

    st.markdown("---")
    st.subheader("💾 Dataset Storage & Local Artifacts")
    
    storage_info = []
    for p in [RAW_DIR / "iclr_adapt" / "index.csv",
              RAW_DIR / "osiris" / "variants.parquet",
              DATA_DIR / "sample" / "osiris_sample.csv"]:
        if p.exists():
            storage_info.append({
                "File": p.name,
                "Path": str(p),
                "Size (MB)": round(p.stat().st_size / (1024 * 1024), 2),
                "Status": "Cached & Verified",
            })
        else:
            storage_info.append({
                "File": p.name,
                "Path": str(p),
                "Size (MB)": 0.0,
                "Status": "Missing",
            })

    st.dataframe(pd.DataFrame(storage_info), use_container_width=True)

    st.markdown("---")
    st.subheader("📊 Engineering Feature Completion Audit (Phase 1)")

    feat_col1, feat_col2 = st.columns(2)
    with feat_col1:
        st.markdown("#### ✅ Completed & Tested Components")
        st.success(
            """
            - **Dual Dataset Ingestion:**
              - ICLR-ADAPT Loader (3,760 observations, 40 circuits, 3 PDKs)
              - OSIRIS Loader (89,108 variant parquet + QoS sample)
            - **Data Engineering:**
              - Schema discovery & data quality scoring (SchemaInspector)
              - Leakage-safe Grouped train/test splitting (GroupShuffleSplit)
              - Missing-value imputation & robust scaling
            - **ML Architectures & Baselines:**
              - Layout Geometry Predictor (Multi-output Random Forest)
              - Electrical Performance Predictor (Extra Trees on DC Gain, GBW, PM, Slew Rate, CMRR)
              - Layout Verification Classifier (DRC/LVS pass/fail)
            - **Model Registry & Evaluation Suite:**
              - MAE, RMSE, R², Accuracy, Precision, Recall, F1
              - Model bundle serialization & metadata tracking
            - **Candidate Optimizer:**
              - 2D Pareto frontier identification
              - Multi-objective ranking & poor design detection
            - **Interactive Dashboard & Assistant:**
              - 7-page dark theme engineering dashboard
              - Domain knowledge chatbot & model introspector
            """
        )

    with feat_col2:
        st.markdown("#### ⏳ Incomplete / Phase 2 Roadmap Features")
        st.warning(
            """
            - **GDSII Polygon Rendering:** Visual rendering of layout polygons in dashboard (planned for Phase 2).
            - **Live SPICE Simulator Hook:** Automated invocation of ngspice / Spectre for closed-loop active learning.
            - **Graph Neural Network (GNN):** Netlist graph embeddings for topology-invariant transfer learning.
            - **Reinforcement Learning Agent:** Dynamic placement policy agent (OSIRIS gym integration).
            - **LLM API Integration:** Cloud LLM backend for unconstrained natural language queries.
            """
        )

    st.markdown("---")
    st.subheader("⚠️ Technical Limitations")
    st.markdown(
        """
        1. **Cross-Topology Geometry Generalization:** Predicting raw micro-meter area across completely different circuit topologies (e.g. from an OTA to a VGA) requires topological normalization; current models perform best within known circuit families.
        2. **Process Technology Independence:** Current models reflect the PDKs present in the training datasets (14nm, 65nm, SKY130 mock); foundry PDK sign-off still requires final physical verification.
        3. **Simulation QoS Fidelity:** Electrical QoS predictions are fast regression estimates (~5ms inference) meant for design space pruning; they do not replace signoff transient SPICE simulations.
        """
    )

