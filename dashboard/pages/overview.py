"""
Page 1: Project Overview — SiliconPilot AI
"""
import streamlit as st
from dashboard.components.header import render_header


def render():
    render_header("SiliconPilot AI", "AI-Assisted Analog IC Layout Analysis, Prediction & Optimization System")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Integrated Datasets", "2 (ICLR & OSIRIS)", "100% Real")
    col2.metric("Trained ML Models", "3 Models", "Multi-Target")
    col3.metric("OSIRIS Variants", "89,108 Layouts", "5 Topologies")
    col4.metric("Milestone Target", "16 Nov 2026", "Phase 1 Done")

    st.markdown("---")

    st.subheader("🎯 Project Mission & Problem Statement")
    st.markdown(
        """
        Unlike digital IC design where automated logic synthesis and place-and-route are standardized, 
        **analog integrated circuit layout remains an intensely manual, iterative, and error-prone engineering bottleneck**.
        
        Transistor layout directly governs **parasitic capacitances and resistances (RC)**, creating severe post-layout 
        performance degradation, stability margin drops, and design rule check (DRC) violations that are typically 
        only detected after hours of heavy physical extraction (PEX) and transient SPICE simulations.

        **SiliconPilot AI** solves this by leveraging machine learning architectures trained on standardized open 
        analog layout benchmarks to predict physical metrics, evaluate parasitic impact, detect design flaws early, 
        and optimize layout configurations.
        """
    )

    st.subheader("🏗️ System Architecture & Dual Data Pipelines")
    st.markdown(
        """
        ```
        +-----------------------------------------------------------------------------------+
        |                                 SILICONPILOT AI                                   |
        +-----------------------------------------+-----------------------------------------+
                                                  |
                    +-----------------------------+-----------------------------+
                    |                                                           |
          [DATASET A: ICLR-ADAPT]                                     [DATASET B: OSIRIS]
          - 3,760 layout observations                                 - 89,108 analog layout variants
          - 40 circuits across 3 PDKs                                 - 5 amplifier circuit families
          - 35D layout action space                                   - Transistor sizing & perturbations
          - Bounding-box area & metal lengths                         - Post-layout PEX parasitic scores
          - DRC / LVS recorded quality labels                         - SPICE QoS metrics (Gain, GBW, PM)
                    |                                                           |
                    +-----------------------------+-----------------------------+
                                                  |
                                    [DATA PREPROCESSING ENGINE]
                                    - Leakage-Free Grouped Splitting
                                    - Robust Feature Scaling
                                    - Zero-Leakage Pre/Post Separation
                                                  |
                    +-----------------------------+-----------------------------+
                    |                             |                             |
          [LAYOUT GEOMETRY]             [ELECTRICAL QoS]              [VERIFICATION]
          Multi-Output Regression       Parasitic-Aware Regression    DRC/LVS Classifier
          (Aeval, Leq, Ncuts)           (Gain, GBW, PM, SR, CMRR)     (Pass / Fail Probability)
                    |                             |                             |
                    +-----------------------------+-----------------------------+
                                                  |
                                    [OPTIMIZATION & AI COPILOT]
                                    - Multi-Objective Pareto Frontier
                                    - Violation Detection & Ranking
                                    - Domain Knowledge Chat Assistant
        ```
        """
    )

    st.subheader("📅 Development Roadmap to 16 November 2026")
    roadmap_cols = st.columns(3)
    with roadmap_cols[0]:
        st.success("**Phase 1 (Current)**\n- Dual Dataset Acquisition\n- Leakage-safe Preprocessing\n- Baseline ML Multi-target Models\n- Streamlit Dashboard\n- Local Engineering Copilot")
    with roadmap_cols[1]:
        st.info("**Phase 2 (Next)**\n- Graph Neural Network (GNN) on Layout Netlists\n- Layout GDSII Polygon Renderers\n- Automated PDK Migration\n- Extended Circuit Topologies")
    with roadmap_cols[2]:
        st.warning("**Phase 3 & 4 (Sign-off)**\n- SPICE In-the-Loop Active Learning\n- Full RL Placement Optimizer\n- Foundry Verification Integration\n- Final Demonstration (16 Nov 2026)")

