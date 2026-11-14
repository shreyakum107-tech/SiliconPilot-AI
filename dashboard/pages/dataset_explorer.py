"""
Page 2: Dataset Explorer — SiliconPilot AI
"""
import streamlit as st
import pandas as pd
import numpy as np
from dashboard.components.header import render_header
from dashboard.components.plots import plot_correlation_heatmap
from src.data.iclr_loader import ICLRAdaptLoader
from src.data.osiris_loader import OsirisLoader
from src.data.schema_inspector import SchemaInspector


@st.cache_data
def load_iclr_data():
    loader = ICLRAdaptLoader()
    return loader.load()


@st.cache_data
def load_osiris_sample():
    loader = OsirisLoader()
    return loader.load(source="sample")


@st.cache_data
def load_osiris_parquet_meta():
    loader = OsirisLoader()
    return loader.load(source="parquet", nrows=1000)


def render():
    render_header("Dataset Explorer", "Inspect Official Benchmarks: ICLR-ADAPT and OSIRIS")

    dataset_choice = st.radio(
        "Select Dataset Pipeline to Explore:",
        ["Dataset A: ICLR-ADAPT (Physical Geometry)", "Dataset B: OSIRIS (Electrical QoS & Parasitics)", "Dataset B: OSIRIS (89,108 Variant Archive)"],
        horizontal=True,
    )

    if dataset_choice.startswith("Dataset A"):
        df = load_iclr_data()
        st.subheader("📊 ICLR-ADAPT Benchmark Dataset")
        st.markdown(
            """
            - **Origin:** Official ICLR Analog Layout Dataset (`xin-xi-xiao/ICLR-ADAPT`)
            - **Scope:** 3,760 verified observations across 40 circuits and 3 PDK domains (14nm, 65nm, SKY130).
            - **Key Properties:** 35-dimensional continuous/discrete layout actions, bounding-box evaluation area (`Aeval`), signal and power metal length (`Leq_signal`, `Leq_power`), intermetal cut count (`Ncut_intermetal`), and recorded verification labels (`G`, `C`, `L`, `DRC_total`).
            """
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Rows", f"{len(df):,}")
        c2.metric("Circuits", f"{df['circuit'].nunique()}")
        c3.metric("PDKs", f"{df['pdk'].nunique()}")
        c4.metric("Verification Clean (L)", f"{df['L'].sum():,} ({df['L'].mean()*100:.1f}%)")

        tab1, tab2, tab3 = st.tabs(["Data Table", "Feature Correlations", "Schema & Quality"])
        with tab1:
            st.dataframe(df[["circuit", "pdk", "Aeval", "Leq_signal", "Leq_power", "Ncut_intermetal", "G", "C", "L", "DRC_total"]].head(100), use_container_width=True)
        with tab2:
            num_cols = ["Aeval", "Leq_signal", "Leq_power", "Ncut_intermetal", "DRC_total", "elapsed_s"]
            st.plotly_chart(plot_correlation_heatmap(df[num_cols], title="ICLR-ADAPT Geometry Correlations"), use_container_width=True)
        with tab3:
            inspector = SchemaInspector(df[["circuit", "pdk", "Aeval", "Leq_signal", "Leq_power", "Ncut_intermetal", "L", "DRC_total"]], name="ICLR-ADAPT")
            report = inspector.run()
            st.json(report["columns"])

    elif "Electrical QoS" in dataset_choice:
        df = load_osiris_sample()
        st.subheader("⚡ OSIRIS Electrical QoS & Sizing Dataset")
        st.markdown(
            """
            - **Origin:** OSIRIS Benchmark Dataset (`hardware-fab/osiris`)
            - **Scope:** Transistor sizing (W, L, fingers, multiplicity) mapped to post-layout electrical simulation QoS metrics.
            - **Key Metrics:** Low-frequency DC Gain (dB), Gain-Bandwidth Product (GBW), Phase Margin (°), Slew Rate (V/µs), Power (W), Area (µm²).
            """
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Layout Samples", f"{len(df):,}")
        c2.metric("Mean DC Gain", f"{df['dc_gain'].mean():.1f} dB")
        c3.metric("Mean GBW", f"{df['gain_bandwidth_product'].mean()/1e6:.1f} MHz")
        c4.metric("DRC Clean Rate", f"{df['drc_clean'].mean()*100:.1f}%")

        tab1, tab2, tab3 = st.tabs(["Data Table", "Correlation Matrix", "Statistics"])
        with tab1:
            st.dataframe(df.head(100), use_container_width=True)
        with tab2:
            st.plotly_chart(plot_correlation_heatmap(df, title="Transistor Sizing vs Electrical QoS Correlations"), use_container_width=True)
        with tab3:
            st.dataframe(df.describe().round(4).T, use_container_width=True)

    else:
        df = load_osiris_parquet_meta()
        st.subheader("📦 OSIRIS 89,108 Layout Variants (Official Parquet Archive)")
        st.markdown(
            """
            - **Total Records:** 89,108 variants across 5 operational amplifier families.
            - **Parasitic Extraction (PEX):** Unpacked multi-interval parasitic degradation score arrays.
            """
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Archive Rows", "89,108")
        c2.metric("Amplifier Families", "5 Topologies")
        c3.metric("Variants / Family", "101 Perturbations")
        st.dataframe(df.head(100), use_container_width=True)

