"""Dataset explorer with source and evidence limitations kept explicit."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.components.data_origin import show_origin, with_origin
from dashboard.components.header import render_header
from dashboard.components.plots import plot_correlation_heatmap
from src.data.iclr_loader import ICLRAdaptLoader
from src.data.osiris_loader import OsirisLoader
from src.data.provenance import (
    GENERATED_SAMPLE, ICLR_ADAPT, OSIRIS_VARIANTS, UNVERIFIED, DatasetSpec, DatasetUnavailableError, inspect_dataset, provenance_of,
)
from src.data.schema_inspector import SchemaInspector

logger = logging.getLogger(__name__)


# Each loader takes the file's fingerprint, so that a changed file is read and checked again.
@st.cache_data(ttl=900)
def load_iclr_data(fingerprint: tuple[int, int]) -> pd.DataFrame:
    return ICLRAdaptLoader().load(download=False)


@st.cache_data(ttl=900)
def load_osiris_sample(fingerprint: tuple[int, int]) -> pd.DataFrame:
    return OsirisLoader().load(source="sample")


@st.cache_data(ttl=900)
def load_osiris_parquet_meta(fingerprint: tuple[int, int]) -> pd.DataFrame:
    return OsirisLoader().load(source="parquet", nrows=1000, download=False)


def _fingerprint(spec: DatasetSpec) -> tuple[int, int] | None:
    try:
        details = spec.path.stat()
    except OSError:
        return None
    return details.st_mtime_ns, details.st_size


def _offer_download(spec: DatasetSpec, download) -> None:
    if not spec.download_url:
        return
    if spec.path.exists():
        st.caption("You can download the publisher's file again. Your current file is kept under another name.")
    if st.button(f"Download from the publisher ({spec.size})", key=f"download_{spec.dataset_id}"):
        try:
            with st.spinner(f"Downloading {spec.name}…"):
                download()
        except DatasetUnavailableError as exc:
            st.error(str(exc))
        else:
            st.rerun()


def _load_or_report(loader, spec: DatasetSpec, download=None) -> pd.DataFrame | None:
    """Return the table with its origin shown above it, or say that it is not available. Nothing is substituted."""
    fingerprint = _fingerprint(spec)
    if fingerprint is None:
        show_origin(inspect_dataset(spec))
        _offer_download(spec, download)
        return None
    try:
        with st.spinner(f"Loading {spec.name}…"):
            frame = loader(fingerprint)
    except Exception as exc:
        logger.exception("Could not load dataset %s", spec.name)
        st.error(f"Could not load {spec.name}. The file may be damaged. No other data is shown in its place.")
        st.caption(f"Load error: {type(exc).__name__}")
        _offer_download(spec, download)
        return None
    if frame.empty:
        st.warning(f"{spec.name} contains no rows.")
        return None
    provenance = provenance_of(frame)
    show_origin(provenance)
    if provenance.origin == UNVERIFIED:
        _offer_download(spec, download)
    return frame


def _numeric(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    subset = frame[columns] if columns is not None else frame
    return subset.select_dtypes(include=[np.number]).apply(pd.to_numeric, errors="coerce")


def render() -> None:
    render_header("Dataset explorer", "Where each dataset comes from, what it contains and its limitations")

    dataset_choice = st.selectbox(
        "Dataset",
        [
            ICLR_ADAPT.name,
            GENERATED_SAMPLE.name,
            OSIRIS_VARIANTS.name,
        ],
        key="dataset_explorer_choice",
    )

    if dataset_choice == ICLR_ADAPT.name:
        df = _load_or_report(load_iclr_data, ICLR_ADAPT, lambda: ICLRAdaptLoader().download_if_missing(force=True))
        if df is None:
            return
        provenance = provenance_of(df)
        numeric_l = pd.to_numeric(df["L"], errors="coerce") if "L" in df else pd.Series(dtype=float)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows loaded", f"{len(df):,}")
        c2.metric("Circuits", f"{df['circuit'].nunique():,}" if "circuit" in df else "Unavailable")
        c3.metric("PDKs", f"{df['pdk'].nunique():,}" if "pdk" in df else "Unavailable")
        c4.metric(
            "ALIGN `L` label (not foundry DRC)",
            f"{int(numeric_l.sum()):,} / {int(numeric_l.notna().sum()):,}" if numeric_l.notna().any() else "Unavailable",
        )

        tab_data, tab_corr, tab_schema = st.tabs(["Data table", "Feature correlations", "Schema and quality"])
        with tab_data:
            preferred = ["circuit", "pdk", "Aeval", "Leq_signal", "Leq_power", "Ncut_intermetal", "G", "C", "L", "DRC_total"]
            visible = [column for column in preferred if column in df.columns]
            st.dataframe(with_origin(df[visible].head(100), provenance), width="stretch", hide_index=True)
        with tab_corr:
            candidates = ["Aeval", "Leq_signal", "Leq_power", "Ncut_intermetal", "DRC_total", "elapsed_s"]
            numeric = _numeric(df, [column for column in candidates if column in df.columns])
            st.plotly_chart(plot_correlation_heatmap(numeric, title=f"{provenance.title}: correlations"), width="stretch")
        with tab_schema:
            report = SchemaInspector(df, name="ICLR-ADAPT").run()
            st.metric("Schema quality score", f"{report['data_quality_score']:.1f} / 100")
            st.caption("The score counts missing values, duplicates and constant columns. It says nothing about engineering accuracy.")
            st.json(report)

    elif dataset_choice == GENERATED_SAMPLE.name:
        df = _load_or_report(load_osiris_sample, GENERATED_SAMPLE)
        if df is None:
            return
        provenance = provenance_of(df)
        numeric_drc = pd.to_numeric(df["drc_clean"], errors="coerce") if "drc_clean" in df else pd.Series(dtype=float)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Generated rows", f"{len(df):,}")
        c2.metric("Mean synthetic gain", f"{pd.to_numeric(df['dc_gain'], errors='coerce').mean():.1f} dB" if "dc_gain" in df else "Unavailable")
        c3.metric("Mean synthetic GBW", f"{pd.to_numeric(df['gain_bandwidth_product'], errors='coerce').mean()/1e6:.1f} MHz" if "gain_bandwidth_product" in df else "Unavailable")
        c4.metric(
            "Synthetic `drc_clean=True` share",
            f"{numeric_drc.mean()*100:.1f}%" if numeric_drc.notna().any() else "Unavailable",
        )

        tab_data, tab_corr, tab_stats = st.tabs(["Data table", "Feature correlations", "Statistics"])
        with tab_data:
            st.dataframe(with_origin(df.head(100), provenance), width="stretch", hide_index=True)
        with tab_corr:
            st.plotly_chart(plot_correlation_heatmap(_numeric(df), title=f"{provenance.title}: correlations"), width="stretch")
        with tab_stats:
            numeric = _numeric(df)
            if numeric.empty:
                st.info("No numeric columns are available for summary statistics.")
            else:
                st.dataframe(with_origin(numeric.describe().round(4).T, provenance), width="stretch")

    else:
        df = _load_or_report(load_osiris_parquet_meta, OSIRIS_VARIANTS, lambda: OsirisLoader().download_if_missing(force=True))
        if df is None:
            return
        provenance = provenance_of(df)
        c1, c2 = st.columns(2)
        c1.metric("Preview rows loaded", f"{len(df):,}")
        topology_column = next((column for column in ("topology", "circuit", "circuit_family") if column in df), None)
        c2.metric("Families in preview", f"{df[topology_column].nunique():,}" if topology_column else "Unavailable")
        st.dataframe(with_origin(df.head(100), provenance), width="stretch", hide_index=True)
