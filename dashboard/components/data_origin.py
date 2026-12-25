"""Shows where data comes from, in the same words on every page."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.data.provenance import (
    BENCHMARK, DATASETS, FALLBACK, SYNTHETIC, UNAVAILABLE, UNVERIFIED, DatasetSpec, Provenance, inspect_dataset,
)

_COLORS = {BENCHMARK: "blue", SYNTHETIC: "orange", FALLBACK: "red", UNVERIFIED: "red", UNAVAILABLE: "gray"}


def show_origin(provenance: Provenance) -> None:
    """The origin, its meaning, the source and the limitations of one dataset."""
    st.badge(provenance.label, color=_COLORS.get(provenance.origin, "gray"))
    message = f"**{provenance.name}: {provenance.label.lower()}.** {provenance.note}"
    (st.info if provenance.origin in {BENCHMARK, UNAVAILABLE} else st.warning)(message)
    details = [f"Source: {provenance.source}", f"Rows used: {provenance.rows_used}"]
    if provenance.downloaded_at:
        details.append(f"Downloaded: {provenance.downloaded_at}")
    if provenance.sha256:
        details.append(f"File SHA-256: `{provenance.sha256[:16]}…`")
    st.caption(" · ".join(details))
    if provenance.limitations:
        st.markdown("**Limitations**\n" + "\n".join(f"- {item}" for item in provenance.limitations))


def with_origin(frame: pd.DataFrame, provenance: Provenance) -> pd.DataFrame:
    """A copy whose first column names the origin, so that a table exported from the page keeps it."""
    shown = frame.drop(columns="data_origin", errors="ignore").copy()
    shown.insert(0, "data_origin", provenance.label)
    return shown


def dataset_status() -> list[tuple[DatasetSpec, Provenance]]:
    """The current state of every dataset. Reads local files only."""
    return [(spec, inspect_dataset(spec)) for spec in DATASETS]


def status_text(provenance: Provenance) -> dict[str, Any]:
    return {"Origin": provenance.label, "What that means": provenance.note}
