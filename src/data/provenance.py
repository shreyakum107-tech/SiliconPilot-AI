"""Where each dataset comes from, and what may be said about results based on it.

Every table that the loaders return carries its provenance in ``frame.attrs["provenance"]``. A file is called
published benchmark data only when its SHA-256 equals that of the file the publisher released.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from typing import Any, Callable
import urllib.request
import uuid

import pandas as pd

from config.settings import DATA_DIR, RAW_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)

BENCHMARK, UNVERIFIED, SYNTHETIC, FALLBACK, UNAVAILABLE, UNKNOWN = (
    "benchmark", "unverified", "synthetic", "fallback", "unavailable", "unknown",
)
GENERATED = {SYNTHETIC, FALLBACK}

ORIGIN_LABELS = {
    BENCHMARK: "Published benchmark data",
    UNVERIFIED: "Unverified copy",
    SYNTHETIC: "Generated data",
    FALLBACK: "Generated fallback data",
    UNAVAILABLE: "Not available",
    UNKNOWN: "Unknown origin",
}
ORIGIN_NOTES = {
    BENCHMARK: "This file is identical to the one its publisher released.",
    UNVERIFIED: "This file differs from the published file that SiliconPilot knows, so it is not treated as benchmark data.",
    SYNTHETIC: "These rows come from equations and random numbers. They are not measurements, simulations or benchmark data.",
    FALLBACK: "These rows were made up because the published dataset was missing. They are not benchmark data.",
    UNAVAILABLE: "The file is not on this computer. Nothing is shown in its place.",
    UNKNOWN: "The origin of this data was not recorded.",
}
EVALUATION_BASIS = {
    BENCHMARK: "Tested on held-out rows of the published dataset, split by this project. Nobody has independently validated the result.",
    UNVERIFIED: "Tested on held-out rows of a file that could not be confirmed as the published dataset. Not benchmark performance.",
    SYNTHETIC: "Tested on held-out generated rows. The score shows only how well the model fits data that this project generated. Not benchmark performance.",
    FALLBACK: "Tested on held-out rows of made-up fallback data. Not benchmark performance.",
    UNKNOWN: "The origin of the test data was not recorded. Do not treat the score as benchmark performance.",
}
# The model trust policy uses a smaller set of names.
_POLICY_ORIGINS = {BENCHMARK: "benchmark", SYNTHETIC: "synthetic", FALLBACK: "synthetic"}


class ProvenanceError(RuntimeError):
    """The data is not of the kind that this step needs."""


class DatasetUnavailableError(ProvenanceError):
    """The dataset is not on this computer and could not be downloaded. No substitute is returned."""


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    name: str
    path: Path
    source: str
    limitations: tuple[str, ...]
    published_sha256: str | None = None  # None for data that this project generates
    download_url: str | None = None
    size: str = ""


ICLR_ADAPT = DatasetSpec(
    "iclr_adapt", "ICLR-ADAPT", RAW_DIR / "iclr_adapt" / "index.csv",
    "https://github.com/xin-xi-xiao/ICLR-ADAPT",
    (
        "The layouts were made by the ALIGN tool, not taken from silicon.",
        "The 14nm and 65nm processes are mock PDKs.",
        "G, C, L and DRC_total record ALIGN's own checks. They are not foundry DRC/LVS or electrical results.",
        "Failed and incomplete runs are left out, so the data cannot show how often layout generation fails.",
    ),
    # Compared with the publisher's file on 2026-12-25.
    published_sha256="fd747733c73ad23062d4f94bfb7ee47ecd758998253ac23de6bbc09067c05fd5",
    download_url="https://raw.githubusercontent.com/xin-xi-xiao/ICLR-ADAPT/main/index.csv",
    size="9 MB",
)
OSIRIS_VARIANTS = DatasetSpec(
    "osiris_variants", "OSIRIS variants table", RAW_DIR / "osiris" / "variants.parquet",
    "https://huggingface.co/datasets/hardware-fab/osiris",
    (
        "The layouts were made by the OSIRIS pipeline, not taken from silicon.",
        "This table holds area and PEX scores only. Transistor sizes and simulation results are not in it.",
        "PEX scores describe the published layouts. They are not extraction results for your layout.",
    ),
    # Compared with the publisher's file on 2026-12-25.
    published_sha256="be761c3cfdeb40ee216745d80d8f7f41ca7b11fb90f4bd9cc7a8945f64cde532",
    download_url="https://huggingface.co/datasets/hardware-fab/osiris/resolve/main/viewer/variants.parquet",
    size="4 MB",
)
GENERATED_SAMPLE = DatasetSpec(
    "osiris_style_sample", "OSIRIS-style generated sample", DATA_DIR / "sample" / "osiris_sample.csv",
    "data/sample/generate_sample.py in this project",
    (
        "The rows are not part of the published OSIRIS dataset. Only some column names are similar.",
        "Gain, GBW, phase margin, slew rate, CMRR, power and area come from simple equations with random noise.",
        "The `drc_clean` and `lvs_verified` values are labels drawn at random, with fewer clean ones at large placement offsets. No DRC or LVS was run.",
    ),
)
DATASETS = (ICLR_ADAPT, OSIRIS_VARIANTS, GENERATED_SAMPLE)


@dataclass(frozen=True)
class Provenance:
    dataset_id: str
    name: str
    origin: str
    source: str
    limitations: tuple[str, ...] = ()
    sha256: str | None = None
    downloaded_at: str | None = None  # known only for files that this app downloaded
    rows_used: str = "all rows"

    @property
    def label(self) -> str:
        return ORIGIN_LABELS[self.origin]

    @property
    def note(self) -> str:
        return ORIGIN_NOTES[self.origin]

    @property
    def title(self) -> str:
        """A dataset name that can never be read without its origin."""
        return f"{self.name} ({self.label.lower()})"

    @property
    def evaluation_basis(self) -> str:
        return EVALUATION_BASIS.get(self.origin, EVALUATION_BASIS[UNKNOWN])

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "limitations": list(self.limitations), "origin_label": self.label, "origin_note": self.note}


UNKNOWN_PROVENANCE = Provenance("unknown", "Unknown dataset", UNKNOWN, "Not recorded")


def policy_origin(origin: Any) -> str:
    """The matching data origin name in config/model_trust_policy.json."""
    return _POLICY_ORIGINS.get(origin, "unknown") if isinstance(origin, str) else "unknown"


def attach(frame: Any, provenance: Provenance) -> Any:
    """Record the provenance on a DataFrame or Series and return it."""
    frame.attrs["provenance"] = provenance.as_dict()
    return frame


def provenance_of(frame: Any) -> Provenance:
    """Read the provenance back. Missing or damaged information counts as unknown."""
    data = getattr(frame, "attrs", {}).get("provenance")
    if not isinstance(data, dict) or data.get("origin") not in ORIGIN_LABELS:
        return UNKNOWN_PROVENANCE
    try:
        known = {name: data[name] for name in Provenance.__dataclass_fields__ if name in data}
        return Provenance(**{**known, "limitations": tuple(known.get("limitations", ()))})
    except TypeError:
        return UNKNOWN_PROVENANCE


def shared_provenance(*frames: Any) -> Provenance:
    """The provenance that all the tables share. Tables from different sources must not be mixed in one score.

    Plain arrays cannot carry provenance, so only tables are compared.
    """
    found = [provenance_of(frame) for frame in frames if hasattr(frame, "attrs")] or [UNKNOWN_PROVENANCE]
    if any(item != found[0] for item in found):
        raise ProvenanceError("Training and test rows do not come from the same dataset: " + ", ".join(sorted({item.title for item in found})))
    return found[0]


def require_origin(frame: Any, expected: str) -> Provenance:
    """Stop unless the table has exactly the expected origin."""
    provenance = provenance_of(frame)
    if provenance.origin != expected:
        raise ProvenanceError(f"{provenance.name}: expected {ORIGIN_LABELS[expected].lower()}, found {provenance.label.lower()}.")
    return provenance


def _download_record(path: Path) -> Path:
    return path.with_name(path.name + ".download.json")


def _describe(spec: DatasetSpec, path: Path, sha256: str | None) -> Provenance:
    if sha256 is None:
        origin = UNAVAILABLE
    elif spec.published_sha256 is None:
        origin = SYNTHETIC
    else:
        origin = BENCHMARK if sha256 == spec.published_sha256 else UNVERIFIED
    downloaded_at = None
    if sha256 and spec.download_url:
        try:
            record = json.loads(_download_record(path).read_text(encoding="utf-8"))
            downloaded_at = str(record["downloaded_at"]) if record.get("sha256") == sha256 else None
        except (OSError, ValueError, KeyError, AttributeError):
            pass
    return Provenance(spec.dataset_id, spec.name, origin, spec.source, spec.limitations, sha256, downloaded_at)


def inspect_dataset(spec: DatasetSpec, path: Path | None = None) -> Provenance:
    """Check a dataset file on this computer. Never downloads anything."""
    path = path or spec.path
    try:
        with path.open("rb") as stream:
            return _describe(spec, path, hashlib.file_digest(stream, "sha256").hexdigest())
    except OSError:
        return _describe(spec, path, None)


def read_dataset(spec: DatasetSpec, path: Path) -> tuple[BytesIO, Provenance]:
    """Read a dataset file once, so that the checked bytes are the bytes that get loaded."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise DatasetUnavailableError(f"{spec.name} is not available: {path.name} could not be read. No other data is used in its place.") from exc
    return BytesIO(data), _describe(spec, path, hashlib.sha256(data).hexdigest())


def download_dataset(spec: DatasetSpec, target: Path, check: Callable[[Path], None], *, timeout: int = 40) -> Path:
    """Download a published file. Incomplete or wrong content is rejected, and an existing file is kept under another name.

    ``check`` opens the new file and raises if it is not the expected kind of table.
    """
    temporary = target.with_name(f"{target.stem}.{uuid.uuid4().hex[:8]}.tmp")
    logger.info("Downloading %s from %s", spec.name, spec.download_url)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(str(spec.download_url), headers={"User-Agent": "SiliconPilot-AI/1.0"})
        digest, size = hashlib.sha256(), 0
        with urllib.request.urlopen(request, timeout=timeout) as response, temporary.open("wb") as stream:
            expected_size = response.headers.get("Content-Length")
            while chunk := response.read(65536):
                stream.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        if expected_size and int(expected_size) != size:
            raise ValueError(f"the download stopped after {size:,} of {int(expected_size):,} bytes")
        check(temporary)
        now = datetime.now(timezone.utc)
        earlier = target.with_name(f"{target.stem}.previous-{now:%Y%m%dT%H%M%S%f}{target.suffix}") if target.exists() else None
        if earlier:
            os.replace(target, earlier)
        try:
            os.replace(temporary, target)
        except OSError:
            if earlier:
                os.replace(earlier, target)
            raise
    except Exception as exc:
        logger.error("Could not download %s: %s", spec.name, type(exc).__name__)
        raise DatasetUnavailableError(f"{spec.name} is not available: the download failed ({exc}). No other data is used in its place.") from exc
    finally:
        temporary.unlink(missing_ok=True)
    record = {"url": spec.download_url, "downloaded_at": now.isoformat(timespec="seconds"), "sha256": digest.hexdigest(), "bytes": size}
    try:
        _download_record(target).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        logger.warning("%s was downloaded, but its download time could not be recorded: %s", spec.name, type(exc).__name__)
    if record["sha256"] != spec.published_sha256:
        logger.warning("%s differs from the published file that SiliconPilot knows. It is labelled as an unverified copy.", spec.name)
    return target


def require_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValueError("the file is not the expected table; missing columns: " + ", ".join(missing))


def selected(provenance: Provenance, used: int, loaded: int, reason: str) -> Provenance:
    """Note that only some of the loaded rows are used."""
    if used == loaded:
        return provenance
    before = "" if provenance.rows_used == "all rows" else f" ({provenance.rows_used})"
    return replace(provenance, rows_used=f"{used:,} of {loaded:,} rows{before}: {reason}")


def limited(provenance: Provenance, rows: int | None) -> Provenance:
    """Note that only the first rows of a file were loaded."""
    return provenance if rows is None else replace(provenance, rows_used=f"first {rows:,} rows only")
