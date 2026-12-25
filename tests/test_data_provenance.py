"""Generated, fallback, unverified and missing data must never look like published benchmark data."""
from __future__ import annotations

from dataclasses import replace
import hashlib
from io import BytesIO
import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import scripts.train_baseline_models as training
from src.data import provenance
from src.data.iclr_loader import ICLRAdaptLoader
from src.data.osiris_loader import OsirisLoader
from src.data.preprocessing import DataPreprocessor
from src.data.provenance import (
    BENCHMARK, DATASETS, EVALUATION_BASIS, FALLBACK, GENERATED_SAMPLE, ICLR_ADAPT, OSIRIS_VARIANTS, SYNTHETIC, UNAVAILABLE,
    UNKNOWN, UNVERIFIED, DatasetUnavailableError, Provenance, ProvenanceError, attach, inspect_dataset, provenance_of,
    require_origin, shared_provenance,
)
from src.data.schema_inspector import SchemaInspector
from src.models.model_registry import ModelRegistry
from src.models.performance_predictor import PerformancePredictor
from src.models.quality_classifier import QualityClassifier

ROOT = Path(__file__).resolve().parents[1]


def _iclr_rows(count: int = 12) -> pd.DataFrame:
    return pd.DataFrame({
        "circuit": [f"C{i % 4}" for i in range(count)], "pdk": "14nm",
        "normalized35": [json.dumps([i / count] * 35) for i in range(count)],
        "Aeval": range(count), "Leq_signal": range(count), "Leq_power": range(count), "Ncut_intermetal": range(count),
        "L": True, "DRC_total": 0,
    })


def _variant_rows() -> pd.DataFrame:
    scores = [[0.0, 1.0, 0.1], [1.0, 2.0, 0.2], [2.0, 3.0, 0.3]]
    return pd.DataFrame({"circuit_family": ["a", "b"], "circuit_instance": ["a1", "b1"], "variant": ["variant_0", "variant_1"], "area": [1.0, 2.0], "pex_score": [scores, scores]})


class _Response(BytesIO):
    def __init__(self, data: bytes, length: int | None = None):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data) if length is None else length)}


@pytest.fixture
def web(monkeypatch):
    """Stand-in for the publishers' sites. Without a reply every request fails."""
    state = {"reply": None, "calls": 0}

    def urlopen(request, timeout):
        state["calls"] += 1
        if state["reply"] is None:
            raise OSError("no connection")
        return _Response(*state["reply"])

    monkeypatch.setattr(provenance.urllib.request, "urlopen", urlopen)
    return state


# --- which kind of data is it? -------------------------------------------------------------------

def test_only_the_publishers_exact_file_is_benchmark_data(tmp_path, monkeypatch):
    path = tmp_path / "index.csv"
    path.write_text(_iclr_rows().to_csv(index=False), encoding="utf-8")
    assert inspect_dataset(ICLR_ADAPT, path).origin == UNVERIFIED
    frame = ICLRAdaptLoader(raw_dir=tmp_path).load()
    assert provenance_of(frame).origin == UNVERIFIED and "benchmark" not in provenance_of(frame).title
    known = replace(ICLR_ADAPT, published_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert inspect_dataset(known, path).origin == BENCHMARK
    path.write_bytes(path.read_bytes() + b"\n")
    assert inspect_dataset(known, path).origin == UNVERIFIED


def test_missing_and_generated_files_have_their_own_origin(tmp_path):
    assert inspect_dataset(OSIRIS_VARIANTS, tmp_path / "none").origin == UNAVAILABLE
    sample = inspect_dataset(GENERATED_SAMPLE)
    assert sample.origin == SYNTHETIC and sample.label == "Generated data"


@pytest.mark.parametrize("spec", [ICLR_ADAPT, OSIRIS_VARIANTS], ids=lambda spec: spec.dataset_id)
def test_the_local_downloads_are_the_published_files(spec):
    if not spec.path.is_file():
        pytest.skip(f"{spec.name} is not on this computer.")
    assert inspect_dataset(spec).origin == BENCHMARK


def test_every_origin_except_benchmark_denies_benchmark_performance():
    for origin, text in EVALUATION_BASIS.items():
        assert ("benchmark performance" in text.lower() and "not" in text.lower()) != (origin == BENCHMARK)
    assert "independently validated" in EVALUATION_BASIS[BENCHMARK]


# --- missing data and failed downloads -----------------------------------------------------------

def test_a_failed_download_returns_no_data(tmp_path, web):
    for load in (ICLRAdaptLoader(raw_dir=tmp_path / "i").load, OsirisLoader(raw_dir=tmp_path / "o").load):
        with pytest.raises(DatasetUnavailableError, match="No other data is used"):
            load()
    assert web["calls"] == 2
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]


def test_nothing_is_downloaded_when_the_caller_forbids_it(tmp_path, web):
    for loader in (ICLRAdaptLoader(raw_dir=tmp_path), OsirisLoader(raw_dir=tmp_path)):
        with pytest.raises(DatasetUnavailableError):
            loader.load(download=False)
    assert web["calls"] == 0


def test_a_failed_load_does_not_leave_older_rows_behind(tmp_path, web):
    loader = OsirisLoader(raw_dir=tmp_path)
    loader.load(source="sample")
    with pytest.raises(DatasetUnavailableError):
        loader.load(source="parquet")
    with pytest.raises(DatasetUnavailableError):
        loader.get_features_and_targets(task="area")


def test_a_missing_sample_is_not_replaced_by_the_published_table(tmp_path, web):
    loader = OsirisLoader()
    loader.sample_file = tmp_path / "none.csv"
    with pytest.raises(DatasetUnavailableError):
        loader.load(source="sample")
    with pytest.raises(ValueError):
        loader.load(source="smaple")


def test_fallback_rows_need_an_explicit_request_and_stay_marked(tmp_path, web):
    loader = ICLRAdaptLoader(raw_dir=tmp_path)
    frame = loader.load(allow_fallback=True)
    assert provenance_of(frame).origin == FALLBACK and set(frame["data_origin"]) == {FALLBACK}
    for part in loader.get_features_and_targets("geometry")[:2]:
        assert provenance_of(part).origin == FALLBACK
        with pytest.raises(ProvenanceError):
            require_origin(part, BENCHMARK)


@pytest.mark.parametrize("reply", [
    (b"<html>Too many requests</html>",),
    (b"",),
    (_iclr_rows().to_csv(index=False).encode(), 10_000_000),
], ids=["error page", "empty", "cut off"])
def test_a_wrong_or_incomplete_download_is_rejected(tmp_path, web, reply):
    web["reply"] = reply
    with pytest.raises(DatasetUnavailableError):
        ICLRAdaptLoader(raw_dir=tmp_path).load()
    assert not list(tmp_path.iterdir())


def test_a_download_records_its_source_and_is_checked_against_the_published_file(tmp_path, web):
    web["reply"] = (_iclr_rows().to_csv(index=False).encode(),)
    found = provenance_of(ICLRAdaptLoader(raw_dir=tmp_path).load())
    assert found.origin == UNVERIFIED and found.downloaded_at
    record = json.loads((tmp_path / "index.csv.download.json").read_text(encoding="utf-8"))
    assert record["url"] == ICLR_ADAPT.download_url and record["sha256"] == found.sha256
    (tmp_path / "index.csv").write_text(_iclr_rows(8).to_csv(index=False), encoding="utf-8")
    assert inspect_dataset(ICLR_ADAPT, tmp_path / "index.csv").downloaded_at is None, "the record is for another file"


def test_a_new_download_keeps_the_existing_file(tmp_path, web):
    path = tmp_path / "index.csv"
    path.write_bytes(b"my earlier file")
    loader = ICLRAdaptLoader(raw_dir=tmp_path)
    assert loader.download_if_missing() == path and web["calls"] == 0
    with pytest.raises(DatasetUnavailableError):
        loader.download_if_missing(force=True)
    assert path.read_bytes() == b"my earlier file"
    web["reply"] = (_iclr_rows().to_csv(index=False).encode(),)
    loader.download_if_missing(force=True)
    (kept,) = tmp_path.glob("index.previous-*.csv")
    assert kept.read_bytes() == b"my earlier file"


def test_file_errors_lose_neither_the_old_file_nor_the_new_one(tmp_path, web, monkeypatch):
    path = tmp_path / "index.csv"
    path.write_bytes(b"my earlier file")
    web["reply"] = (_iclr_rows().to_csv(index=False).encode(),)
    move = provenance.os.replace

    def locked(source, target):
        if str(source).endswith(".tmp"):
            raise PermissionError("locked")
        return move(source, target)

    monkeypatch.setattr(provenance.os, "replace", locked)
    with pytest.raises(DatasetUnavailableError):
        ICLRAdaptLoader(raw_dir=tmp_path).download_if_missing(force=True)
    assert [item.name for item in tmp_path.iterdir()] == ["index.csv"] and path.read_bytes() == b"my earlier file"

    monkeypatch.setattr(provenance.os, "replace", move)
    (tmp_path / "index.csv.download.json").mkdir()  # the record cannot be written
    ICLRAdaptLoader(raw_dir=tmp_path).download_if_missing(force=True)
    assert path.stat().st_size > 100


# --- provenance through the pipeline ---------------------------------------------------------------

def test_the_record_counts_the_rows_that_were_really_used():
    loader = OsirisLoader()
    loader.load(source="sample")
    X, y, _ = loader.get_features_and_targets("performance")
    assert provenance_of(X).rows_used.startswith(f"{len(X)} of 500 rows") and provenance_of(y) == provenance_of(X)


def test_plain_arrays_are_still_accepted_as_labels():
    X_train, X_test, y_train, y_test = _sample_split("quality")
    model = QualityClassifier(n_estimators=2)
    model.train_and_evaluate(X_train, X_test, y_train.to_numpy(), y_test.to_numpy())
    assert model.provenance_.origin == SYNTHETIC


def test_a_partial_load_says_so():
    if not ICLR_ADAPT.path.is_file():
        pytest.skip("ICLR-ADAPT is not on this computer.")
    assert provenance_of(ICLRAdaptLoader().load(nrows=50, download=False)).rows_used == "first 50 rows only"


def _sample_split(task: str):
    loader = OsirisLoader()
    loader.load(source="sample")
    X, y, groups = loader.get_features_and_targets(task)
    return DataPreprocessor().split_data(X, y, groups=groups)


def test_provenance_survives_loading_splitting_and_inspection():
    frame = OsirisLoader().load(source="sample", nrows=20)
    assert provenance_of(frame).rows_used == "first 20 rows only"
    assert SchemaInspector(frame).run()["provenance"]["origin"] == SYNTHETIC
    for part in _sample_split("performance"):
        assert provenance_of(part).origin == SYNTHETIC


def test_missing_or_damaged_provenance_counts_as_unknown():
    frame = pd.DataFrame({"a": [1]})
    assert provenance_of(frame).origin == UNKNOWN
    for bad in ("benchmark", {"origin": "official"}, {"origin": BENCHMARK}):
        frame.attrs["provenance"] = bad
        assert provenance_of(frame).origin == UNKNOWN


def test_rows_from_different_datasets_cannot_share_a_score():
    first, second = pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [1]})
    attach(first, Provenance("x", "X", SYNTHETIC, "s"))
    with pytest.raises(ProvenanceError):
        shared_provenance(first, second)


def test_labels_are_never_invented(tmp_path):
    path = tmp_path / "variants.parquet"
    _variant_rows().to_parquet(path)
    loader = OsirisLoader(raw_dir=tmp_path)
    loader.load(source="parquet")
    with pytest.raises(ValueError, match="no DRC"):
        loader.get_features_and_targets("quality")
    loader.load(source="sample")
    loader._df = loader._df.drop(columns="drc_clean")
    with pytest.raises(ValueError, match="No label is assumed"):
        loader.get_features_and_targets("quality")


@pytest.mark.parametrize("predictor,task,name", [
    (PerformancePredictor(n_estimators=2), "performance", "osiris_electrical_performance_predictor"),
    (QualityClassifier(n_estimators=2), "quality", "layout_verification_classifier"),
])
def test_a_model_trained_on_generated_data_is_recorded_as_such(tmp_path, predictor, task, name):
    predictor.train_and_evaluate(*_sample_split(task))
    registry = ModelRegistry(registry_dir=tmp_path)
    predictor.save(registry, model_name=name)
    entry = registry.list_models()[name]
    assert entry["dataset_name"] == "OSIRIS-style generated sample (generated data)"
    assert entry["data_provenance"]["origin"] == SYNTHETIC and "Not benchmark performance" in entry["evaluation_basis"]
    assert registry._load_registered_bundle(name)["data_provenance"] == entry["data_provenance"]
    assert registry.get_model_status(name)["data_origin"] == "synthetic"


@pytest.mark.parametrize("origin", [SYNTHETIC, FALLBACK, UNVERIFIED, UNKNOWN])
def test_a_benchmark_policy_does_not_cover_a_model_trained_on_other_data(tmp_path, origin):
    name = "osiris_area_pex_predictor"
    registry = ModelRegistry(registry_dir=tmp_path)
    registry.save_model(name, {}, data_provenance=Provenance("x", "X", BENCHMARK, "s"))
    assert registry.load_model_for_permitted_use(name, "exploratory_analysis") is not None
    registry.save_model(name, {}, data_provenance=Provenance("x", "X", origin, "s"))
    status = registry.get_model_status(name)
    assert status["trust_label"] == "unapproved" and status["data_origin"] != "benchmark"
    assert registry.load_model_for_permitted_use(name, "exploratory_analysis") is None


def test_a_model_without_a_record_is_not_presented_as_benchmark_trained(tmp_path):
    name = "osiris_area_pex_predictor"
    registry = ModelRegistry(registry_dir=tmp_path)
    registry.save_model(name, {})
    status = registry.get_model_status(name)
    assert status["trust_label"] == "unapproved" and status["data_origin"] == UNKNOWN
    assert status["evaluation_basis"] == EVALUATION_BASIS[UNKNOWN]
    assert registry.load_model_for_permitted_use(name, "exploratory_analysis") is None


def test_the_status_explains_the_recorded_origin(tmp_path):
    registry = ModelRegistry(registry_dir=tmp_path)
    for origin in (UNVERIFIED, FALLBACK):
        registry.save_model("osiris_area_pex_predictor", {}, data_provenance=Provenance("x", "X", origin, "s"))
        assert registry.get_model_status("osiris_area_pex_predictor")["evaluation_basis"] == EVALUATION_BASIS[origin]


def test_a_mismatch_never_improves_a_quarantined_model(tmp_path):
    registry = ModelRegistry(registry_dir=tmp_path)
    registry.save_model("layout_verification_classifier", {}, data_provenance=Provenance("x", "X", BENCHMARK, "s"))
    assert registry.get_model_status("layout_verification_classifier")["trust_label"] == "quarantined"


def test_training_stops_before_anything_is_saved_when_a_dataset_is_missing(tmp_path, monkeypatch, web):
    monkeypatch.setattr(training, "ICLRAdaptLoader", lambda: ICLRAdaptLoader(raw_dir=tmp_path / "raw"))
    monkeypatch.setattr(training, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(training, "REPORTS_DIR", tmp_path / "reports")
    with pytest.raises(DatasetUnavailableError):
        training.train_all_models()
    assert not (tmp_path / "models").exists() and not (tmp_path / "reports").exists()


def test_training_refuses_an_unverified_file(tmp_path, monkeypatch):
    (tmp_path / "index.csv").write_text(_iclr_rows().to_csv(index=False), encoding="utf-8")
    monkeypatch.setattr(training, "ICLRAdaptLoader", lambda: ICLRAdaptLoader(raw_dir=tmp_path))
    with pytest.raises(ProvenanceError, match="unverified copy"):
        training.load_training_data()


@pytest.mark.parametrize("loader,kwargs", [("variants", {"source": "parquet"}), ("sample", {"source": "sample"})])
def test_training_checks_the_origin_of_the_osiris_tables_too(monkeypatch, loader, kwargs):
    original = OsirisLoader.load

    def load(self, source="auto", **options):
        frame = original(self, "sample", nrows=5)
        if source == kwargs["source"]:
            attach(frame, Provenance("x", "Swapped", UNVERIFIED, "s"))
        else:
            attach(frame, Provenance("x", "Fine", BENCHMARK if source == "parquet" else SYNTHETIC, "s"))
        return frame

    monkeypatch.setattr(OsirisLoader, "load", load)
    monkeypatch.setattr(ICLRAdaptLoader, "load", lambda self: attach(pd.DataFrame(), Provenance("x", "Fine", BENCHMARK, "s")))
    with pytest.raises(ProvenanceError, match="Swapped"):
        training.load_training_data()


def test_a_complete_training_run_records_the_origin_of_every_model(tmp_path, monkeypatch):
    if not (ICLR_ADAPT.path.is_file() and OSIRIS_VARIANTS.path.is_file()):
        pytest.skip("The published datasets are not on this computer.")
    loaders = training.load_training_data()
    for loader, rows in zip(loaders, (400, 2000, 500)):
        loader._df = loader._df.sample(rows, random_state=1)
        assert provenance_of(loader._df).origin != UNKNOWN
    monkeypatch.setattr(training, "load_training_data", lambda: loaders)
    monkeypatch.setattr(training, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(training, "REPORTS_DIR", tmp_path)
    training.train_all_models()

    models = json.loads((tmp_path / "models_manifest.json").read_text(encoding="utf-8"))
    report = json.loads((tmp_path / "model_eval_report.json").read_text(encoding="utf-8"))
    _check_records(models, report)
    markdown = (tmp_path / "model_eval_report.md").read_text(encoding="utf-8")
    assert markdown.count("What the score means:") == 4 and markdown.count("Not benchmark performance") == 2


# --- saved records -----------------------------------------------------------------------------------

def _check_records(models: dict, report: dict) -> None:
    policy = json.loads((ROOT / "config/model_trust_policy.json").read_text(encoding="utf-8"))["models"]
    assert set(models) == set(report) == set(policy)
    for name, entry in models.items():
        origin = entry["data_provenance"]["origin"]
        assert origin == policy[name]["data_origin"] == report[name]["data_origin"]
        assert entry["data_provenance"] == report[name]["data_provenance"]
        assert entry["dataset_name"] == report[name]["dataset"]
        assert ("benchmark" in entry["dataset_name"]) == (origin == BENCHMARK)
        assert entry["metrics"] == report[name]["metrics"]


def test_saved_records_name_the_real_training_data():
    _check_records(
        json.loads((ROOT / "models/saved_models/models_manifest.json").read_text(encoding="utf-8")),
        json.loads((ROOT / "reports/model_eval_report.json").read_text(encoding="utf-8")),
    )


# --- pages ---------------------------------------------------------------------------------------------

def _page(name: str) -> AppTest:
    app = AppTest.from_string(f"import streamlit as st\nst.cache_data.clear()\nfrom dashboard.pages import {name}\n{name}.render()", default_timeout=60)
    app.run()
    assert not app.exception
    return app


def _text(app: AppTest) -> str:
    return " ".join(str(item.value) for kind in (app.markdown, app.caption, app.info, app.warning, app.error) for item in kind)


@pytest.fixture
def no_downloads_here(tmp_path, monkeypatch):
    """The pages see a computer without the two published files."""
    for spec in (ICLR_ADAPT, OSIRIS_VARIANTS):
        moved = replace(spec, path=tmp_path / spec.dataset_id / spec.path.name)
        for module in ("src.data.iclr_loader", "src.data.osiris_loader", "dashboard.pages.dataset_explorer"):
            monkeypatch.setattr(f"{module}.{'ICLR_ADAPT' if spec is ICLR_ADAPT else 'OSIRIS_VARIANTS'}", moved, raising=False)
    monkeypatch.setattr("dashboard.components.data_origin.DATASETS", tuple(
        replace(spec, path=tmp_path / spec.dataset_id / spec.path.name) if spec.download_url else spec for spec in DATASETS))
    return tmp_path


def test_the_explorer_marks_generated_data_in_text_and_in_the_table():
    app = _page("dataset_explorer")
    app.selectbox(key="dataset_explorer_choice").select(GENERATED_SAMPLE.name).run()
    assert not app.exception
    assert "generated data" in _text(app) and "not measurements, simulations or benchmark data" in _text(app)
    assert "No DRC or LVS was run" in _text(app)
    for table in app.dataframe:
        assert set(table.value["data_origin"]) == {"Generated data"}


def test_the_explorer_shows_a_missing_dataset_as_missing(no_downloads_here, web):
    app = _page("dataset_explorer")
    assert "not on this computer" in _text(app) and not app.dataframe and not app.metric
    assert web["calls"] == 0, "opening the page downloads nothing"
    app.button(key="download_iclr_adapt").click().run()
    assert web["calls"] == 1 and "download failed" in _text(app)
    assert not app.dataframe and not app.metric


def test_the_explorer_does_not_call_an_unverified_file_a_benchmark(no_downloads_here, web):
    web["reply"] = (_iclr_rows().to_csv(index=False).encode(),)
    app = _page("dataset_explorer")
    app.button(key="download_iclr_adapt").click().run()
    assert not app.exception
    assert "unverified copy" in _text(app) and "Published benchmark data" not in _text(app)
    assert set(app.dataframe[0].value["data_origin"]) == {"Unverified copy"}


def test_a_damaged_file_can_be_downloaded_again(no_downloads_here, web):
    damaged = no_downloads_here / "iclr_adapt" / "index.csv"
    damaged.parent.mkdir()
    damaged.write_text("<html>error</html>", encoding="utf-8")
    app = _page("dataset_explorer")
    assert "may be damaged" in _text(app) and not app.dataframe
    web["reply"] = (_iclr_rows().to_csv(index=False).encode(),)
    app.button(key="download_iclr_adapt").click().run()
    assert app.dataframe and list(damaged.parent.glob("index.previous-*.csv"))


def test_the_candidate_page_reports_a_missing_sample(tmp_path, monkeypatch):
    monkeypatch.setattr("src.data.osiris_loader.GENERATED_SAMPLE", replace(GENERATED_SAMPLE, path=tmp_path / "none.csv"))
    app = _page("candidate_comparison")
    app.radio[0].set_value(app.radio[0].options[-1]).run()
    assert not app.exception and "No other data is used" in _text(app)


def test_candidate_estimates_stay_marked_as_synthetic():
    from dashboard.pages.candidate_comparison import load_candidate_pool
    assert set(load_candidate_pool()["electrical_evidence_origin"]) == {"synthetic"}


def test_the_chat_explains_the_scores():
    from dashboard.chat import SiliconPilotChatbot
    text = str(SiliconPilotChatbot(secrets={}).respond("Show the model registry"))
    assert text.count("What its score means") == 4


def test_the_status_pages_use_the_checked_origin(no_downloads_here):
    for name in ("overview", "system_info"):
        table = next(item.value for item in _page(name).dataframe if "Origin" in item.value)
        assert list(table["Origin"])[:3] == ["Not available", "Not available", "Generated data"]


def test_the_evaluation_page_explains_every_score():
    app = _page("model_training")
    text = _text(app)
    assert text.count("What the score means:") == 4
    assert text.count("Not benchmark performance") == 2 and text.count("independently validated the result") == 2
    assert "same as using the average of each circuit family" in text
