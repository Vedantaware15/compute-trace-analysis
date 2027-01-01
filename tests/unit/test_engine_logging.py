"""Tests of what the engine and the Python API log about a run."""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
from typing import Any

import polars as pl
import pytest

import cta
from cta import engine
from cta import plugins
from tests._fixtures import kineto
from tests._fixtures import logs
from tests._fixtures import nsys


@pytest.fixture
def run(tmp_path: pathlib.Path) -> dict[str, Any]:
    """Writes two traces, the second slower than the first.

    Returns:
        The arguments of ``cta.compare``.
    """
    for name, scale in (("a", 1.0), ("b", 1.5)):
        kineto.write_trace(tmp_path / f"{name}.json", gemm_us=600 * scale)
    return {
        "baseline": tmp_path / "a.json",
        "candidate": tmp_path / "b.json",
        "cache_dir": tmp_path / "cache",
    }


def test_options_and_groups_are_logged_before_the_traces_are_read(
    run: dict[str, Any],
) -> None:
    with logs.recorded() as records:
        cta.compare(**run, max_steps=2, gates={"mean_step_ms": 900})
    options = records.data("config.resolved")
    assert (options["max_steps"], options["alpha"]) == (2, 0.05)
    assert options["gates"] == {"mean_step_ms": 900}
    assert "cache_dir" not in options
    assert records.data("run.groups")["groups"] == [
        {"label": "a", "trials": 1, "formats": ["kineto"]},
        {"label": "b", "trials": 1, "formats": ["kineto"]},
    ]
    assert records.of("run.groups")[0]["msg"] == "comparing a with b"
    events = [record["event"] for record in records]
    assert events.index("run.groups") < events.index("cache.miss")


def test_ingest_records_name_their_trial(run: dict[str, Any]) -> None:
    trials = [run["baseline"], run["candidate"]]
    with logs.recorded() as records:
        cta.analyze(trials, label="both", cache_dir=run["cache_dir"])
    for event in ("cache.miss", "ingest.read"):
        found = [r["data"] for r in records.of(event)]
        assert sorted((d["group"], d["trial"]) for d in found) == [
            ("both", 0),
            ("both", 1),
        ]


@pytest.mark.parametrize("name", ["aspects", "ranks", "devices"])
def test_empty_list_that_selects_nothing_is_a_warning(
    run: dict[str, Any], name: str
) -> None:
    group = cta.resolve_trial_group(run["baseline"])
    config = cta.AnalysisConfig(cache_dir=run["cache_dir"])
    setattr(config, name, ())
    with logs.recorded() as records:
        engine.run_comparison((group,), config)
    assert records.data("config.empty_list") == {"option": name}


def test_same_trace_under_two_names_is_a_warning(run: dict[str, Any]) -> None:
    with logs.recorded() as records:
        cta.compare(**run)
    assert not records.of("ingest.same_trace")
    run["candidate"] = run["baseline"]
    with logs.recorded() as records:
        cta.compare(**run)
    assert records.data("ingest.same_trace") == {"trials": ["a_0", "a_1"]}
    assert records.data("groups.relabelled") == {
        "before": ["a", "a"],
        "after": ["a_0", "a_1"],
    }


def test_log_says_which_format_supplies_a_table(tmp_path: pathlib.Path) -> None:
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        kineto.write_trace(tmp_path / name / "t.json")
    nsys.write_sqlite(tmp_path / "a" / "t.sqlite")
    with logs.recorded() as records:
        report = cta.compare(
            tmp_path / "a", tmp_path / "b", cache_dir=tmp_path / "cache"
        )
    shadowed = records.data("tables.shadowed")
    assert (shadowed["group"], shadowed["trial"]) == ("a", 0)
    (tables,) = report.sources["a"]
    assert {"kernels", "steps"} <= set(shadowed["instead"])
    for name, used in shadowed["instead"].items():
        assert tables[name] == tables[f"{used}.{name}"]
        assert tables[name] != tables[f"{shadowed['format']}.{name}"]
    missing = records.data("tables.shared")["missing"]
    assert missing["osrt"] == ["b"]


def test_log_says_why_an_aspect_does_not_run(run: dict[str, Any]) -> None:
    with logs.recorded() as records:
        cta.compare(**run)
    reasons = records.data("aspects.skipped")["reasons"]
    assert reasons["os_runtime"] == "needs one of the format(s) nsys, cta"
    assert reasons["cpu"] == "needs the format(s) cta"
    selected = records.data("aspects.selected")["selected"]
    assert sorted([*selected, *reasons]) == sorted(plugins.ASPECTS)
    with logs.recorded() as records:
        cta.compare(**run, aspects=["latency"])
    reasons = records.data("aspects.skipped")["reasons"]
    assert set(reasons.values()) == {"not requested"}


def test_log_names_the_table_an_aspect_lacks() -> None:
    with logs.recorded() as records:
        engine.select_aspects(
            {"cta"}, None, group_formats=[{"cta"}], shared_tables={"kernels"}
        )
    reasons = records.data("aspects.skipped")["reasons"]
    assert reasons["latency"] == "needs the table(s) steps"


def test_each_aspect_has_a_duration_and_its_own_records(
    run: dict[str, Any],
) -> None:
    cta.compare(**run)
    with logs.recorded() as records:
        report = cta.compare(**run)
    done = [r["data"] for r in records.of("aspect.run")]
    assert set(report.aspects) <= {data["aspect"] for data in done}
    assert all(data["dur_ms"] > 0 for data in done)
    assert all(r["data"]["aspect"] for r in records.of("table.read"))
    (whole,) = records.of("analysis.run")
    assert {r["parent"] for r in records.of("aspect.run")} == {whole["span"]}


@pytest.mark.parametrize(
    ("aspects", "level"), [(None, "info"), (["network"], "warning")]
)
def test_aspect_without_a_result_is_logged(
    run: dict[str, Any], aspects: list[str] | None, level: str
) -> None:
    with logs.recorded() as records:
        report = cta.compare(**run, aspects=aspects)
    assert "network" not in report.aspects
    (record,) = records.of("aspect.empty")
    assert (record["data"], record["level"]) == ({"aspect": "network"}, level)


def test_log_says_what_became_of_the_gates(run: dict[str, Any]) -> None:
    gates = {"mean_step_ms": 5.0, "typo_ms": 5.0}
    with logs.recorded() as records:
        report = cta.compare(**run, gates=gates, allow_missing_gates=True)
    assert [v.metric for v in report.violations] == ["mean_step_ms"]
    (done,) = records.of("gates.done")
    assert done["msg"] == "1 of 2 gate(s) failed"
    assert done["data"] == {"failed": ["mean_step_ms"]}
    assert records.data("gates.missing") == {"metrics": ["typo_ms"]}


def test_gates_of_a_single_group_are_a_warning(run: dict[str, Any]) -> None:
    group = cta.resolve_trial_group(run["baseline"])
    config = cta.AnalysisConfig(
        cache_dir=run["cache_dir"], gates={"mean_step_ms": 5}
    )
    with logs.recorded() as records:
        engine.run_comparison((group,), config)
    assert len(records.of("gates.not_evaluated")) == 1


def test_wrong_number_of_labels_is_a_warning(run: dict[str, Any]) -> None:
    with logs.recorded() as records:
        cta.compare(**run, labels=["only one"])
    assert records.data("groups.label_count") == {"labels": 1, "inputs": 2}


def test_run_names_the_plugins_from_other_packages(
    run: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    for registry in (plugins.ADAPTERS, plugins.ASPECTS):
        monkeypatch.setattr(registry, "third_party", dict)
    with logs.recorded() as records:
        cta.compare(**run)
    assert not records.of("run.plugins")
    monkeypatch.setattr(
        plugins.ASPECTS, "third_party", lambda: {"mine": "my_package.aspect"}
    )
    with logs.recorded() as records:
        cta.compare(**run)
    assert records.data("run.plugins") == {
        "adapters": {},
        "aspects": {"mine": "my_package.aspect"},
    }


def test_report_is_the_same_with_and_without_a_log(
    run: dict[str, Any],
) -> None:
    plain = cta.compare(**run)
    with logs.recorded():
        logged = cta.compare(**run)
    assert list(plain.aspects) == list(logged.aspects)
    for name, result in plain.aspects.items():
        frames = (result.summary, logged.aspects[name].summary)
        assert pl.DataFrame.equals(*frames)


@pytest.mark.parametrize("is_logged", [True, False])
@pytest.mark.parametrize("details", [None, pl.DataFrame({"x": [1]})])
def test_log_survives_a_plugin_with_unusual_types(
    run: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    details: Any,
    is_logged: bool,
) -> None:
    aspect = plugins.ASPECTS["latency"]
    result = cta.compare(**run).aspects["latency"]
    unusual = dataclasses.replace(result, details=details)
    monkeypatch.setattr(aspect, "run", lambda *args: unusual)
    monkeypatch.setattr(type(aspect), "__module__", None)
    monkeypatch.setattr(plugins.ASPECTS["cpu"], "required_formats", ("cta", 7))
    group = cta.resolve_trial_group(run["baseline"])
    config = cta.AnalysisConfig(cache_dir=run["cache_dir"])
    with logs.recorded() if is_logged else contextlib.nullcontext():
        report = engine.run_comparison((group,), config)
    assert report.aspects["latency"] is unusual
