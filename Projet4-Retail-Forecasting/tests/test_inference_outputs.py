"""Publication complète : qualité, Athena et rapport liés au même candidat."""

import io
import json
from dataclasses import replace
from unittest.mock import Mock

import pandas as pd
import pytest

from infra.aws import inference_outputs as outputs, workflows
from retail_forecast.config import SETTINGS


@pytest.fixture
def sample():
    frame = pd.DataFrame({"store_id": ["1"] * 16, "item_id": ["A"] * 16,
        "origin_date": pd.Timestamp("2025-01-01"),
        "target_date": pd.date_range("2025-01-02", periods=16),
        "horizon": list(range(1, 17)), "forecast_units": [1.5] * 16,
        "p10": [1.] * 16, "p90": [2.] * 16, "model_version": ["v9"] * 16})
    candidate = {"run_id": "a" * 32, "active_series": 1, "history_rows": 365,
        "origin_date": "2025-01-01", "forecast_key": "forecast/runs/" + "a" * 32 + "/forecast.parquet",
        "curated_prefix": "real/training/run/curated/sales/", "metrics": {"test_wape": .15}}
    return frame, candidate


@pytest.mark.parametrize("problem", ["missing_horizon", "duplicate", "nan", "negative", "date", "quantile", "model"])
def test_quality_blocks_invalid_forecast(sample, problem):
    frame, candidate = sample
    if problem == "missing_horizon": frame.loc[0, "horizon"] = 2
    if problem == "duplicate": frame.iloc[0] = frame.iloc[1]
    if problem == "nan": frame.loc[0, "forecast_units"] = float("nan")
    if problem == "negative": frame.loc[0, "forecast_units"] = -1
    if problem == "date": frame.loc[0, "target_date"] += pd.Timedelta(days=1)
    if problem == "quantile": frame.loc[0, "p10"] = 3
    if problem == "model": frame.loc[0, "model_version"] = "v10"
    with pytest.raises(ValueError): outputs.quality_report(frame, candidate)


def test_quality_labels_metrics_as_historical_not_future_accuracy(sample):
    frame, candidate = sample
    report = outputs.quality_report(frame, candidate)
    assert report["status"] == "PASSED"
    assert report["training_holdout_metrics"] == {"test_wape": .15}
    assert report["rows"] == 16 and report["horizons"] == list(range(1, 17))


@pytest.mark.parametrize("ai_report", [False, True])
def test_finalization_binds_all_artifacts_to_candidate(sample, monkeypatch, ai_report):
    from infra.athena import setup as athena
    from retail_forecast.agent import brief
    frame, candidate = sample
    buffer = io.BytesIO(); frame.to_parquet(buffer)
    s3 = Mock()
    s3.get_object.return_value = {"Body": io.BytesIO(buffer.getvalue())}
    # Corpus documentaire vide : le rapport s'appuie alors sur les seuls outils.
    s3.get_paginator.return_value.paginate.return_value = [{}]
    monkeypatch.setattr(outputs, "SETTINGS", replace(SETTINGS, generate_ai_report=ai_report))
    monkeypatch.setattr(athena, "_athena", Mock())
    refresh = Mock(return_value={"query_ids": ["own-query"], "results": {}})
    monkeypatch.setattr(athena, "refresh_snapshot", refresh)
    def generate(frame, provider):
        assert frame.attrs["brief_metrics"] == candidate["metrics"]
        assert provider == "sagemaker"
        return "rapport"
    generate = Mock(side_effect=generate)
    monkeypatch.setattr(brief, "generate_brief", generate)
    result = outputs.finalize_candidate(s3, candidate)
    assert result["quality_key"].startswith("quality/runs/" + candidate["run_id"])
    assert result["kpi_key"].startswith("reports/runs/" + candidate["run_id"])
    assert result["ai_report"]["status"] == ("GENERATED" if ai_report else "DISABLED")
    assert generate.call_count == int(ai_report)
    assert "quality_key" not in candidate
    assert all(c.kwargs["Key"] != "deployment/active.json" for c in s3.put_object.call_args_list)


def test_failed_finalization_cannot_publish_active_manifest(monkeypatch):
    from infra.sagemaker import launch, lifecycle
    monkeypatch.setattr(launch, "_sm_client", Mock())
    monkeypatch.setattr(lifecycle, "s3_client", Mock())
    monkeypatch.setattr(lifecycle, "SETTINGS", replace(SETTINGS, model_profile="legacy_l2"))
    monkeypatch.setattr(lifecycle, "read_active", lambda *a, **kw: ({"model_package_arn": "old"}, "etag"))
    monkeypatch.setattr(lifecycle, "prepare_inference", Mock())
    monkeypatch.setattr(lifecycle, "forecast_prepared", Mock(side_effect=RuntimeError("Athena failed")))
    publish = Mock(); monkeypatch.setattr(lifecycle, "publish", publish)
    with pytest.raises(RuntimeError, match="Athena failed"): lifecycle.run("inference")
    publish.assert_not_called()


def test_athena_queries_use_candidate_not_active_manifest(sample, monkeypatch):
    from infra.athena import setup as athena
    _, candidate = sample
    queries = []
    def query(client, sql, label, **kwargs):
        queries.append(sql)
        kwargs["query_ids"].append(label)
        return [("header",), ("value",)]
    monkeypatch.setattr(athena, "run_query", query)
    result = athena.refresh_snapshot(Mock(), candidate)
    assert len(queries) == 5
    # Les deux branches KPI s'exécutent en parallèle : l'ordre n'est pas garanti.
    assert any(candidate["curated_prefix"] in sql and "units FLOAT" in sql for sql in queries)
    assert any("/forecast/runs/" + candidate["run_id"] + "/" in sql for sql in queries)
    assert all("forecast_active" not in sql and "active_manifest" not in sql for sql in queries)
    assert len(result["query_ids"]) == 5


def test_daily_schedule_targets_real_workflow_and_stays_disabled(monkeypatch):
    monkeypatch.setattr(workflows, "SETTINGS", replace(SETTINGS, bucket="test"))
    events = Mock(); events.put_targets.return_value = {"FailedEntryCount": 0}
    workflows.configure_daily_inference(events, "123", "s3://test/uploads/train.csv",
                                       "family=item_id", streaming=True)
    assert events.put_rule.call_args.kwargs["State"] == "DISABLED"
    target = events.put_targets.call_args.kwargs["Targets"][0]
    assert target["Arn"].endswith(":retail-csv-inference")
    payload = json.loads(target["Input"])
    assert payload["streaming"] is True and payload["source"] == "s3://test/uploads/train.csv"
    assert payload["mapping"] == "family=item_id" and payload["ai_report"] is False


def test_runtime_limits_have_headroom_for_full_catalog():
    from infra.sagemaker.launch import MAX_RUNTIME
    assert MAX_RUNTIME == SETTINGS.training_max_runtime_seconds
    assert 3600 < MAX_RUNTIME < SETTINGS.pipeline_timeout_seconds < SETTINGS.lifecycle_max_runtime_seconds
    task = workflows.definition("training", "s3://b/code", "s3://b/script")["States"]["Lifecycle"]
    assert task["TimeoutSeconds"] > task["Parameters"]["StoppingCondition"]["MaxRuntimeInSeconds"]


@pytest.mark.parametrize("state,fail", [("stopped", False), ("running", False), ("stopped", True)])
def test_replay_only_stops_ec2_it_started(monkeypatch, state, fail):
    from infra.aws import ec2_kafka, streaming_replay
    ec2 = Mock()
    ec2.describe_instances.return_value = {"Reservations": [{"Instances": [{
        "State": {"Name": state}, "Tags": [{"Key": "Name", "Value": "retail-kafka"}]}]}]}
    monkeypatch.setattr(ec2_kafka, "_ec2", lambda: ec2)
    monkeypatch.setattr(ec2_kafka, "wait_ssm", Mock())
    monkeypatch.setattr(ec2_kafka, "wait_kafka", Mock())
    execute = Mock(side_effect=RuntimeError("replay failed")) if fail else Mock(return_value="done")
    monkeypatch.setattr(ec2_kafka, "run_script", execute)
    if fail:
        with pytest.raises(RuntimeError, match="replay failed"):
            streaming_replay.coordinate("i-test", "s3://test/real/history/", "real/run/raw/sales/")
    else:
        streaming_replay.coordinate("i-test", "s3://test/real/history/", "real/run/raw/sales/")
    assert ec2.start_instances.call_count == int(state == "stopped")
    assert ec2.stop_instances.call_count == int(state == "stopped")
