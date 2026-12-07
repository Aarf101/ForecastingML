"""Découpage parent/enfants des parcours CSV : noms lisibles et reprises bornées."""

import json

import pytest

from infra.aws import workflows
from infra.aws.workflow_layout import TRANSIENT_ERRORS, compact_csv

PARENT = "arn:aws:states:us-east-1:123456789012:stateMachine:retail-csv-{}"


def _layout(mode, instance="i-test"):
    graph = workflows.csv_definition(mode, "s3://test-bucket/code/r.tar.gz",
                                     "s3://test-bucket/code/b.py", instance)
    return compact_csv(graph, PARENT.format(mode))


def _tasks(graph):
    for state in graph["States"].values():
        if state["Type"] == "Parallel":
            for branch in state["Branches"]:
                yield from _tasks(branch)
        if state["Type"] == "Task":
            yield state


@pytest.mark.parametrize("mode,children", [
    ("training", {"input", "kafka-firehose", "training-publication"}),
    ("inference", {"input", "kafka-firehose", "finalization"}),
])
def test_parent_delegates_to_named_children(mode, children):
    _, created = _layout(mode)
    assert {arn.split(f"retail-csv-{mode}-", 1)[1] for arn in created} == children


def test_finalization_child_is_not_labelled_as_a_kafka_replay():
    _, created = _layout("inference")
    finalization = created[PARENT.format("inference") + "-finalization"]
    names = set(finalization["States"]) - {"ReceiveInput"}
    assert all(name.startswith("Finalize") or name in {"ForecastFinalized", "FinalizationFailed"}
               for name in names)
    assert not any("Replay" in name or "Kafka" in name for name in names)
    assert finalization["States"]["FinalizationFailed"]["Error"] == "FinalizationFailed"
    body = json.dumps(finalization)
    assert "inference_forecast --completed-transform" in body
    assert "/tmp/retail-finalize." in body and "/tmp/retail-replay." not in body


@pytest.mark.parametrize("mode", ["training", "inference"])
@pytest.mark.parametrize("instance", [None, "i-test"])
def test_service_tasks_retry_only_transient_api_errors(mode, instance):
    parent, created = _layout(mode, instance)
    for graph in [parent, *created.values()]:
        for task in _tasks(graph):
            service = task["Resource"].split(":::")[-1].split(":")[0]
            if service not in TRANSIENT_ERRORS:
                continue
            errors = [e for retry in task["Retry"] for e in retry["ErrorEquals"]]
            # Un job démarré puis en échec (States.TaskFailed) n'est jamais relancé.
            assert "States.TaskFailed" not in errors and "States.ALL" not in errors
            assert all(retry["MaxAttempts"] <= 3 for retry in task["Retry"])
