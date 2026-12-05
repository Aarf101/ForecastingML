"""Le replay réel doit traverser Kafka/Firehose et attendre S3 avant l'ETL."""

import gzip
import io
import json
from dataclasses import replace
from unittest.mock import Mock

import pandas as pd
import pytest

from infra.aws import streaming_replay as replay, workflows
from retail_forecast.config import SETTINGS
from retail_forecast.ingest import producer


@pytest.mark.parametrize("mode", ["training", "inference"])
def test_streaming_graph_waits_for_delivery_before_isolated_glue(mode):
    graph = workflows.csv_definition(mode, "s3://b/code", "s3://b/bootstrap", "i-test")
    states = graph["States"]
    assert states["CheckStreaming"]["Choices"][0]["Next"] == "ImportCSV"
    assert states["CheckStreaming"]["Default"] == "ImportAndETL"
    assert states["ImportCSV"]["Next"] == "ReplayKafka"
    replay = states["ReplayKafka"]
    assert replay["Type"] == "Parallel" and replay["Next"] == "StreamingETL"
    branch = replay["Branches"][0]["States"]
    command = json.dumps(branch["SendReplay"])
    assert "i-test" in command and "infra.aws.streaming_replay --worker" in command
    request = branch["PrepareReplayRequest"]["Parameters"]
    assert f"real/{mode}/" in request["output.$"] and "$$.Execution.Name" in request["output.$"]
    assert request["history.$"] == states["ImportCSV"]["Parameters"]["Arguments"]["--TARGET.$"]
    # Le replay doit réussir (S3 vérifié par le worker) avant toute exécution Glue.
    assert branch["ReplayStatus"]["Choices"][0]["Next"] == "RestoreInstance"
    etl = states["StreamingETL"]["Parameters"]["Arguments"]
    assert "/raw/sales/" in etl["--SALES_SOURCE.$"]
    lifecycle = states["Lifecycle"] if mode == "training" else states["PrepareInferenceFeatures"]
    assert etl["--TARGET.$"] == lifecycle["Parameters"]["Environment"]["CURATED_PREFIX.$"]
    if mode == "training":
        assert etl["--HISTORY_SOURCE.$"] == states["ImportCSV"]["Parameters"]["Arguments"]["--TARGET.$"]
        assert states["StreamingETL"]["Next"] == "Lifecycle"
        assert "--single-day" not in command
    else:
        assert etl["--BASE_ACTIVE"] == "true"
        assert "--HISTORY_SOURCE.$" not in etl
        assert states["StreamingETL"]["Next"] == "PrepareInferenceFeatures"
        assert states["PrepareInferenceFeatures"]["Next"] == "BatchInference"
        assert states["BatchInference"]["Next"] == "FinalizeForecast"
        assert "--single-day" in command
    # Tous les états doivent être atteignables : validation statique ASL.
    pending, reached = [graph["StartAt"]], set()
    while pending:
        name = pending.pop()
        if name in reached:
            continue
        reached.add(name)
        state = states[name]
        pending.extend([state[k] for k in ("Next", "Default") if k in state])
        pending.extend(choice["Next"] for choice in state.get("Choices", []))
    assert reached == set(states)


def test_latest_day_is_selected_across_every_parquet_partition(monkeypatch):
    monkeypatch.setattr(replay, "SETTINGS", replace(SETTINGS, bucket="test"))
    client = Mock()
    client.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": "a.parquet"}, {"Key": "b.parquet"}, {"Key": "_SUCCESS"}]}]
    def read(**kwargs):
        buffer = io.BytesIO()
        day = "2025-01-02" if kwargs["Key"] == "b.parquet" else "2025-01-01"
        pd.DataFrame({"date": [day], "units": [1.375]}).to_parquet(buffer)
        return {"Body": io.BytesIO(buffer.getvalue())}
    client.get_object.side_effect = read
    frame = replay.latest_sales(client, "s3://test/real/training/run/raw/historique/")
    assert frame.date.dt.strftime("%Y-%m-%d").tolist() == ["2025-01-02"]
    assert frame.units.tolist() == [1.375]


def test_delivery_requires_actual_s3_payload_and_tolerates_duplicates(monkeypatch):
    monkeypatch.setattr(replay, "SETTINGS", replace(SETTINGS, bucket="test"))
    record = {"date": "2025-01-01", "store_id": "1", "item_id": "x", "units": 1.375}
    client = Mock()
    client.get_paginator.return_value.paginate.return_value = [{"Contents": [{"Key": "isolated/one", "Size": 50}]}]
    line = json.dumps(record).encode() + b"\n"
    client.get_object.return_value = {"Body": io.BytesIO(gzip.compress(line + line))}
    proof = replay.wait_delivery(client, "isolated/", {replay.signature(record)}, timeout=0)
    assert proof == {"events": 1, "objects": ["isolated/one"]}


def test_firehose_ack_without_s3_delivery_is_not_success():
    client = Mock()
    client.get_paginator.return_value.paginate.return_value = [{}]
    with pytest.raises(TimeoutError, match="0/1"):
        replay.wait_delivery(client, "isolated/", {"expected"}, timeout=0)


def test_delivery_rejects_foreign_events():
    client = Mock()
    client.get_paginator.return_value.paginate.return_value = [{"Contents": [{"Key": "x", "Size": 10}]}]
    client.get_object.return_value = {"Body": io.BytesIO(b'{"units":999}\n')}
    with pytest.raises(ValueError, match="étrangers"):
        replay.wait_delivery(client, "isolated/", {"expected"}, timeout=0)


def test_producer_keeps_real_fractional_sales():
    assert producer.record_from_row({"units": 1.375})["units"] == 1.375


def test_ssm_driver_cancels_its_command_on_poll_failure(monkeypatch):
    from infra.aws import ec2_kafka
    client = Mock()
    client.send_command.return_value = {"Command": {"CommandId": "owned"}}
    monkeypatch.setattr(ec2_kafka, "_ssm_client", lambda: client)
    monkeypatch.setattr(ec2_kafka, "_wait_command", Mock(side_effect=ConnectionError("lost")))
    with pytest.raises(ConnectionError, match="lost"):
        ec2_kafka.run_script("i-test", "echo test")
    client.cancel_command.assert_called_once_with(CommandId="owned", InstanceIds=["i-test"])


def test_worker_preserves_failed_delivery_and_cleans_up(monkeypatch):
    import boto3
    from infra.aws import firehose_direct
    from retail_forecast.ingest import kafka_to_firehose as bridge
    monkeypatch.setattr(replay, "s3_client", Mock())
    monkeypatch.setattr(replay, "latest_sales", lambda *a: pd.DataFrame({"date": pd.to_datetime(["2025-01-01"]), "units": [1.375]}))
    monkeypatch.setattr(boto3, "client", Mock())
    monkeypatch.setattr(firehose_direct, "ensure", Mock())
    cleanup = Mock()
    monkeypatch.setattr(firehose_direct, "down", cleanup)
    monkeypatch.setattr(producer, "produce", Mock())
    consumer = Mock()
    monkeypatch.setattr(bridge, "build_consumer", lambda *a: consumer)
    monkeypatch.setattr(bridge, "run", lambda *a, **kw: Mock(sent=1))
    monkeypatch.setattr(replay, "wait_delivery", Mock(side_effect=TimeoutError("missing S3")))
    monkeypatch.setattr("kafka.admin.KafkaAdminClient", Mock())
    with pytest.raises(TimeoutError, match="missing S3"):
        replay.worker("s3://test/real/training/run/raw/historique/", "real/training/run/raw/sales/")
    cleanup.assert_called_once()
    consumer.close.assert_called_once()
    replay.s3_client.return_value.put_object.assert_not_called()


def test_worker_proof_is_written_only_after_verified_firehose_delivery(monkeypatch):
    import boto3
    from infra.aws import firehose_direct
    from retail_forecast.ingest import kafka_to_firehose as bridge
    client = Mock()
    monkeypatch.setattr(replay, "s3_client", lambda: client)
    frame = pd.DataFrame({"date": pd.to_datetime(["2025-01-01"]), "units": [1.375]})
    monkeypatch.setattr(replay, "latest_sales", lambda *a: frame)
    monkeypatch.setattr(boto3, "client", Mock())
    created = Mock()
    monkeypatch.setattr(firehose_direct, "ensure", created)
    monkeypatch.setattr(firehose_direct, "down", Mock())
    sent = Mock()
    monkeypatch.setattr(producer, "produce", sent)
    monkeypatch.setattr(bridge, "build_consumer", Mock())
    monkeypatch.setattr(bridge, "run", lambda *a, **kw: Mock(sent=1))
    def verify(s3, output, expected):
        client.put_object.assert_not_called()
        assert output == "real/training/run/raw/sales/"
        assert {json.loads(value)["units"] for value in expected} == {1.375}
        return {"events": 1, "objects": [output + "delivered.gz"]}
    monkeypatch.setattr(replay, "wait_delivery", verify)
    monkeypatch.setattr("kafka.admin.KafkaAdminClient", Mock())
    replay.worker("s3://test/real/training/run/raw/historique/", "real/training/run/raw/sales/")
    assert created.call_args.args[1].startswith("retail-replay-")
    assert sent.call_args.args[1] == created.call_args.args[1]
    proof = client.put_object.call_args.kwargs
    assert proof["Key"] == "real/training/run/proof/streaming.json"
    assert json.loads(proof["Body"])["status"] == "DELIVERED"
