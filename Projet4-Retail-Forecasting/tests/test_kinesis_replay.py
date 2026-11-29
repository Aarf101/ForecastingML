"""La reprise Kinesis ne valide jamais un lot partiellement perdu."""

import gzip
import importlib.util
import io
from pathlib import Path
from unittest.mock import Mock, patch

import pytest


@pytest.fixture
def replay(monkeypatch):
    path = Path(__file__).parents[1] / 'infra/lambda/replay_to_kinesis.py'
    spec = importlib.util.spec_from_file_location('replay_under_test', path)
    module = importlib.util.module_from_spec(spec)
    with patch('boto3.client', return_value=Mock()):
        spec.loader.exec_module(module)
    monkeypatch.setattr(module.time, 'sleep', lambda _: None)
    monkeypatch.setenv('BUCKET', 'test')
    monkeypatch.setenv('STREAM_NAME', 'test-stream')
    return module


def response(*failed):
    return {'FailedRecordCount': sum(failed), 'Records': [
        {'ErrorCode': 'ProvisionedThroughputExceededException'} if value
        else {'SequenceNumber': '1', 'ShardId': 'shard'} for value in failed
    ]}


def test_replay_retries_only_failed_records(replay):
    replay._kinesis.put_records.side_effect = [response(False, True), response(True), response(False)]
    assert replay._put_records('stream', [{'store_id': 'ok'}, {'store_id': 'retry'}]) == 2
    calls = replay._kinesis.put_records.call_args_list
    assert [len(call.kwargs['Records']) for call in calls] == [2, 1, 1]
    assert all(call.kwargs['Records'][0]['PartitionKey'] == 'retry' for call in calls[1:])


def test_replay_permanent_failure_does_not_advance_checkpoint(replay, monkeypatch):
    monkeypatch.setattr(replay, '_list_chunks', lambda *args: ['chunk.json.gz'])
    monkeypatch.setattr(replay, '_load_state', lambda *args: {'chunk': 0, 'offset': 0})
    save = Mock()
    monkeypatch.setattr(replay, '_save_state', save)
    replay._s3.get_object.return_value = {'Body': io.BytesIO(gzip.compress(b'{"store_id":"S01"}\n'))}
    replay._kinesis.put_records.return_value = response(True)
    with pytest.raises(RuntimeError, match='checkpoint conservé'):
        replay.lambda_handler({})
    save.assert_not_called()
    assert replay._kinesis.put_records.call_count == 4


def test_replay_success_advances_checkpoint(replay, monkeypatch):
    monkeypatch.setattr(replay, '_list_chunks', lambda *args: ['chunk.json.gz'])
    monkeypatch.setattr(replay, '_load_state', lambda *args: {'chunk': 0, 'offset': 0})
    save = Mock()
    monkeypatch.setattr(replay, '_save_state', save)
    replay._s3.get_object.return_value = {'Body': io.BytesIO(gzip.compress(b'{"store_id":"S01"}\n'))}
    replay._kinesis.put_records.return_value = response(False)
    result = replay.lambda_handler({})
    assert result['sent'] == 1 and result['finished']
    assert save.call_args.args[-1] == {'chunk': 1, 'offset': 0}
