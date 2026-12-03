"""La simulation conserve les connexions, sans aucun appel à un service métier."""

import json
from unittest.mock import Mock

import pytest

from infra.aws.presentation_replay import compile_replay, validate_replay, deploy


def execution():
    return {'status': 'SUCCEEDED', 'executionArn': 'arn:aws:states:r:a:execution:retail-csv-inference:real',
            'output': json.dumps({'forecast_key': 'forecast/runs/real/forecast.parquet'})}


def test_graph_names_connections_and_recorded_data_preserved():
    graph = {'StartAt': 'PrepareInput', 'States': {
        'PrepareInput': {'Type': 'Task', 'Resource': 'real-service', 'Next': 'ChooseIngestion'},
        'ChooseIngestion': {'Type': 'Choice', 'Choices': [
            {'Variable': '$.streaming', 'BooleanEquals': True, 'Next': 'KafkaFirehoseDelivery'}],
            'Default': 'InvalidInput'},
        'KafkaFirehoseDelivery': {'Type': 'Task', 'Resource': 'real-service', 'End': True},
        'InvalidInput': {'Type': 'Fail'}}}
    events = [{'id': 1, 'type': 'TaskStateExited', 'stateExitedEventDetails': {
        'name': 'PrepareInput', 'output': '{"streaming":true}'}}]
    result = compile_replay(graph, events, execution())
    assert set(result['States']) == set(graph['States'])
    assert result['States']['ChooseIngestion']['Choices'] == graph['States']['ChooseIngestion']['Choices']
    assert result['States']['PrepareInput']['Result']['streaming'] is True
    final = result['States']['KafkaFirehoseDelivery']['Result']
    assert final['presentation_replay'] is True
    assert final['recorded_output']['forecast_key'].startswith('forecast/runs/real/')
    assert not any(s.get('Resource') for s in result['States'].values())


def test_failed_or_truncated_execution_not_usable():
    with pytest.raises(ValueError, match='SUCCEEDED'):
        compile_replay({}, [], {**execution(), 'status': 'FAILED'})
    with pytest.raises(ValueError, match='tronquée'):
        compile_replay({}, [{'type': 'TaskStateExited', 'stateExitedEventDetails': {
            'name': 'x', 'output': '{}', 'outputDetails': {'truncated': True}}}], execution())


def test_edited_service_task_cannot_be_deployed(tmp_path):
    from infra.aws.presentation_replay import NOTICE
    with pytest.raises(ValueError, match='sans service'):
        validate_replay({'Comment': NOTICE, 'StartAt': 'Bad', 'States': {
            'Bad': {'Type': 'Task', 'Resource': 'anything', 'End': True}}})
    client = Mock()
    with pytest.raises(FileNotFoundError):
        deploy(client, tmp_path, 'role')
    client.create_state_machine.assert_not_called()
    client.update_state_machine.assert_not_called()
