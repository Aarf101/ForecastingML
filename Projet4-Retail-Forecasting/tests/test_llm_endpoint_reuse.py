"""Réutilisation du LLM après suppression de l'endpoint sans écraser sa configuration."""

from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError

from infra.sagemaker import llm_endpoint as llm


def existing():
    sm = Mock()
    sm.describe_model.return_value = {'ExecutionRoleArn': llm.SETTINGS.role_arn,
        'PrimaryContainer': {'Image': llm.IMAGE, 'Environment': {
            'HF_MODEL_ID': llm.MODEL_ID, 'HF_TASK': 'text-generation', 'SM_NUM_GPUS': '0'}}}
    sm.describe_endpoint_config.return_value = {'ProductionVariants': [{'ModelName': llm.MODEL_NAME,
        'ServerlessConfig': {'MemorySizeInMB': llm.MEMORY_MB, 'MaxConcurrency': 1}}]}
    sm.describe_endpoint.return_value = {'EndpointConfigName': llm.CONFIG_NAME, 'EndpointStatus': 'InService'}
    return sm


def test_reuse_existing_model_and_config_after_endpoint_deletion():
    sm = existing()
    sm.describe_endpoint.side_effect = ClientError({'Error': {
        'Code': 'ValidationException', 'Message': 'Could not find endpoint'}}, 'DescribeEndpoint')
    llm.create(sm, False)
    sm.create_model.assert_not_called()
    sm.create_endpoint_config.assert_not_called()
    sm.create_endpoint.assert_called_once_with(EndpointName=llm.ENDPOINT_NAME, EndpointConfigName=llm.CONFIG_NAME)


def test_incompatible_model_or_access_denial_not_silently_recreated():
    sm = existing()
    sm.describe_model.return_value['PrimaryContainer']['Environment']['HF_MODEL_ID'] = 'other'
    with pytest.raises(ValueError, match='différent'):
        llm.create(sm, False)
    sm.create_model.assert_not_called()
    sm = existing()
    sm.describe_model.side_effect = ClientError({'Error': {'Code': 'AccessDenied', 'Message': 'denied'}}, 'DescribeModel')
    with pytest.raises(ClientError):
        llm.create(sm, False)
    sm.create_endpoint.assert_not_called()
