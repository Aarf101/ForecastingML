"""Les utilitaires retenus préservent l'authentification et le streaming."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError

from retail_forecast.config import SETTINGS
from retail_forecast.ingest import storage


@pytest.mark.parametrize('code', ['AccessDenied', 'ExpiredToken'])
def test_bucket_creation_does_not_hide_authentication_errors(code):
    client = Mock()
    client.head_bucket.side_effect = ClientError({'Error': {'Code': code}}, 'HeadBucket')
    with pytest.raises(ClientError):
        storage.ensure_bucket(client, 'test', secure=True)
    client.create_bucket.assert_not_called()


@pytest.mark.parametrize('region', ['us-east-1', 'eu-west-1'])
def test_shared_bucket_creation_is_region_aware_and_secure(monkeypatch, region):
    monkeypatch.setattr(storage, 'SETTINGS', replace(SETTINGS, region=region))
    client = Mock()
    client.head_bucket.side_effect = ClientError({'Error': {'Code': '404'}}, 'HeadBucket')
    storage.ensure_bucket(client, 'test', secure=True)
    kwargs = client.create_bucket.call_args.kwargs
    assert kwargs['Bucket'] == 'test'
    assert ('CreateBucketConfiguration' in kwargs) == (region != 'us-east-1')
    client.put_public_access_block.assert_called_once()
    client.put_bucket_encryption.assert_called_once()


def test_kafka_bootstrap_uploads_shared_bundle_before_installation(monkeypatch):
    from infra.aws import ec2_kafka, workflows
    client = Mock()
    monkeypatch.setattr(storage, 's3_client', lambda: client)
    monkeypatch.setattr(workflows, 'bundle', lambda: b'approved-bundle')
    monkeypatch.setattr(ec2_kafka, 'wait_ssm', Mock())
    def execute(*args, **kwargs):
        client.put_object.assert_called_once()
        return 'bootstrap-ok'
    run = Mock(side_effect=execute)
    monkeypatch.setattr(ec2_kafka, 'run_script', run)
    ec2_kafka.bootstrap('i-test', 'test')
    client.put_object.assert_called_once_with(Bucket='test', Key='code/repo.tar.gz', Body=b'approved-bundle')



@pytest.mark.parametrize('code,creates', [('AccessDeniedException', False), ('ValidationException', True)])
def test_registry_group_only_creates_on_missing_resource(code, creates):
    from infra.sagemaker.register import ensure_group
    sm = Mock()
    sm.describe_model_package_group.side_effect = ClientError({'Error': {'Code': code}}, 'DescribeModelPackageGroup')
    if creates:
        ensure_group(sm)
        sm.create_model_package_group.assert_called_once()
    else:
        with pytest.raises(ClientError):
            ensure_group(sm)
        sm.create_model_package_group.assert_not_called()
