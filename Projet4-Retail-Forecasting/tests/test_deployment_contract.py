"""Le déploiement ne confond ni une ancienne version ni une erreur AWS avec un succès."""

import ast
from pathlib import Path
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError

from infra.sagemaker import deploy


@pytest.fixture
def sm(monkeypatch):
    client = Mock()
    monkeypatch.setattr(deploy, '_sm', lambda: client)
    monkeypatch.setattr(deploy, 'approved_model', lambda _: ('s3://test/model', 'image', 8))
    monkeypatch.setattr(deploy, 'ensure_model', Mock())
    client.describe_endpoint_config.return_value = {'ProductionVariants': [{
        'ModelName': deploy.MODEL_NAME,
        'ServerlessConfig': {'MemorySizeInMB': deploy.MEMORY_MB,
                             'MaxConcurrency': deploy.MAX_CONCURRENCY},
    }]}
    client.describe_endpoint.return_value = {
        'EndpointConfigName': deploy.CONFIG_NAME, 'EndpointStatus': 'InService'}
    return client


def test_endpoint_accepts_matching_deployment(sm):
    assert deploy.up() == 0
    sm.create_endpoint.assert_not_called()
    sm.create_endpoint_config.assert_not_called()


@pytest.mark.parametrize('mismatch', ['model', 'serverless', 'extra_variant', 'shadow'])
def test_endpoint_rejects_incompatible_config(sm, mismatch):
    config = sm.describe_endpoint_config.return_value
    if mismatch == 'model':
        config['ProductionVariants'][0]['ModelName'] = 'stale-model'
    elif mismatch == 'serverless':
        config['ProductionVariants'][0]['ServerlessConfig']['MemorySizeInMB'] = 1024
    elif mismatch == 'extra_variant':
        config['ProductionVariants'].append(dict(config['ProductionVariants'][0]))
    else:
        config['ShadowProductionVariants'] = [{'ModelName': 'stale-model'}]
    with pytest.raises(ValueError, match='configuration existante incompatible'):
        deploy.up(wait=False)
    sm.create_endpoint.assert_not_called()


@pytest.mark.parametrize('state', ['Failed', 'Deleting', 'Updating'])
def test_endpoint_rejects_unusable_state(sm, state):
    sm.describe_endpoint.return_value['EndpointStatus'] = state
    with pytest.raises(ValueError, match='indisponible'):
        deploy.up(wait=False)


def test_endpoint_rejects_stale_config(sm):
    sm.describe_endpoint.return_value['EndpointConfigName'] = 'stale-config'
    with pytest.raises(ValueError, match='endpoint existant incompatible'):
        deploy.up()
    sm.get_waiter.assert_not_called()


@pytest.mark.parametrize('operation', ['describe_endpoint_config', 'describe_endpoint'])
@pytest.mark.parametrize('code,message', [
    ('AccessDeniedException', 'denied'),
    ('ValidationException', 'invalid request'),
])
def test_endpoint_does_not_create_after_unrelated_error(sm, operation, code, message):
    error = ClientError({'Error': {'Code': code, 'Message': message}}, operation)
    getattr(sm, operation).side_effect = error
    with pytest.raises(ClientError) as caught:
        deploy.up(wait=False)
    assert caught.value is error
    sm.create_endpoint_config.assert_not_called()
    sm.create_endpoint.assert_not_called()


def test_endpoint_creates_missing_resources(sm):
    missing = ClientError({'Error': {'Code': 'ValidationException',
                                   'Message': 'Could not find resource'}}, 'Describe')
    sm.describe_endpoint_config.side_effect = missing
    sm.describe_endpoint.side_effect = [missing, {
        'EndpointConfigName': deploy.CONFIG_NAME, 'EndpointStatus': 'InService'}]
    assert deploy.up() == 0
    sm.create_endpoint_config.assert_called_once()
    sm.create_endpoint.assert_called_once_with(
        EndpointName=deploy.ENDPOINT, EndpointConfigName=deploy.CONFIG_NAME)


def test_endpoint_revalidates_after_wait(sm):
    sm.describe_endpoint.side_effect = [
        {'EndpointConfigName': deploy.CONFIG_NAME, 'EndpointStatus': 'Creating'},
        {'EndpointConfigName': 'concurrently-changed', 'EndpointStatus': 'InService'},
    ]
    with pytest.raises(ValueError, match='endpoint existant incompatible'):
        deploy.up()


@pytest.mark.parametrize('target', [None, 'curated/isolated/', '/curated/isolated/'])
@pytest.mark.parametrize('inline', [False, True])
def test_glue_optional_target_is_resolved(target, inline):
    """Exécute le parseur du script sans importer Glue ni démarrer Spark."""
    path = Path(__file__).parents[1] / 'infra/glue/etl_spark.py'
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name == 'resolve_args']

    def resolved(argv, names):
        import argparse
        parser = argparse.ArgumentParser()
        for name in names:
            parser.add_argument('--' + name, required=True)
        return vars(parser.parse_args(argv[1:]))

    namespace = {'getResolvedOptions': resolved}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    argv = ['etl.py', '--JOB_NAME', 'job', '--BUCKET', 'test']
    if target is not None:
        argv += ['--TARGET=' + target] if inline else ['--TARGET', target]
    args = namespace['resolve_args'](argv)
    target_assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                             and any(isinstance(t, ast.Name) and t.id == 'target'
                                     for t in node.targets))
    namespace.update(args=args, bucket=args['BUCKET'])
    exec(compile(ast.Module(body=[target_assignment], type_ignores=[]), str(path), 'exec'), namespace)
    assert namespace['target'] == ('s3://test/curated/sales/' if target is None
                                    else 's3://test/curated/isolated/')
