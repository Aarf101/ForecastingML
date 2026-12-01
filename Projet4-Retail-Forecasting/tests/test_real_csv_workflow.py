"""Connexion CSV réel : isolation, orchestration et calendrier sans simulation."""

import ast
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from infra.aws import workflows
from retail_forecast.config import SETTINGS, Settings
from retail_forecast.train.profiles import REAL_PROFILE, profile_params, target_features


@pytest.mark.parametrize('mode', ['training', 'inference'])
def test_csv_workflow_imports_isolated_history_without_streaming(mode):
    graph = workflows.csv_definition(mode, 's3://test/bundle', 's3://test/bootstrap')
    states = graph['States']
    assert graph['StartAt'] == 'CheckSource'
    assert states['CheckSource']['Default'] == 'InvalidSource'
    load = states['ImportCSV']['Parameters']
    assert load['JobName'] == 'retail-load-dataset'
    assert '--LIMIT' not in load['Arguments']
    assert load['Arguments']['--SOURCE.$'] == '$.request.source'
    etl = states['RunETL']['Parameters']['Arguments']
    assert load['Arguments']['--TARGET.$'] == etl['--HISTORY_SOURCE.$']
    assert etl['--SALES_SOURCE'] == '__NONE__'
    assert f'real/{mode}/' in etl['--TARGET.$']
    assert '$$.Execution.Name' in etl['--TARGET.$']
    lifecycle = states['Lifecycle'] if mode == 'training' else states['PrepareInferenceFeatures']
    env = lifecycle['Parameters']['Environment']
    assert env['CURATED_PREFIX.$'] == etl['--TARGET.$']
    assert env['MODEL_PROFILE'] == REAL_PROFILE
    assert states['RunETL']['Next'] == ('Lifecycle' if mode == 'training' else 'PrepareInferenceFeatures')
    if mode == 'training':
        assert lifecycle['Parameters']['AppSpecification']['ContainerArguments'] == [mode]
    else:
        assert 'daily-delta' in load['Arguments']['--TARGET.$']
        assert etl['--BASE_ACTIVE'] == 'true'
        assert states['PrepareInferenceFeatures']['Next'] == 'BatchInference'
        assert states['PrepareInferenceFeatures']['ResultPath'] is None
        assert states['BatchInference']['End'] is True
    assert states['ImportCSV']['ResultPath'] is None


def test_real_profile_uses_median_without_synthetic_holidays():
    dates = pd.to_datetime(['2026-01-01', '2026-01-02'])
    frame = pd.DataFrame({'target_date': dates, 'target_is_holiday': [1, 0]})
    result = target_features(frame, REAL_PROFILE)
    assert 'target_is_holiday' not in result
    assert 'target_is_weekend' in result
    assert profile_params(REAL_PROFILE)['alpha'] == .5
    assert 'target_is_holiday' in frame


def test_csv_runtime_settings_are_loaded_explicitly():
    settings = Settings.load({'CURATED_PREFIX': 'real/training/run/curated/sales/',
                              'MODEL_PROFILE': REAL_PROFILE})
    assert settings.curated_prefix.startswith('real/')
    assert settings.model_profile == REAL_PROFILE


def test_training_lifecycle_carries_real_snapshot_into_publication(monkeypatch):
    from infra.sagemaker import launch, lifecycle, recovery, register
    sm = Mock()
    monkeypatch.setattr(launch, '_sm_client', lambda: sm)
    monkeypatch.setattr(lifecycle, 's3_client', Mock())
    monkeypatch.setattr(register, 'ensure_group', Mock())
    monkeypatch.setattr(recovery, 'recover_registration', lambda *args: 'new-package')
    previous = {'model_package_arn': 'active-package', 'feature_profile': REAL_PROFILE,
                'curated_prefix': 'real/training/original/curated/sales/'}
    monkeypatch.setattr(lifecycle, 'read_active', lambda *a, **kw: (previous, 'etag'))
    prefix = 'real/training/new-run/curated/sales/'
    monkeypatch.setattr(lifecycle, 'SETTINGS', replace(SETTINGS, curated_prefix=prefix))
    forecast = Mock(return_value={'curated_prefix': prefix})
    monkeypatch.setattr(lifecycle, 'run_forecast', forecast)
    from infra.aws import inference_outputs
    monkeypatch.setattr(inference_outputs, 'finalize_candidate', lambda s3, candidate: candidate)
    publish = Mock()
    monkeypatch.setattr(lifecycle, 'publish', publish)
    lifecycle.run('training', 'evaluated')
    assert forecast.call_args.kwargs['curated_prefix'] == prefix
    assert publish.call_args.args[1]['curated_prefix'] == prefix


def test_daily_inference_reuses_active_snapshot_not_synthetic_history(monkeypatch):
    from infra.sagemaker import launch, lifecycle
    monkeypatch.setattr(launch, '_sm_client', Mock())
    monkeypatch.setattr(lifecycle, 's3_client', Mock())
    prefix = 'real/training/source/curated/sales/'
    monkeypatch.setattr(lifecycle, 'SETTINGS', replace(SETTINGS, curated_prefix='curated/sales/'))
    monkeypatch.setattr(lifecycle, 'read_active', lambda *a, **kw: (
        {'model_package_arn': 'real-package', 'curated_prefix': prefix}, 'etag'))
    prepare, forecast = Mock(), Mock()
    monkeypatch.setattr(lifecycle, 'prepare_inference', prepare)
    monkeypatch.setattr(lifecycle, 'forecast_prepared', forecast)
    lifecycle.run('inference')
    assert prepare.call_args.kwargs['curated_prefix'] == prefix
    assert forecast.call_count == 1


@pytest.mark.parametrize('script,names', [
    ('import_csv.py', ['BUCKET', 'SOURCE', 'JOB_NAME', 'MAPPING', 'TARGET']),
    ('etl_spark.py', ['JOB_NAME', 'BUCKET', 'TARGET', 'HISTORY_SOURCE', 'SALES_SOURCE']),
])
def test_glue_resolves_optional_arguments_independent_of_order(script, names):
    path = Path(__file__).parents[1] / 'infra/glue' / script
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name == 'resolve_args']
    resolver = Mock(return_value={})
    namespace = {'getResolvedOptions': resolver}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    argv = ['script.py', '--BUCKET', 'test', '--JOB_NAME', 'job', '--TARGET=s3://test/real/',
            '--LIMIT', '0', '--SOURCE', 's3://test/uploads/sales.csv', '--MAPPING', '',
            '--HISTORY_SOURCE', 's3://test/real/history/', '--SALES_SOURCE', '']
    namespace['resolve_args'](argv)
    assert set(resolver.call_args.args[1]) == set(names)


def test_real_inference_rejects_synthetic_active_model(monkeypatch):
    from infra.sagemaker import launch, lifecycle
    monkeypatch.setattr(launch, '_sm_client', Mock())
    monkeypatch.setattr(lifecycle, 's3_client', Mock())
    monkeypatch.setattr(lifecycle, 'SETTINGS', replace(SETTINGS, model_profile=REAL_PROFILE))
    monkeypatch.setattr(lifecycle, 'read_active', lambda *a, **kw: (
        {'model_package_arn': 'old', 'feature_profile': 'median_calendar_v1'}, 'etag'))
    forecast = Mock()
    monkeypatch.setattr(lifecycle, 'run_forecast', forecast)
    with pytest.raises(ValueError, match='entraîner'):
        lifecycle.run('inference')
    forecast.assert_not_called()


def test_dashboard_creation_uses_role_and_startup_without_credentials(monkeypatch):
    import botocore.session
    from botocore.exceptions import ClientError
    from botocore.validate import validate_parameters
    from types import SimpleNamespace
    from infra.aws import dashboard_host as host
    sm = Mock()
    sm.exceptions = SimpleNamespace(ClientError=ClientError)
    missing = ClientError({'Error': {'Code': 'ValidationException', 'Message': 'Could not find notebook'}}, 'Describe')
    sm.describe_notebook_instance.side_effect = missing
    sm.describe_notebook_instance_lifecycle_config.return_value = {}
    session = Mock()
    session.client.return_value = sm
    monkeypatch.setattr(host.boto3, 'Session', lambda **kwargs: session)
    monkeypatch.setattr(host, 'SETTINGS', replace(SETTINGS, role_arn='arn:aws:iam::123456789012:role/LabRole'))
    monkeypatch.setattr(host, 's3_client', Mock())
    monkeypatch.setattr(host, 'bundle', lambda: b'code')
    host.deploy('retail-forecast-nb', create=True)
    request = sm.create_notebook_instance.call_args.kwargs
    schema = botocore.session.get_session().get_service_model('sagemaker').operation_model('CreateNotebookInstance').input_shape
    validate_parameters(request, schema)
    assert request['RoleArn'].endswith(':role/LabRole')
    assert request['LifecycleConfigName'] == 'retail-dashboard-start'
    sm.start_notebook_instance.assert_not_called()


def test_athena_history_uses_real_snapshot_and_fractional_quantities():
    from infra.athena.setup import active_history_ddl
    statements, updates = active_history_ddl({'curated_prefix': 'real/training/one/curated/sales/'})
    sql = '\n'.join(statements + updates)
    assert 'real/training/one/curated/sales/' in sql
    assert 'units FLOAT' in sql
    assert 'SET LOCATION' in sql


def test_batch_default_history_follows_active_real_dataset(monkeypatch):
    import io
    from infra.sagemaker import batch_transform as batch, lifecycle
    prefix = 'real/training/one/curated/sales/'
    monkeypatch.setattr(batch, 'SETTINGS', replace(SETTINGS, curated_prefix='curated/sales/'))
    monkeypatch.setattr(lifecycle, 'read_active', lambda *a, **kw: ({'curated_prefix': prefix}, 'etag'))
    client = Mock()
    client.get_paginator.return_value.paginate.return_value = [{'Contents': [{'Key': prefix + 'part.parquet', 'Size': 1024}]}]
    buffer = io.BytesIO()
    pd.DataFrame({'units': [1.25]}).to_parquet(buffer)
    client.get_object.return_value = {'Body': io.BytesIO(buffer.getvalue())}
    assert batch.read_curated(client).units.tolist() == [1.25]
    assert client.get_paginator.return_value.paginate.call_args.kwargs['Prefix'] == prefix




@pytest.mark.parametrize("with_streaming", [False, True, "reuse"])
def test_workflow_deployment_includes_csv_importer_and_both_csv_machines(monkeypatch, with_streaming):
    from types import SimpleNamespace
    from infra.aws import glue_jobs
    import boto3
    sfn = Mock()
    sfn.describe_state_machine.return_value = {}
    events = Mock()
    events.put_targets.return_value = {'FailedEntryCount': 0}
    events.list_targets_by_rule.return_value = {'Targets': []}
    events.remove_targets.return_value = {'FailedEntryCount': 0}
    clients = {'stepfunctions': sfn, 'events': events, 'sts': Mock(), 'glue': Mock()}
    clients['sts'].get_caller_identity.return_value = {'Account': '123456789012'}
    monkeypatch.setattr(boto3, 'client', lambda name, **kw: clients[name])
    monkeypatch.setattr(glue_jobs, 'deploy_glue_job', Mock())
    loader = Mock()
    monkeypatch.setattr(glue_jobs, 'deploy_loader_job', loader)
    monkeypatch.setattr(workflows, 'SETTINGS', replace(SETTINGS, bucket='test',
                        role_arn='arn:aws:iam::123456789012:role/LabRole', s3_endpoint_url=''))
    monkeypatch.setattr(workflows, 's3_client', Mock())
    monkeypatch.setattr(workflows, 'bundle', lambda: b'runtime')
    from infra.aws import ec2_kafka
    provision = Mock(return_value={"instance_id": "i-streaming"})
    bootstrap = Mock()
    monkeypatch.setattr(ec2_kafka, "up", provision)
    monkeypatch.setattr(ec2_kafka, "bootstrap", bootstrap)
    monkeypatch.setattr(ec2_kafka, "wait_kafka", Mock())
    ec2 = Mock()
    ec2.describe_instances.return_value = {"Reservations": [{"Instances": [{
        "State": {"Name": "stopped"}, "Tags": [{"Key": "Name", "Value": "retail-kafka"}]}]}]}
    monkeypatch.setattr(ec2_kafka, "_ec2", lambda: ec2)
    workflows.deploy(with_streaming=with_streaming is True,
                     streaming_instance_id="i-streaming" if with_streaming == "reuse" else None)
    assert provision.call_count == int(with_streaming is True)
    assert bootstrap.call_count == int(with_streaming is True)
    ec2.start_instances.assert_not_called()
    loader.assert_called_once()
    arns = [call.kwargs['stateMachineArn'] for call in sfn.update_state_machine.call_args_list]
    assert len(arns) == 4
    assert any(arn.endswith(':retail-csv-training') for arn in arns)
    assert any(arn.endswith(':retail-csv-inference') for arn in arns)
    assert all(call.kwargs['State'] == 'DISABLED' for call in events.put_rule.call_args_list)


def test_dashboard_never_substitutes_local_history_for_failed_real_snapshot():
    from types import SimpleNamespace
    from unittest.mock import Mock
    path = Path(__file__).parents[1] / 'dashboards/streamlit/app.py'
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'load_history']
    nodes[0].decorator_list = []
    class Stopped(Exception):
        pass
    client = Mock()
    client.get_paginator.side_effect = ConnectionError('offline')
    ui = Mock()
    ui.stop.side_effect = Stopped
    namespace = {'pd': pd, 'ROOT': path.parent, 'BUCKET': 'test', 'st': ui,
                 '_s3': lambda: client, 'SETTINGS': replace(SETTINGS, s3_endpoint_url='')}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    with pytest.raises(Stopped):
        namespace['load_history']('real/training/one/curated/sales/')
    ui.warning.assert_not_called()
    ui.error.assert_called_once()
