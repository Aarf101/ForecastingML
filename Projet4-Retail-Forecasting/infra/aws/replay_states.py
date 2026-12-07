"""États internes du replay : SSM direct, sans conteneur Processing pilote."""

import shlex

from retail_forecast.config import SETTINGS

# Noms affichés dans la console pour la finalisation exécutée sur l'hôte EC2.
FINALIZE_NAMES = {
    'InspectKafka': 'FinalizeInspectHost', 'PrepareReplayScript': 'FinalizePrepareScript',
    'PrepareReplayRequest': 'FinalizePrepareRequest', 'KafkaPower': 'FinalizeHostPower',
    'StartKafka': 'FinalizeStartHost', 'WaitKafkaStart': 'FinalizeWaitHostStart',
    'SendReplay': 'FinalizeSendCommand', 'WaitReplay': 'FinalizeWaitCommand',
    'ReadReplay': 'FinalizeReadCommand', 'ReplayStatus': 'FinalizeCommandStatus',
    'CancelReplay': 'FinalizeCancelCommand', 'RestoreInstance': 'FinalizeRestoreHost',
    'RestoreFailedInstance': 'FinalizeRestoreFailedHost', 'StopKafka': 'FinalizeStopHost',
    'StopFailedKafka': 'FinalizeStopFailedHost', 'ReplayDelivered': 'ForecastFinalized',
    'ReplayFailed': 'FinalizationFailed',
}


def replay_branch(instance_id, bundle_uri, history, sales, *, single_day=False, finalize_request=None):
    """Démarre uniquement une EC2 arrêtée et restaure son état après le replay."""
    download = (
        "import boto3,sys,tarfile; from pathlib import Path; "
        "p=Path(sys.argv[1]); "
        f"boto3.client('s3').download_file({SETTINGS.bucket!r}, "
        f"{bundle_uri.removeprefix('s3://' + SETTINGS.bucket + '/')!r}, str(p/'runtime.tgz')); "
        "tarfile.open(p/'runtime.tgz').extractall(p, filter='data')"
    )
    setup = (
        'set -eu\nruntime_dir=$(mktemp -d /tmp/retail-'
        + ('replay' if finalize_request is None else 'finalize') + '.XXXXXXXX)\n'
        f'python3.11 -c {shlex.quote(download)} "$runtime_dir"\n'
        'cd "$runtime_dir"\n'
    )
    if finalize_request is None:
        setup += ('ready=false\nfor attempt in $(seq 1 60); do\n'
        ' if docker exec kafka kafka-topics --bootstrap-server localhost:9092 --list >/dev/null 2>&1; '
        'then ready=true; break; fi\n sleep 2\ndone\n'
        'test "$ready" = true\n'
        )
    module = ('infra.aws.streaming_replay --worker' if finalize_request is None
              else 'infra.sagemaker.inference_forecast --completed-transform')
    command = (f'env PYTHONPATH=src:. S3_BUCKET={shlex.quote(SETTINGS.bucket)} '
        f'AWS_REGION={shlex.quote(SETTINGS.region)} S3_ENDPOINT_URL= '
        f'SAGEMAKER_ROLE_ARN={shlex.quote(SETTINGS.role_arn)} '
        f'LLM_ENDPOINT={shlex.quote(SETTINGS.llm_endpoint)} '
        f'python3.11 -m {module} --encoded-request {{}}'
        + (' --single-day' if single_day else ''))
    # Les URI peuvent contenir un nom d'exécution choisi par l'utilisateur :
    # transmettre du base64 empêche toute interprétation par le shell distant.
    def literal(value):
        return "'" + value.replace('\\', '\\\\').replace("'", "\\'") + "'"
    commands = 'States.Array($.script, States.Format(' + literal(command) + ', States.Base64Encode(States.JsonToString($.replay_request))))'
    catch = [{'ErrorEquals': ['States.ALL'], 'ResultPath': '$.replay_error', 'Next': 'RestoreFailedInstance'}]
    original = '$.instance.Reservations[0].Instances[0].State.Name'
    states = {
        'InspectKafka': {'Type': 'Task', 'Resource': 'arn:aws:states:::aws-sdk:ec2:describeInstances',
            'Parameters': {'InstanceIds': [instance_id], 'Filters': [{'Name': 'tag:Name', 'Values': ['retail-kafka']}]},
            'ResultPath': '$.instance', 'Next': 'PrepareReplayScript'},
        'PrepareReplayScript': {'Type': 'Pass', 'Result': setup, 'ResultPath': '$.script', 'Next': 'PrepareReplayRequest'},
        'PrepareReplayRequest': {'Type': 'Pass', 'Parameters': finalize_request if finalize_request is not None else {'history.$': history, 'output.$': sales},
            'ResultPath': '$.replay_request', 'Next': 'KafkaPower'},
        'KafkaPower': {'Type': 'Choice', 'Choices': [
            {'Variable': original, 'StringEquals': 'running', 'Next': 'SendReplay'},
            {'Variable': original, 'StringEquals': 'stopped', 'Next': 'StartKafka'}], 'Default': 'ReplayFailed'},
        'StartKafka': {'Type': 'Task', 'Resource': 'arn:aws:states:::aws-sdk:ec2:startInstances',
            'Parameters': {'InstanceIds': [instance_id]}, 'ResultPath': None,
            'Catch': catch, 'Next': 'WaitKafkaStart'},
        'WaitKafkaStart': {'Type': 'Wait', 'Seconds': 30, 'Next': 'SendReplay'},
        'SendReplay': {'Type': 'Task', 'Resource': 'arn:aws:states:::aws-sdk:ssm:sendCommand',
            'Parameters': {'InstanceIds': [instance_id], 'DocumentName': 'AWS-RunShellScript',
                'TimeoutSeconds': 300, 'Parameters': {'commands.$': commands, 'executionTimeout': ['1100']},
                'CloudWatchOutputConfig': {'CloudWatchOutputEnabled': True}},
            'Retry': [{'ErrorEquals': ['Ssm.InvalidInstanceId', 'Ssm.InvalidInstanceIdException'],
                'IntervalSeconds': 10, 'BackoffRate': 1, 'MaxAttempts': 24}],
            'Catch': catch, 'ResultSelector': {'id.$': '$.Command.CommandId'},
            'ResultPath': '$.command', 'Next': 'WaitReplay'},
        'WaitReplay': {'Type': 'Wait', 'Seconds': 5, 'Next': 'ReadReplay'},
        'ReadReplay': {'Type': 'Task', 'Resource': 'arn:aws:states:::aws-sdk:ssm:getCommandInvocation',
            'Parameters': {'CommandId.$': '$.command.id', 'InstanceId': instance_id},
            'Retry': [{'ErrorEquals': ['Ssm.InvocationDoesNotExist', 'Ssm.InvocationDoesNotExistException'],
                'IntervalSeconds': 2, 'MaxAttempts': 10}],
            'Catch': [{'ErrorEquals': ['States.ALL'], 'ResultPath': '$.replay_error', 'Next': 'CancelReplay'}],
            'ResultSelector': {'status.$': '$.Status'}, 'ResultPath': '$.invocation', 'Next': 'ReplayStatus'},
        'ReplayStatus': {'Type': 'Choice', 'Choices': [
            {'Variable': '$.invocation.status', 'StringEquals': 'Success', 'Next': 'RestoreInstance'},
            *[{'Variable': '$.invocation.status', 'StringEquals': status, 'Next': 'WaitReplay'}
              for status in ['Pending', 'InProgress', 'Delayed', 'Cancelling']]],
            'Default': 'RestoreFailedInstance'},
        'CancelReplay': {'Type': 'Task', 'Resource': 'arn:aws:states:::aws-sdk:ssm:cancelCommand',
            'Parameters': {'CommandId.$': '$.command.id', 'InstanceIds': [instance_id]},
            'ResultPath': None, 'Catch': catch, 'Next': 'RestoreFailedInstance'},
        'RestoreInstance': {'Type': 'Choice', 'Choices': [
            {'Variable': original, 'StringEquals': 'stopped', 'Next': 'StopKafka'}], 'Default': 'ReplayDelivered'},
        'RestoreFailedInstance': {'Type': 'Choice', 'Choices': [
            {'Variable': original, 'StringEquals': 'stopped', 'Next': 'StopFailedKafka'}], 'Default': 'ReplayFailed'},
        'StopKafka': {'Type': 'Task', 'Resource': 'arn:aws:states:::aws-sdk:ec2:stopInstances',
            'Parameters': {'InstanceIds': [instance_id]}, 'ResultPath': None, 'Next': 'ReplayDelivered'},
        'StopFailedKafka': {'Type': 'Task', 'Resource': 'arn:aws:states:::aws-sdk:ec2:stopInstances',
            'Parameters': {'InstanceIds': [instance_id]}, 'ResultPath': None, 'Next': 'ReplayFailed'},
        'ReplayDelivered': {'Type': 'Succeed'},
        'ReplayFailed': {'Type': 'Fail', 'Error': 'ReplayFailed',
            'Cause': 'Replay SSM échoué : consulter la commande SSM et ses logs ; aucun passage à Glue.'},
    }
    if finalize_request is not None:
        # Même mécanique SSM, mais des noms de finalisation : le graphe et
        # l'erreur ne doivent pas évoquer un replay Kafka pendant la publication.
        states['ReplayFailed'] = {'Type': 'Fail', 'Error': 'FinalizationFailed',
            'Cause': 'Finalisation SSM échouée (qualité, Athena ou rapport) : '
                     'consulter la commande SSM ; manifeste actif inchangé.'}
        names = {name: FINALIZE_NAMES[name] for name in states}
        def rename_links(value):
            if isinstance(value, dict):
                return {key: names.get(item, item) if key in ('Next', 'Default')
                        else rename_links(item) for key, item in value.items()}
            if isinstance(value, list):
                return [rename_links(item) for item in value]
            return value
        return {'StartAt': names['InspectKafka'],
                'States': {names[name]: rename_links(state) for name, state in states.items()}}
    return {'StartAt': 'InspectKafka', 'States': states}
