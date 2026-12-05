"""Présentation ASL : regroupe la mécanique dans des sous-workflows synchrones."""

from __future__ import annotations

import copy


def _pin_execution(value):
    """Conserve les clés S3 du parent, même dans une exécution enfant."""
    if isinstance(value, str):
        return value.replace('$$.Execution.Name', '$$.Execution.Input.workflow_execution_name')
    if isinstance(value, list):
        return [_pin_execution(v) for v in value]
    if isinstance(value, dict):
        return {k: _pin_execution(v) for k, v in value.items()}
    return value


# Erreurs passagères des API (quota, limitation, panne brève) : un job qui
# démarre puis échoue lève States.TaskFailed et n'est jamais relancé ici.
TRANSIENT_ERRORS = {
    'glue': ['Glue.ConcurrentRunsExceededException', 'Glue.ThrottlingException',
             'Glue.InternalServiceException', 'Glue.OperationTimeoutException'],
    'sagemaker': ['SageMaker.AmazonSageMakerException', 'SageMaker.ThrottlingException'],
    'states': ['StepFunctions.ExecutionLimitExceededException', 'StepFunctions.ThrottlingException'],
}


def add_transient_retries(graph):
    """Ajoute un Retry borné aux tâches Glue, SageMaker et sous-workflows qui n'en ont pas."""
    for state in graph['States'].values():
        if state.get('Type') == 'Parallel':
            for branch in state['Branches']:
                add_transient_retries(branch)
        if state.get('Type') != 'Task' or 'Retry' in state:
            continue
        service = state.get('Resource', '').split(':::')[-1].split(':')[0]
        if service in TRANSIENT_ERRORS:
            state['Retry'] = [{'ErrorEquals': TRANSIENT_ERRORS[service], 'IntervalSeconds': 30,
                               'BackoffRate': 2, 'MaxAttempts': 3}]
    return graph


def _child(start, states, timeout):
    """Déballe l'entrée sans modifier les champs du parcours existant."""
    return {'StartAt': 'ReceiveInput', 'TimeoutSeconds': timeout, 'States': {
        'ReceiveInput': {'Type': 'Pass', 'InputPath': '$.payload', 'Next': start},
        **_pin_execution(states)}}


def _call(arn, *, next_state=None, preserve=False):
    """Attend la réussite de l'enfant ; ses erreurs font échouer le parent."""
    state = {'Type': 'Task', 'Resource': 'arn:aws:states:::states:startExecution.sync:2',
             'Parameters': {'StateMachineArn': arn, 'Input': {
                 'payload.$': '$', 'workflow_execution_name.$': '$$.Execution.Name',
                 'AWS_STEP_FUNCTIONS_STARTED_BY_EXECUTION_ID.$': '$$.Execution.Id'}}}
    if preserve:
        state['ResultPath'] = None
    else:
        state['OutputPath'] = '$.Output'
    state.update({'Next': next_state} if next_state else {'End': True})
    return state


def compact_csv(graph, parent_arn):
    """Même parcours métier et mêmes arguments ; seul le découpage ASL change."""
    graph = copy.deepcopy(graph)
    states = graph['States']
    timeout = graph['TimeoutSeconds']
    children = {}

    def extract(label, start, names):
        selected = {name: states.pop(name) for name in names}
        arn = parent_arn + '-' + label
        children[arn] = _child(start, selected, timeout)
        return arn

    # Validation et valeurs par défaut restent inspectables dans l'enfant.
    first_ingestion_state = states['ConfigureImport'].pop('Next')
    states['ConfigureImport']['End'] = True
    prepare = extract('input', 'CheckSource', ['CheckSource', 'InvalidSource', 'Defaults', 'ConfigureImport'])
    states['PrepareInput'] = _call(prepare, next_state=first_ingestion_state)

    # La vraie livraison Kafka/Firehose et son contrôle S3 restent inchangés.
    if 'ReplayKafka' in states:
        if len(states['ReplayKafka']['Branches']) != 1:
            raise ValueError('replay parallèle inattendu : conserver toutes les branches avant regroupement')
        branch = states['ReplayKafka']['Branches'][0]
        replay_arn = parent_arn + '-kafka-firehose'
        children[replay_arn] = _child(branch['StartAt'], branch['States'], timeout)
        states['ReplayKafka'] = _call(replay_arn, next_state='StreamingETL', preserve=True)

    if 'FinalizeForecast' in states:
        if len(states['FinalizeForecast']['Branches']) != 1:
            raise ValueError('finalisation parallèle inattendue : regroupement à adapter')
        branch = states['FinalizeForecast']['Branches'][0]
        finalize_arn = parent_arn + '-finalization'
        children[finalize_arn] = _child(branch['StartAt'], branch['States'], timeout)
        states['FinalizeForecast'] = _call(finalize_arn, preserve=True)

    if 'Lifecycle' in states:
        lifecycle = states.pop('Lifecycle')
        selected = {'Lifecycle': lifecycle}
        start = 'Lifecycle'
        if 'CompletedRecoveryLifecycle' in states:
            selected['CompletedRecoveryLifecycle'] = states.pop('CompletedRecoveryLifecycle')
            selected['SelectTrainingMode'] = {'Type': 'Choice', 'Choices': [{
                'Variable': '$.completed_execution', 'IsPresent': True, 'Next': 'CompletedRecoveryLifecycle'}],
                'Default': 'Lifecycle'}
            start = 'SelectTrainingMode'
        training_arn = parent_arn + '-training-publication'
        children[training_arn] = _child(start, selected, timeout)
        states['TrainEvaluateAndPublish'] = _call(training_arn)
        for state in states.values():
            if state.get('Next') == 'Lifecycle':
                state['Next'] = 'TrainEvaluateAndPublish'
        if 'CheckCompletedResume' in states:
            states['CheckCompletedResume']['Choices'][0]['Next'] = 'TrainEvaluateAndPublish'
            states['CheckCompletedResume']['Default'] = 'PrepareInput'
    else:
        graph['StartAt'] = 'PrepareInput'
    if graph['StartAt'] == 'CheckSource':
        graph['StartAt'] = 'PrepareInput'
    labels = {'ReplayKafka': 'KafkaFirehoseDelivery', 'StreamingETL': 'GlueETL',
              'CheckStreaming': 'ChooseIngestion', 'CheckCompletedResume': 'SelectTrainingRoute'}

    def rename(value):
        if isinstance(value, dict):
            return {k: labels.get(v, v) if k in {'Next', 'Default', 'StartAt'} and isinstance(v, str)
                    else rename(v) for k, v in value.items()}
        if isinstance(value, list):
            return [rename(v) for v in value]
        return value

    graph = rename(graph)
    graph['States'] = {labels.get(name, name): state for name, state in graph['States'].items()}
    add_transient_retries(graph)
    for child in children.values():
        add_transient_retries(child)
    return graph, children


def install_children(client, children, role_arn):
    """Installe les détails avant de faire pointer les parents vers eux."""
    import json
    for arn, graph in children.items():
        definition = json.dumps(graph)
        try:
            client.describe_state_machine(stateMachineArn=arn)
        except client.exceptions.StateMachineDoesNotExist:
            client.create_state_machine(name=arn.rsplit(':', 1)[1], definition=definition,
                                        roleArn=role_arn, type='STANDARD')
        else:
            client.update_state_machine(stateMachineArn=arn, definition=definition, roleArn=role_arn)
