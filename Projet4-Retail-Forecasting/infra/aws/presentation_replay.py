"""Replays explicitement étiquetés : résultats enregistrés, aucun calcul métier AWS."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

PREFIX = 'retail-presentation-replay-'
NOTICE = 'SIMULATION : replay accéléré de résultats enregistrés, aucun entraînement ni inférence exécuté.'
MODES = ('training', 'inference')


def compile_replay(definition, events, execution):
    """Conserve noms et connexions du graphe principal, remplace les tâches par Pass."""
    if execution['status'] != 'SUCCEEDED':
        raise ValueError('une exécution réelle SUCCEEDED est requise')
    entered, outputs = {}, {}
    for event in events:
        if event['type'].endswith('StateEntered'):
            entered[event['id']] = event['stateEnteredEventDetails']['name']
        elif event['type'].endswith('StateExited'):
            details = event['stateExitedEventDetails']
            if details.get('outputDetails', {}).get('truncated'):
                raise ValueError('sortie historique tronquée : impossible de la rejouer fidèlement')
            outputs[details['name']] = json.loads(details['output'])
    states = {}
    for name, state in definition['States'].items():
        if state['Type'] == 'Choice':
            states[name] = {key: value for key, value in state.items()
                            if key in ('Type', 'Choices', 'Default', 'Comment')}
            continue
        if state['Type'] == 'Fail':
            states[name] = {'Type': 'Fail', 'Error': 'ReplayInputMismatch',
                            'Cause': 'Utiliser le JSON enregistré fourni avec ce replay.'}
            continue
        terminal = state.get('End') or state['Type'] == 'Succeed'
        recorded = outputs.get(name)
        if name in entered.values() and recorded is None and state['Type'] != 'Succeed':
            # Une sortie JSON null est valide ; seule l'absence est une erreur.
            if name not in outputs:
                raise ValueError(f'sortie manquante pour {name}')
        if terminal:
            recorded = {'presentation_replay': True, 'notice': NOTICE,
                        'source_execution_arn': execution['executionArn'],
                        'recorded_output': json.loads(execution.get('output', 'null'))}
        states[name] = {'Type': 'Pass', 'Comment': NOTICE, 'Result': recorded}
        states[name].update({'End': True} if terminal else {'Next': state['Next']})
    graph = {'Comment': NOTICE + ' Source : ' + execution['executionArn'],
             'StartAt': definition['StartAt'], 'States': states}
    validate_replay(graph)
    return graph


def validate_replay(graph):
    """Interdit toute intégration et toute tâche, même dans un artefact modifié."""
    if not graph.get('Comment', '').startswith(NOTICE):
        raise ValueError('étiquette de simulation manquante')
    states = graph['States']
    if graph['StartAt'] not in states:
        raise ValueError('état initial absent')
    for state in states.values():
        if state['Type'] not in ('Pass', 'Choice', 'Succeed', 'Fail') or any(
                key in state for key in ('Resource', 'Parameters', 'Branches', 'Iterator', 'ItemProcessor')):
            raise ValueError('replay limité aux états sans service ni calcul métier')
        def links(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    if key in ('Next', 'Default') and child not in states:
                        raise ValueError('connexion vers un état absent')
                    links(child)
            elif isinstance(value, list):
                for child in value:
                    links(child)
        # Les résultats enregistrés sont des données, pas des transitions.
        links({k: v for k, v in state.items() if k != 'Result'})
        if state['Type'] == 'Pass' and len(json.dumps(state.get('Result')).encode()) > 240_000:
            raise ValueError('sortie trop volumineuse pour Step Functions')


def capture(client, arn, directory, mode):
    """Lecture seule des entrées/sorties et de la définition de l'exécution réelle."""
    execution = client.describe_execution(executionArn=arn)
    expected = ':execution:retail-csv-' + mode + ':'
    if expected not in arn or execution['status'] != 'SUCCEEDED':
        raise ValueError(f'exécution retail-csv-{mode} SUCCEEDED requise')
    definition = json.loads(client.describe_state_machine_for_execution(
        executionArn=arn)['definition'])
    events = []
    for page in client.get_paginator('get_execution_history').paginate(
            executionArn=arn, includeExecutionData=True):
        events.extend(page['events'])
    replay = compile_replay(definition, events, execution)
    directory.mkdir(parents=True, exist_ok=True)
    data = json.dumps(replay, ensure_ascii=False, indent=2).encode()
    (directory / f'{mode}.asl.json').write_bytes(data)
    (directory / f'{mode}.input.json').write_text(execution['input'], encoding='utf-8')
    proof = {'notice': NOTICE, 'source_execution_arn': arn,
             'source_started_at': execution['startDate'].isoformat(),
             'source_stopped_at': execution['stopDate'].isoformat(),
             'definition_sha256': hashlib.sha256(data).hexdigest(),
             'recorded_stages': [e['stateExitedEventDetails']['name'] for e in events
                                 if e['type'].endswith('StateExited')]}
    (directory / f'{mode}.provenance.json').write_text(
        json.dumps(proof, ensure_ascii=False, indent=2), encoding='utf-8')
    stage_io = []
    for event in events:
        for key, field in [('stateEnteredEventDetails', 'input'), ('stateExitedEventDetails', 'output')]:
            if key in event:
                details = event[key]
                if details.get(field + 'Details', {}).get('truncated'):
                    raise ValueError('entrée/sortie tronquée dans les preuves historiques')
                stage_io.append({'stage': details['name'], 'event_id': event['id'],
                                 field: json.loads(details[field])})
    (directory / f'{mode}.evidence.json').write_text(json.dumps(
        {'source_execution_arn': arn, 'recorded_stage_inputs_outputs': stage_io},
        ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'{mode} : {directory / (mode + ".input.json")} ; {arn}')


def deploy(client, directory, role_arn):
    """Installe seulement deux copies étiquetées ; ne lance aucune exécution."""
    if not role_arn:
        raise ValueError('SAGEMAKER_ROLE_ARN (LabRole) requis')
    plans = []
    # Vérifier les deux artefacts avant de modifier AWS.
    for mode in MODES:
        data = (directory / f'{mode}.asl.json').read_bytes()
        proof = json.loads((directory / f'{mode}.provenance.json').read_text())
        if hashlib.sha256(data).hexdigest() != proof['definition_sha256']:
            raise ValueError('empreinte du replay différente de la capture')
        graph = json.loads(data)
        validate_replay(graph)
        check = client.validate_state_machine_definition(definition=data.decode(), type='STANDARD')
        if check['result'] != 'OK':
            raise ValueError(check)
        plans.append((PREFIX + mode, data.decode()))
    existing = {}
    for page in client.get_paginator('list_state_machines').paginate():
        existing.update({m['name']: m['stateMachineArn'] for m in page['stateMachines']})
    for name, definition in plans:
        if name in existing:
            client.update_state_machine(stateMachineArn=existing[name], definition=definition)
        else:
            client.create_state_machine(name=name, definition=definition, roleArn=role_arn,
                                        type='STANDARD', tags=[{'key': 'purpose', 'value': 'presentation-replay'}])
        print(name + ' installé ; SIMULATION, aucun job lancé')


def main(argv=None):
    """Capture puis déploie explicitement les copies, jamais les workflows de production."""
    from infra.sagemaker.pipeline import _boto_session
    from retail_forecast.config import SETTINGS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['capture', 'deploy'])
    parser.add_argument('--directory', type=Path, default=Path('output/presentation_replay'))
    parser.add_argument('--training-execution')
    parser.add_argument('--inference-execution')
    args = parser.parse_args(argv)
    if args.action == 'capture' and not (args.training_execution and args.inference_execution):
        parser.error('les deux ARN d’exécutions réussies sont requis')
    client = _boto_session().client('stepfunctions')
    if args.action == 'capture':
        for mode in MODES:
            capture(client, getattr(args, mode + '_execution'), args.directory, mode)
    else:
        deploy(client, args.directory, SETTINGS.role_arn)


if __name__ == '__main__':
    main()
