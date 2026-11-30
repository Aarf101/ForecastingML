"""Création du bucket et inventaire : aucune donnée ni tâche ML lancée."""

import argparse

from infra.sagemaker.pipeline import _boto_session
from retail_forecast.config import SETTINGS
from retail_forecast.ingest.storage import s3_client, ensure_bucket as create_bucket


def ensure_bucket():
    """Crée uniquement le bucket absent, chiffré et sans accès public."""
    if not SETTINGS.bucket:
        raise ValueError('S3_BUCKET requis')
    create_bucket(s3_client(), SETTINGS.bucket, secure=True)
    print('Bucket prêt :', SETTINGS.bucket)


def inventory():
    """Affiche les ressources de calcul du projet sans les modifier."""
    sm = _boto_session().client('sagemaker')
    for label, operation, key, parameters in [
        ('notebooks', sm.list_notebook_instances, 'NotebookInstances', {}),
        ('endpoints', sm.list_endpoints, 'Endpoints', {}),
        ('training', sm.list_training_jobs, 'TrainingJobSummaries', {'StatusEquals': 'InProgress'}),
        ('processing', sm.list_processing_jobs, 'ProcessingJobSummaries', {'StatusEquals': 'InProgress'}),
        ('transform', sm.list_transform_jobs, 'TransformJobSummaries', {'StatusEquals': 'InProgress'}),
        ('tuning', sm.list_hyper_parameter_tuning_jobs, 'HyperParameterTuningJobSummaries', {'StatusEquals': 'InProgress'}),
    ]:
        rows = []
        while True:
            response = operation(**parameters)
            rows.extend(row for row in response.get(key, [])
                        if any(str(v).startswith('retail-') for k, v in row.items() if k.endswith('Name')))
            if not response.get('NextToken'):
                break
            parameters = {**parameters, 'NextToken': response['NextToken']}
        print(label, ':', rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['bucket', 'inventory'])
    args = parser.parse_args(argv)
    ensure_bucket() if args.action == 'bucket' else inventory()


if __name__ == '__main__':
    main()
