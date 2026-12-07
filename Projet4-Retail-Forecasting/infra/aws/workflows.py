"""Workflows Learner Lab : CSV et replay Kafka, entraînement et inférence."""

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

from infra.sagemaker.launch import IMAGE, immutable_image
from retail_forecast.config import ROOT, SETTINGS
from retail_forecast.ingest.storage import s3_client


def _require_bucket():
    """Refuse de produire des chemins ``s3:///…`` invalides sans bucket."""
    if not SETTINGS.bucket:
        raise ValueError("S3_BUCKET manquant : impossible de construire le workflow")
    return SETTINGS.bucket


def bundle():
    """Liste blanche : aucun .env, identifiant AWS ou donnée brute."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
        paths = [ROOT / 'pyproject.toml', ROOT / 'README.md',
                 ROOT / 'infra/sagemaker/requirements.txt']
        for folder in ['src/retail_forecast', 'infra', 'dashboards/streamlit']:
            paths.extend(sorted((ROOT / folder).rglob('*.py')))
        for path in paths:
            archive.add(path, arcname=str(path.relative_to(ROOT)))
    return buffer.getvalue()


def definition(mode, bundle_uri, bootstrap_uri):
    """Le job Processing attend les jobs imbriqués et échoue avec eux."""
    _require_bucket()
    processing = {
        'Type': 'Task', 'Resource': 'arn:aws:states:::sagemaker:createProcessingJob.sync',
        'TimeoutSeconds': SETTINGS.lifecycle_max_runtime_seconds + 300,
        'Parameters': {
            'ProcessingJobName.$': "States.Format('retail-lifecycle-{}', States.UUID())",
            'RoleArn': SETTINGS.role_arn,
            'AppSpecification': {'ImageUri': (immutable_image(SETTINGS.processing_image_uri)
                                             if SETTINGS.processing_image_uri else IMAGE),
                'ContainerEntrypoint': ['python3', '/opt/ml/processing/input/script/bootstrap.py'],
                'ContainerArguments': [mode]},
            'Environment': {'S3_BUCKET': SETTINGS.bucket, 'AWS_REGION': SETTINGS.region,
                'SAGEMAKER_ROLE_ARN': SETTINGS.role_arn,
                'WAPE_THRESHOLD': str(SETTINGS.wape_threshold), 'S3_ENDPOINT_URL': '',
                'MODEL_PROFILE': SETTINGS.model_profile,
                'TRAINING_MAX_RUNTIME_SECONDS': str(SETTINGS.training_max_runtime_seconds),
                'PIPELINE_TIMEOUT_SECONDS': str(SETTINGS.pipeline_timeout_seconds),
                'LLM_PROVIDER': 'sagemaker', 'LLM_ENDPOINT': SETTINGS.llm_endpoint},
            'ProcessingResources': {'ClusterConfig': {'InstanceCount': 1,
                'InstanceType': 'ml.m5.large', 'VolumeSizeInGB': 30}},
            'StoppingCondition': {'MaxRuntimeInSeconds': SETTINGS.lifecycle_max_runtime_seconds},
            'ProcessingInputs': [
                {'InputName': name, 'S3Input': {'S3Uri': uri,
                 'LocalPath': f'/opt/ml/processing/input/{name}', 'S3DataType': 'S3Prefix',
                 'S3InputMode': 'File', 'S3DataDistributionType': 'FullyReplicated'}}
                for name, uri in [('bundle', bundle_uri), ('script', bootstrap_uri)]],
        }, 'End': True,
    }
    workflow = {'StartAt': 'CheckETL', 'TimeoutSeconds': SETTINGS.lifecycle_max_runtime_seconds + 3600, 'States': {
        'CheckETL': {'Type': 'Choice', 'Choices': [
            {'And': [{'Variable': '$.skip_etl', 'IsPresent': True},
                     {'Variable': '$.skip_etl', 'BooleanEquals': True}], 'Next': 'Lifecycle'}],
            'Default': 'RunETL'},
        'RunETL': {'Type': 'Task', 'Resource': 'arn:aws:states:::glue:startJobRun.sync',
            'Parameters': {'JobName': 'retail-etl-raw-to-curated',
                           'Arguments': {'--BUCKET': SETTINGS.bucket}},
            'ResultPath': None, 'Next': 'Lifecycle'},
        'Lifecycle': processing}}
    if SETTINGS.serving_image_uri:
        processing['Parameters']['Environment']['SERVING_IMAGE_URI'] = immutable_image(SETTINGS.serving_image_uri)
    if mode == 'training':
        import copy
        recovery = copy.deepcopy(processing)
        spec = recovery['Parameters']['AppSpecification']
        del spec['ContainerArguments']
        spec['ContainerArguments.$'] = "States.Array('training', '--evaluated-execution', $.evaluated_execution)"
        workflow['StartAt'] = 'CheckResume'
        workflow['States']['CheckResume'] = {'Type': 'Choice', 'Choices': [
            {'Variable': '$.evaluated_execution', 'IsPresent': True, 'Next': 'RecoveryLifecycle'}],
            'Default': 'CheckETL'}
        workflow['States']['RecoveryLifecycle'] = recovery
        completed = copy.deepcopy(recovery)
        completed['Parameters']['AppSpecification']['ContainerArguments.$'] = (
            "States.Array('training', '--completed-execution', $.completed_execution)")
        completed['Parameters']['Environment']['GENERATE_AI_REPORT.$'] = "States.Format('{}', $.ai_report)"
        workflow['States']['CheckResume']['Choices'].insert(0, {
            'Variable': '$.completed_execution', 'IsPresent': True, 'Next': 'CompletedRecoveryLifecycle'})
        workflow['States']['CompletedRecoveryLifecycle'] = completed
    return workflow


def csv_definition(mode, bundle_uri, bootstrap_uri, streaming_instance=None):
    """Construit les parcours CSV réels.

    Training reçoit un historique complet. Inference reçoit seulement le lot de
    ventes du jour : celui-ci traverse Kafka/Firehose, puis Glue l'ajoute à
    l'historique immutable du modèle actif avant la préparation des features.
    """
    import copy

    bucket = _require_bucket()
    prefix = f"real/{mode}/{{}}"
    curated = "States.Format('" + prefix + "/curated/sales/', $$.Execution.Name)"
    raw_kind = "historique" if mode == "training" else "daily-delta"
    history = "States.Format('s3://" + bucket + "/" + prefix + f"/raw/{raw_kind}/', $$.Execution.Name)"
    lifecycle = copy.deepcopy(definition(mode, bundle_uri, bootstrap_uri)["States"]["Lifecycle"])
    lifecycle["Parameters"]["Environment"].update({
        "CURATED_PREFIX.$": curated, "MODEL_PROFILE": "median_calendar_real_v1",
        "GENERATE_AI_REPORT.$": "States.Format('{}', $.request.ai_report)"})
    # Les valeurs facultatives sont définies avant de lire les JSONPaths.
    defaults = json.dumps({"mapping": "__NONE__", "constants": "__NONE__", "ai_report": False})
    from infra.aws.replay_states import replay_branch
    sales = "States.Format('real/" + mode + "/{}/raw/sales/', $$.Execution.Name)"
    replay = {'Type': 'Parallel', 'ResultPath': None, 'Next': 'StreamingETL',
        'Branches': [replay_branch(streaming_instance or 'unconfigured', bundle_uri,
            history, sales, single_day=mode == 'inference')]}
    streaming_etl = {"Type": "Task", "Resource": "arn:aws:states:::glue:startJobRun.sync",
        "Parameters": {"JobName": "retail-etl-raw-to-curated", "Arguments": {
            "--BUCKET": bucket, "--HISTORY_SOURCE.$": history,
            "--SALES_SOURCE.$": "States.Format('s3://" + bucket + "/real/" + mode + "/{}/raw/sales/', $$.Execution.Name)",
            "--TARGET.$": curated}}, "ResultPath": None, "Next": "Lifecycle"}
    run_etl = {"Type": "Task", "Resource": "arn:aws:states:::glue:startJobRun.sync",
        "Parameters": {"JobName": "retail-etl-raw-to-curated", "Arguments": {
            "--BUCKET": bucket, "--HISTORY_SOURCE.$": history,
            "--SALES_SOURCE": "__NONE__", "--TARGET.$": curated}},
        "ResultPath": None, "Next": "Lifecycle"}

    if mode == "inference":
        # Les deux étapes restent visibles dans Step Functions, plutôt que
        # cacher préparation et Batch Transform dans un unique Lifecycle.
        context = "States.Format('inference/runs/{}/context.json', $$.Execution.Name)"
        features = copy.deepcopy(lifecycle)
        # Même image numérique que le preprocessing d'entraînement : les
        # différences d'arrondi pandas/numpy peuvent changer une feuille d'arbre.
        features['Parameters']['AppSpecification']['ImageUri'] = (
            immutable_image(SETTINGS.processing_image_uri) if SETTINGS.processing_image_uri else IMAGE)
        features.pop("End")
        features["Parameters"]["ProcessingJobName.$"] = (
            "States.Format('retail-features-{}', States.UUID())")
        spec = features["Parameters"]["AppSpecification"]
        spec.pop("ContainerArguments")
        spec["ContainerArguments.$"] = (
            "States.Array('inference-features', '--context-key', " + context + ")")
        # La réponse SageMaker ne doit pas remplacer l'entrée du workflow :
        # BatchInference conserve notamment request.ai_report.
        features["ResultPath"] = None
        features["Next"] = "BatchInference"

        batch = copy.deepcopy(lifecycle)
        batch["Parameters"]["ProcessingJobName.$"] = (
            "States.Format('retail-batch-{}', States.UUID())")
        spec = batch["Parameters"]["AppSpecification"]
        spec.pop("ContainerArguments")
        spec["ContainerArguments.$"] = (
            "States.Array('inference-forecast', '--context-key', " + context + ")")
        batch["End"] = True
        if streaming_instance:
            # Le modèle est créé par Processing ; Step Functions soumet et
            # attend lui-même le vrai Transform Job. EC2 ne fait que finaliser.
            spec = features['Parameters']['AppSpecification']
            spec['ContainerArguments.$'] = (
                "States.Array('inference-features', '--context-key', " + context
                + ", '--transform-name', $.forecast_job.name)")
            batch = {'Type': 'Task',
                'Resource': 'arn:aws:states:::sagemaker:createTransformJob.sync',
                'TimeoutSeconds': 1800, 'ResultPath': None, 'Next': 'FinalizeForecast',
                'Parameters': {
                    'TransformJobName.$': '$.forecast_job.name', 'ModelName.$': '$.forecast_job.name',
                    'BatchStrategy': 'MultiRecord', 'MaxConcurrentTransforms': 2, 'MaxPayloadInMB': 1,
                    'TransformInput': {'DataSource': {'S3DataSource': {'S3DataType': 'S3Prefix',
                        'S3Uri.$': "States.Format('s3://" + bucket + "/inference/runs/{}/features.jsonl', $$.Execution.Name)"}},
                        'ContentType': 'application/json', 'SplitType': 'Line'},
                    'TransformOutput': {
                        'S3OutputPath.$': "States.Format('s3://" + bucket + "/forecast/raw/{}/', $.forecast_job.name)",
                        'Accept': 'application/json', 'AssembleWith': 'Line'},
                    'TransformResources': {'InstanceType': 'ml.m5.large', 'InstanceCount': 1}}}

        # L'ETL quotidien lit le snapshot référencé par deployment/active.json
        # et ajoute uniquement le delta journalier. Le CSV de staging n'est
        # donc jamais interprété comme un nouvel historique complet.
        streaming_etl["Parameters"]["Arguments"].pop("--HISTORY_SOURCE.$")
        streaming_etl["Parameters"]["Arguments"]["--BASE_ACTIVE"] = "true"
        streaming_etl["Next"] = "PrepareInferenceFeatures"
        run_etl["Parameters"]["Arguments"]["--BASE_ACTIVE"] = "true"
        run_etl["Next"] = "PrepareInferenceFeatures"
        lifecycle = features

    graph = {"StartAt": "CheckSource", "TimeoutSeconds": SETTINGS.lifecycle_max_runtime_seconds + 5400, "States": {
        "CheckSource": {"Type": "Choice", "Choices": [{"And": [
            {"Variable": "$.source", "IsPresent": True},
            {"Variable": "$.source", "IsString": True},
            {"Variable": "$.source", "StringMatches": f"s3://{bucket}/uploads/*"}],
            "Next": "Defaults"}], "Default": "InvalidSource"},
        "InvalidSource": {"Type": "Fail", "Error": "InvalidSource",
                          "Cause": f"source doit commencer par s3://{bucket}/uploads/ (URI S3 au premier niveau du JSON)"},
        "Defaults": {"Type": "Pass", "Result": json.loads(defaults),
                     "ResultPath": "$.defaults", "Next": "ConfigureImport"},
        "ConfigureImport": {"Type": "Pass", "Parameters": {
            "request.$": "States.JsonMerge($.defaults, $, false)"}, "Next": "ImportCSV"},
        "ImportCSV": {"Type": "Task", "Resource": "arn:aws:states:::glue:startJobRun.sync",
            "Parameters": {"JobName": "retail-load-dataset", "Arguments": {
                "--BUCKET": bucket, "--SOURCE.$": "$.request.source",
                "--MAPPING.$": "$.request.mapping", "--SET.$": "$.request.constants",
                "--TARGET.$": history}},
            "ResultPath": None, "Next": "CheckStreaming"},
        "CheckStreaming": {"Type": "Choice", "Choices": [{"And": [
            {"Variable": "$.request.streaming", "IsPresent": True},
            {"Variable": "$.request.streaming", "BooleanEquals": True}],
            "Next": "ReplayKafka" if streaming_instance else "StreamingNotConfigured"}],
            "Default": "RunETL"},
        "StreamingNotConfigured": {"Type": "Fail", "Error": "StreamingNotConfigured",
            "Cause": "Déployer avec python -m infra.aws.workflows up --with-streaming"},
        "ReplayKafka": replay,
        "StreamingETL": streaming_etl,
        "RunETL": run_etl,
        "Lifecycle" if mode == "training" else "PrepareInferenceFeatures": lifecycle}}
    if mode == "inference":
        graph["States"]["BatchInference"] = batch
        if streaming_instance:
            graph['States']['ConfigureImport']['Parameters']['forecast_job'] = {
                'name.$': "States.Format('retail-transform-{}', States.UUID())"}
            graph['States']['FinalizeForecast'] = {'Type': 'Parallel', 'ResultPath': None, 'End': True,
                'Branches': [replay_branch(streaming_instance, bundle_uri, history, sales,
                    finalize_request={'context_key.$': context, 'ai_report.$': '$.request.ai_report'})]}
    # Sans streaming : écrire raw puis lancer le même ETL dans ce Spark.
    combined = copy.deepcopy(graph['States']['ImportCSV'])
    combined['Parameters']['Arguments']['--CURATED_TARGET.$'] = curated
    if mode == 'inference':
        combined['Parameters']['Arguments']['--BASE_ACTIVE'] = 'true'
    combined['Next'] = 'Lifecycle' if mode == 'training' else 'PrepareInferenceFeatures'
    graph['States']['ImportAndETL'] = combined
    del graph['States']['RunETL']
    graph['States']['ConfigureImport']['Next'] = 'CheckStreaming'
    graph['States']['CheckStreaming']['Choices'][0]['Next'] = (
        'ImportCSV' if streaming_instance else 'StreamingNotConfigured')
    graph['States']['CheckStreaming']['Default'] = 'ImportAndETL'
    graph['States']['ImportCSV']['Next'] = 'ReplayKafka' if streaming_instance else 'StreamingNotConfigured'
    if streaming_instance:
        del graph["States"]["StreamingNotConfigured"]
    else:
        del graph['States']['ImportCSV']
        del graph["States"]["ReplayKafka"]
        del graph["States"]["StreamingETL"]
    if mode == 'training':
        graph['StartAt'] = 'CheckCompletedResume'
        graph['States']['CheckCompletedResume'] = {'Type': 'Choice', 'Choices': [{
            'Variable': '$.completed_execution', 'IsPresent': True, 'Next': 'CompletedRecoveryLifecycle'}],
            'Default': 'CheckSource'}
        graph['States']['CompletedRecoveryLifecycle'] = definition(mode, bundle_uri, bootstrap_uri)['States']['CompletedRecoveryLifecycle']
    return graph


def configure_daily_inference(events, account, source, mapping="", constants="", *, streaming=False, ai_report=False):
    """Configure le vrai parcours quotidien ; la règle reste toujours désactivée."""
    if not source.startswith(f"s3://{SETTINGS.bucket}/uploads/"):
        raise ValueError("la source quotidienne doit être sous uploads/ dans le bucket du projet")
    arn = f"arn:aws:states:{SETTINGS.region}:{account}:stateMachine:retail-csv-inference"
    payload = {"source": source, "mapping": mapping or "__NONE__",
               "constants": constants or "__NONE__", "streaming": streaming, "ai_report": ai_report}
    events.put_rule(Name="retail-inference", ScheduleExpression="cron(0 4 * * ? *)", State="DISABLED")
    response = events.put_targets(Rule="retail-inference", Targets=[{
        "Id": "retail-inference", "Arn": arn, "RoleArn": SETTINGS.role_arn,
        "Input": json.dumps(payload)}])
    if response.get("FailedEntryCount"):
        raise RuntimeError(response)
    print(f"[daily] retail-csv-inference ← {source} ; horaire désactivé")


def configure_monthly_training(events, account, source, mapping="", constants="", *, streaming=False):
    """Fait viser la règle mensuelle par le parcours CSV réel ; la règle reste désactivée."""
    if not source.startswith(f"s3://{SETTINGS.bucket}/uploads/"):
        raise ValueError("la source mensuelle doit être sous uploads/ dans le bucket du projet")
    arn = f"arn:aws:states:{SETTINGS.region}:{account}:stateMachine:retail-csv-training"
    payload = {"source": source, "mapping": mapping or "__NONE__",
               "constants": constants or "__NONE__", "streaming": streaming}
    events.put_rule(Name="retail-training", ScheduleExpression="cron(0 2 1 * ? *)", State="DISABLED")
    response = events.put_targets(Rule="retail-training", Targets=[{
        "Id": "retail-training", "Arn": arn, "RoleArn": SETTINGS.role_arn,
        "Input": json.dumps(payload)}])
    if response.get("FailedEntryCount"):
        raise RuntimeError(response)
    print(f"[monthly] retail-csv-training ← {source} ; horaire désactivé")


LOG_GROUP = "/aws/vendedlogs/states/retail-csv-workflows"


def _workflow_logging(account):
    """Prépare la journalisation des erreurs Step Functions ; None si le lab la refuse."""
    import boto3
    from botocore.exceptions import ClientError
    logs = boto3.client("logs", region_name=SETTINGS.region)
    try:
        try:
            logs.create_log_group(logGroupName=LOG_GROUP)
        except logs.exceptions.ResourceAlreadyExistsException:
            pass
        logs.put_retention_policy(logGroupName=LOG_GROUP, retentionInDays=14)
    except ClientError as error:
        print(f"[logs] journalisation ignorée : {error.response['Error']['Code']}")
        return None
    return {"level": "ERROR", "includeExecutionData": False, "destinations": [{
        "cloudWatchLogsLogGroup": {
            "logGroupArn": f"arn:aws:logs:{SETTINGS.region}:{account}:log-group:{LOG_GROUP}:*"}}]}


def _put_machine(sfn, name, arn, body, logging):
    """Crée ou met à jour un parcours ; retente sans journalisation si LabRole la refuse."""
    from botocore.exceptions import ClientError
    for config in ([logging, None] if logging else [None]):
        extra = {"loggingConfiguration": config} if config else {}
        try:
            try:
                sfn.describe_state_machine(stateMachineArn=arn)
            except sfn.exceptions.StateMachineDoesNotExist:
                sfn.create_state_machine(name=name, definition=body, roleArn=SETTINGS.role_arn,
                                         type="STANDARD", **extra)
            else:
                sfn.update_state_machine(stateMachineArn=arn, definition=body,
                                         roleArn=SETTINGS.role_arn, **extra)
            return bool(config)
        except ClientError as error:
            if not config or error.response["Error"]["Code"] not in {"AccessDeniedException", "InvalidLoggingConfiguration"}:
                raise
            print(f"[logs] {name} : journalisation refusée ({error.response['Error']['Code']})")
    return False


ALERT_TOPIC = "retail-workflow-alerts"


def _alert_topic():
    """Topic SNS des échecs si ALERT_EMAIL est défini ; abonnement à confirmer par e-mail."""
    if not SETTINGS.alert_email:
        return None
    import boto3
    from botocore.exceptions import ClientError
    sns = boto3.client("sns", region_name=SETTINGS.region)
    try:
        topic = sns.create_topic(Name=ALERT_TOPIC)["TopicArn"]  # idempotent
        subscribed = {s.get("Endpoint") for s in sns.list_subscriptions_by_topic(TopicArn=topic).get("Subscriptions", [])}
        if SETTINGS.alert_email not in subscribed:
            sns.subscribe(TopicArn=topic, Protocol="email", Endpoint=SETTINGS.alert_email)
            print("[alarm] abonnement e-mail créé : confirmer le lien reçu")
        return topic
    except ClientError as error:
        print(f"[alarm] SNS ignoré : {error.response['Error']['Code']}")
        return None


def _failure_alarm(name, arn, topic=None):
    """Alarme CloudWatch dès qu'une exécution échoue ; e-mail via SNS si un topic est fourni."""
    import boto3
    from botocore.exceptions import ClientError
    try:
        boto3.client("cloudwatch", region_name=SETTINGS.region).put_metric_alarm(
            AlarmActions=[topic] if topic else [],
            AlarmName=f"{name}-failed", AlarmDescription=f"Exécution {name} en échec",
            Namespace="AWS/States", MetricName="ExecutionsFailed",
            Dimensions=[{"Name": "StateMachineArn", "Value": arn}], Statistic="Sum",
            Period=300, EvaluationPeriods=1, Threshold=1,
            ComparisonOperator="GreaterThanOrEqualToThreshold", TreatMissingData="notBreaching")
    except ClientError as error:
        print(f"[alarm] {name} ignorée : {error.response['Error']['Code']}")


def deploy(with_streaming=False, daily_source=None, daily_mapping="", daily_constants="",
           daily_streaming=False, daily_ai_report=False, streaming_instance_id=None,
           monthly_source=None, monthly_mapping="", monthly_constants="", monthly_streaming=False):
    """Réutilise LabRole ; EC2 est préparée seulement sur demande explicite."""
    import boto3
    from infra.aws.glue_jobs import deploy_glue_job, deploy_loader_job

    if not SETTINGS.role_arn or not SETTINGS.bucket or SETTINGS.s3_endpoint_url:
        raise ValueError('configurer le bucket AWS, LabRole et S3_ENDPOINT_URL vide')
    if monthly_source and not monthly_source.startswith(f"s3://{SETTINGS.bucket}/uploads/"):
        raise ValueError("source mensuelle attendue sous uploads/ dans le bucket du projet")
    if monthly_streaming and not (with_streaming or streaming_instance_id):
        raise ValueError("--monthly-streaming nécessite une instance Kafka configurée")
    if daily_source and not daily_source.startswith(f"s3://{SETTINGS.bucket}/uploads/"):
        raise ValueError("source quotidienne attendue sous uploads/ dans le bucket du projet")
    if with_streaming and streaming_instance_id:
        raise ValueError("choisir --with-streaming ou --streaming-instance-id")
    if daily_streaming and not (with_streaming or streaming_instance_id):
        raise ValueError("--daily-streaming nécessite une instance Kafka configurée")
    streaming_instance = streaming_instance_id
    if streaming_instance_id:
        from infra.aws import ec2_kafka
        instance = ec2_kafka._ec2().describe_instances(InstanceIds=[streaming_instance_id])["Reservations"][0]["Instances"][0]
        if instance["State"]["Name"] not in {"running", "stopped"} or not any(
            t["Key"] == "Name" and t["Value"] == "retail-kafka" for t in instance.get("Tags", [])
        ):
            raise ValueError("instance retail-kafka existante, running ou stopped, requise")
    if with_streaming:
        from infra.aws import ec2_kafka
        info = ec2_kafka.up()
        streaming_instance = info["instance_id"]
        ec2_kafka.bootstrap(streaming_instance, SETTINGS.bucket)
        ec2_kafka.wait_kafka(streaming_instance)
    s3 = s3_client()
    payload = bundle()
    prefix = f'code/lifecycle/{hashlib.sha256(payload).hexdigest()}'
    s3.put_object(Bucket=SETTINGS.bucket, Key=f'{prefix}/runtime.tar.gz', Body=payload)
    bootstrap = Path(__file__).parents[1] / 'sagemaker/lifecycle_bootstrap.py'
    s3.put_object(Bucket=SETTINGS.bucket, Key=f'{prefix}/bootstrap.py', Body=bootstrap.read_bytes())
    clients = {"glue": boto3.client("glue", region_name=SETTINGS.region)}
    deploy_glue_job(clients, SETTINGS.role_arn)
    deploy_loader_job(clients, SETTINGS.role_arn)
    sfn = boto3.client('stepfunctions', region_name=SETTINGS.region)
    events = boto3.client('events', region_name=SETTINGS.region)
    try:
        existing_targets = events.list_targets_by_rule(Rule="retail-inference").get("Targets", [])
        existing_targets += events.list_targets_by_rule(Rule="retail-training").get("Targets", [])
    except events.exceptions.ResourceNotFoundException:
        existing_targets = []
    try:
        events.disable_rule(Name='retail-forecast-daily')
    except events.exceptions.ResourceNotFoundException:
        pass
    account = boto3.client('sts', region_name=SETTINGS.region).get_caller_identity()['Account']
    for mode, schedule in [('training', 'cron(0 2 1 * ? *)'), ('inference', 'cron(0 4 * * ? *)')]:
        name = f'retail-{mode}'
        arn = f'arn:aws:states:{SETTINGS.region}:{account}:stateMachine:{name}'
        body = json.dumps(definition(mode, f's3://{SETTINGS.bucket}/{prefix}/runtime.tar.gz',
                                     f's3://{SETTINGS.bucket}/{prefix}/bootstrap.py'))
        try:
            sfn.describe_state_machine(stateMachineArn=arn)
        except sfn.exceptions.StateMachineDoesNotExist:
            sfn.create_state_machine(name=name, definition=body, roleArn=SETTINGS.role_arn,
                                     type='STANDARD')
        else:
            sfn.update_state_machine(stateMachineArn=arn, definition=body, roleArn=SETTINGS.role_arn)
        # Désactivée au déploiement : activer après la première validation manuelle.
        events.put_rule(Name=name, ScheduleExpression=schedule, State='DISABLED')
        response = events.put_targets(Rule=name, Targets=[{
            'Id': name, 'Arn': arn, 'RoleArn': SETTINGS.role_arn, 'Input': '{}'}])
        if response.get('FailedEntryCount'):
            raise RuntimeError(response)
        print(f'{name}: {arn} ; horaire UTC {schedule} (désactivé)')

    # Les parcours CSV réels se lancent manuellement ou par les horaires désactivés.
    logging = _workflow_logging(account)
    alert_topic = _alert_topic()
    for mode in ("training", "inference"):
        name = f"retail-csv-{mode}"
        arn = f"arn:aws:states:{SETTINGS.region}:{account}:stateMachine:{name}"
        from infra.aws.workflow_layout import compact_csv, install_children
        graph, children = compact_csv(csv_definition(mode, f's3://{SETTINGS.bucket}/{prefix}/runtime.tar.gz',
                                         f's3://{SETTINGS.bucket}/{prefix}/bootstrap.py', streaming_instance), arn)
        install_children(sfn, children, SETTINGS.role_arn)
        logged = _put_machine(sfn, name, arn, json.dumps(graph), logging)
        _failure_alarm(name, arn, alert_topic)
        print(f"{name}: {arn} ; exécution manuelle avec source S3"
              + (f" ; erreurs → {LOG_GROUP}" if logged else ""))

    if monthly_source:
        configure_monthly_training(events, account, monthly_source, monthly_mapping,
                                   monthly_constants, streaming=monthly_streaming)
    else:
        monthly = next((json.loads(t.get("Input", "{}")) for t in existing_targets
                        if t.get("Arn", "").endswith(":retail-csv-training")), {})
        if monthly.get("source"):
            configure_monthly_training(events, account, **monthly)
        else:
            # Ne jamais laisser la règle mensuelle viser l'ancien parcours synthétique.
            removed = events.remove_targets(Rule="retail-training", Ids=["retail-training"])
            if removed.get("FailedEntryCount"):
                raise RuntimeError(removed)
            print("[monthly] désactivé, sans cible : configurer --monthly-source et --monthly-mapping")

    if daily_source:
        configure_daily_inference(events, account, daily_source, daily_mapping, daily_constants,
                                  streaming=daily_streaming, ai_report=daily_ai_report)
    else:
        previous = next((json.loads(t.get("Input", "{}")) for t in existing_targets
                         if t.get("Arn", "").endswith(":retail-csv-inference")), {})
        if previous.get("source"):
            configure_daily_inference(events, account, **previous)
        else:
            # Ne jamais laisser la règle quotidienne viser l'ancien historique synthétique.
            removed = events.remove_targets(Rule="retail-inference", Ids=["retail-inference"])
            if removed.get("FailedEntryCount"):
                raise RuntimeError(removed)
            print("[daily] désactivé, sans cible : configurer --daily-source et --daily-mapping")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['print', 'up', 'run', 'status'])
    parser.add_argument("--mode", choices=["training", "inference"], default="training")
    parser.add_argument("--wait", action="store_true", help="attendre le résultat du workflow")
    parser.add_argument("--with-streaming", action="store_true",
                        help="préparer Kafka EC2 et connecter le replay console (EC2 facturée)")
    parser.add_argument("--streaming-instance-id", help="réutiliser Kafka déjà préparé, sans démarrer EC2")
    parser.add_argument("--daily-source", help="CSV S3 actualisé utilisé par l'horaire quotidien désactivé")
    parser.add_argument("--daily-mapping", default="")
    parser.add_argument("--daily-constants", default="")
    parser.add_argument("--daily-streaming", action="store_true")
    parser.add_argument("--daily-ai-report", action="store_true")
    parser.add_argument("--monthly-source", help="CSV S3 complet utilisé par l'horaire mensuel désactivé")
    parser.add_argument("--monthly-mapping", default="")
    parser.add_argument("--monthly-constants", default="")
    parser.add_argument("--monthly-streaming", action="store_true")
    args = parser.parse_args(argv)
    if args.action == 'up':
        deploy(with_streaming=args.with_streaming, daily_source=args.daily_source,
               daily_mapping=args.daily_mapping, daily_constants=args.daily_constants,
               daily_streaming=args.daily_streaming, daily_ai_report=args.daily_ai_report,
               streaming_instance_id=args.streaming_instance_id,
               monthly_source=args.monthly_source, monthly_mapping=args.monthly_mapping,
               monthly_constants=args.monthly_constants, monthly_streaming=args.monthly_streaming)
    elif args.action in ['run', 'status']:
        import boto3
        session = boto3.Session(profile_name=SETTINGS.profile or None, region_name=SETTINGS.region)
        account = session.client('sts').get_caller_identity()['Account']
        client = session.client('stepfunctions')
        arn = f'arn:aws:states:{SETTINGS.region}:{account}:stateMachine:retail-{args.mode}'
        if args.action == 'run':
            execution = client.start_execution(stateMachineArn=arn, input='{}')['executionArn']
            print(execution, flush=True)
            if args.wait:
                import time
                deadline = time.monotonic() + SETTINGS.lifecycle_max_runtime_seconds + 5500
                while True:
                    result = client.describe_execution(executionArn=execution)
                    if result['status'] != 'RUNNING':
                        if result['status'] != 'SUCCEEDED':
                            raise RuntimeError(f"{result['status']}: {result.get('cause', '')}")
                        print('SUCCEEDED')
                        break
                    if time.monotonic() > deadline:
                        raise TimeoutError('attente du workflow expirée')
                    time.sleep(20)
        else:
            print(json.dumps(client.list_executions(stateMachineArn=arn, maxResults=5), default=str, indent=2))
    else:
        for mode in ['training', 'inference']:
            print(json.dumps(definition(mode, 's3://BUCKET/runtime.tar.gz',
                                        's3://BUCKET/bootstrap.py'), indent=2))


if __name__ == '__main__':
    main()
