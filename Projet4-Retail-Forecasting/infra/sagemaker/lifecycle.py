"""Cycle cloud : candidat évalué, inférence contrôlée, publication atomique."""

from __future__ import annotations

import argparse
import json
import logging
import time
import uuid

from botocore.exceptions import ClientError

from retail_forecast.config import SETTINGS
from retail_forecast.ingest.storage import s3_client
from infra.sagemaker.serving import select_image

ACTIVE_KEY = "deployment/active.json"
HORIZONS = list(range(1, 17))
logger = logging.getLogger(__name__)


def wait_pipeline(sm, execution_arn, *, timeout=None, poll=5):
    """Attend son exécution et demande son arrêt si le pilote échoue."""
    timeout = SETTINGS.pipeline_timeout_seconds if timeout is None else timeout
    deadline = time.monotonic() + timeout
    active = True
    try:
        while True:
            status = sm.describe_pipeline_execution(PipelineExecutionArn=execution_arn)
            state = status["PipelineExecutionStatus"]
            active = state not in ("Succeeded", "Failed", "Stopped", "Stopping")
            if state == "Succeeded":
                return
            if not active:
                raise RuntimeError(f"pipeline : {status}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"pipeline interrompu après {timeout} secondes")
            time.sleep(poll)
    except BaseException:
        if active:
            try:
                sm.stop_pipeline_execution(PipelineExecutionArn=execution_arn)
            except Exception:
                logger.exception("arrêt impossible de l'exécution %s", execution_arn)
        raise


def read_active(s3, *, optional=False):
    """Ne masque ni les erreurs IAM ni les pannes réseau."""
    try:
        response = s3.get_object(Bucket=SETTINGS.bucket, Key=ACTIVE_KEY)
    except ClientError as exc:
        if optional and exc.response["Error"]["Code"] in ("NoSuchKey", "404"):
            return None, None
        raise
    return json.loads(response["Body"].read()), response["ETag"]


def publish(s3, candidate, previous, etag):
    """Compare puis échange le manifeste ; un concurrent ne peut être écrasé."""
    document = {**candidate, "previous": previous}
    condition = {"IfMatch": etag} if etag else {"IfNoneMatch": "*"}
    s3.put_object(Bucket=SETTINGS.bucket, Key=ACTIVE_KEY,
                  Body=json.dumps(document).encode(), ContentType="application/json", **condition)


def run_forecast(sm, s3, package_arn, run_id, *, curated_prefix=None):
    """Valide un lot complet avant toute modification du manifeste actif."""
    from infra.sagemaker import batch_transform as batch

    package = sm.describe_model_package(ModelPackageName=package_arn)
    if package["ModelApprovalStatus"] != "Approved":
        raise RuntimeError("candidat non approuvé")
    container = package["InferenceSpecification"]["Containers"][0]
    metadata = batch.model_metadata(s3, container["ModelDataUrl"])
    if sorted(metadata["horizons"]) != HORIZONS:
        raise ValueError("le modèle doit couvrir chaque jour de J+1 à J+16")
    if metadata.get("evaluation_protocol") != "rolling_origin_purged_v2":
        raise ValueError("ancien protocole : réentraînement requis")
    prefix = curated_prefix or SETTINGS.curated_prefix
    sales = batch.read_curated(s3, prefix=prefix)
    import pandas as pd
    sales["date"] = pd.to_datetime(sales["date"])
    rows = batch.build_inference_rows(sales, metadata["features"], HORIZONS,
                                      levels=metadata["categorical_levels"])
    current = sales[sales["date"] == sales["date"].max()]
    if rows[["store_id", "item_id"]].drop_duplicates().shape[0] != current[["store_id", "item_id"]].drop_duplicates().shape[0]:
        raise ValueError("couverture incomplète : séries absentes ou historique insuffisant")
    if metadata.get("quantiles"):
        rows["return_quantiles"] = True
    name = f"retail-transform-{run_id}"
    image = select_image(s3, container['Image'], container['ModelDataUrl'])
    batch.ensure_model(sm, name, image, container["ModelDataUrl"])
    uri = batch.upload_rows(s3, rows, metadata["features"],
                            input_key=f"inference/input/{name}/features.jsonl")
    batch.run_transform(sm, name, name, uri)
    key = f"forecast/runs/{run_id}/forecast.parquet"
    batch.collect_output(s3, rows, package["ModelPackageVersion"], name, forecast_key=key)
    metrics = {key: sum(m[key] for m in metadata["metrics"].values()) / len(metadata["metrics"])
               for key in ["test_wape", "baseline_wape", "test_bias"]}
    for field in ["test_rmsle", "test_coverage_80", "test_pinball_p10", "test_pinball_p90", "test_interval_width"]:
        if all(field in m for m in metadata["metrics"].values()):
            metrics[field] = sum(m[field] for m in metadata["metrics"].values()) / len(metadata["metrics"])
    return {"history_rows": len(sales), "origin_date": sales["date"].max().strftime("%Y-%m-%d"),
            "curated_prefix": prefix, "metrics": metrics, "model_package_arn": package_arn, "forecast_key": key, "run_id": run_id,
            "model_data_url": container["ModelDataUrl"], "serving_image": image, "target": "observed_sales",
            "point_statistic": metadata.get("point_statistic", "mean"),
            "feature_profile": metadata.get("feature_profile", "legacy_l2"),
            "active_series": len(current[["store_id", "item_id"]].drop_duplicates()),
            "historical_series": len(sales[["store_id", "item_id"]].drop_duplicates())}


def prepare_inference(context_key, *, curated_prefix=None, transform_name=None):
    """Prépare les features d'un delta quotidien sans lancer de prédiction.

    Le contexte S3 lie explicitement le modèle actif, le snapshot curated issu
    de Glue et les lignes envoyées ensuite à Batch Transform. Cela permet à
    Step Functions d'exposer les phases du diagramme séparément.
    """
    from infra.sagemaker import batch_transform as batch
    from infra.sagemaker.launch import _sm_client

    sm, s3 = _sm_client(), s3_client()
    active, etag = read_active(s3)
    if (SETTINGS.model_profile == "median_calendar_real_v1"
            and active.get("feature_profile") != "median_calendar_real_v1"):
        raise ValueError("entraîner d'abord un modèle réel avec retail-csv-training")
    package_arn = active["model_package_arn"]
    package = sm.describe_model_package(ModelPackageName=package_arn)
    if package["ModelApprovalStatus"] != "Approved":
        raise RuntimeError("le modèle actif n'est plus approuvé")
    container = package["InferenceSpecification"]["Containers"][0]
    metadata = batch.model_metadata(s3, container["ModelDataUrl"])
    if sorted(metadata["horizons"]) != HORIZONS:
        raise ValueError("le modèle doit couvrir chaque jour de J+1 à J+16")
    if metadata.get("evaluation_protocol") != "rolling_origin_purged_v2":
        raise ValueError("ancien protocole : réentraînement requis")

    prefix = curated_prefix or active.get("curated_prefix") or SETTINGS.curated_prefix
    sales = batch.read_curated(s3, prefix=prefix)
    import pandas as pd
    sales["date"] = pd.to_datetime(sales["date"])
    rows = batch.build_inference_rows(sales, metadata["features"], HORIZONS,
                                      levels=metadata["categorical_levels"])
    current = sales[sales["date"] == sales["date"].max()]
    if (rows[["store_id", "item_id"]].drop_duplicates().shape[0]
            != current[["store_id", "item_id"]].drop_duplicates().shape[0]):
        raise ValueError("couverture incomplète : séries absentes ou historique insuffisant")
    if metadata.get("quantiles"):
        rows["return_quantiles"] = True
    input_key = context_key.removesuffix("context.json") + "features.jsonl"
    batch.upload_rows(s3, rows, metadata["features"], input_key=input_key)
    context = {
        "manifest_etag": etag,
        "active_manifest": {k: v for k, v in active.items() if k != "previous"},
        "model_package_arn": package_arn,
        "model_data_url": container["ModelDataUrl"],
        "model_image": container["Image"],
        "model_package_version": package["ModelPackageVersion"],
        "curated_prefix": prefix,
        "features": metadata["features"],
        "metrics": metadata["metrics"],
        "input_key": input_key,
        "history_rows": len(sales),
        "origin_date": sales["date"].max().strftime("%Y-%m-%d"),
        "active_series": len(current[["store_id", "item_id"]].drop_duplicates()),
        "historical_series": len(sales[["store_id", "item_id"]].drop_duplicates()),
        "target": "observed_sales",
        "point_statistic": metadata.get("point_statistic", "mean"),
        "feature_profile": metadata.get("feature_profile", "legacy_l2"),
    }
    image = select_image(s3, container['Image'], container['ModelDataUrl'])
    context['model_image'] = image
    if transform_name:
        import re
        if not re.fullmatch(r'retail-transform-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}', transform_name):
            raise ValueError('nom du transform direct invalide')
        batch.ensure_model(sm, transform_name, image, container['ModelDataUrl'])
        context['transform_name'] = transform_name
        context['run_id'] = transform_name.removeprefix('retail-transform-').replace('-', '')
    s3.put_object(Bucket=SETTINGS.bucket, Key=context_key,
                  Body=json.dumps(context).encode(), ContentType="application/json")
    return context


def forecast_prepared(context_key, *, completed_transform=False, publish_result=True, generate_ai_report=None):
    """Exécute Batch Transform à partir des features préparées et publie le lot."""
    from infra.sagemaker import batch_transform as batch
    from infra.sagemaker.launch import _sm_client
    import pandas as pd

    sm, s3 = _sm_client(), s3_client()
    context = json.loads(s3.get_object(Bucket=SETTINGS.bucket, Key=context_key)["Body"].read())
    active, etag = read_active(s3)
    if etag != context["manifest_etag"] or active.get("model_package_arn") != context["model_package_arn"]:
        raise RuntimeError("le modèle actif a changé pendant la préparation ; relancer l'inférence")
    package = sm.describe_model_package(ModelPackageName=context["model_package_arn"])
    if package["ModelApprovalStatus"] != "Approved":
        raise RuntimeError("le modèle actif n'est plus approuvé")
    payload = s3.get_object(Bucket=SETTINGS.bucket, Key=context["input_key"])["Body"].read().decode()
    rows = pd.DataFrame([json.loads(line) for line in payload.splitlines() if line.strip()])
    if rows.empty:
        raise ValueError("aucune feature préparée pour Batch Transform")
    rows["date"] = pd.to_datetime(rows["date"])
    rows["target_date"] = pd.to_datetime(rows["target_date"])
    input_uri = f"s3://{SETTINGS.bucket}/{context['input_key']}"
    if completed_transform:
        name, run_id = context['transform_name'], context['run_id']
        job = sm.describe_transform_job(TransformJobName=name)
        if (job['TransformJobStatus'] != 'Completed' or job['ModelName'] != name
                or job['TransformInput']['DataSource']['S3DataSource']['S3Uri'] != input_uri
                or job['TransformOutput']['S3OutputPath'].rstrip('/') !=
                   f's3://{SETTINGS.bucket}/{batch.OUTPUT_PREFIX}/{name}'):
            raise ValueError('le transform terminé ne correspond pas au contexte préparé')
    else:
        run_id = uuid.uuid4().hex
        name = f"retail-transform-{run_id}"
        batch.ensure_model(sm, name, context["model_image"], context["model_data_url"])
        batch.run_transform(sm, name, name, input_uri)
    forecast_key = f"forecast/runs/{run_id}/forecast.parquet"
    batch.collect_output(s3, rows, context["model_package_version"], name, forecast_key=forecast_key)
    metrics = {key: sum(m[key] for m in context["metrics"].values()) / len(context["metrics"])
               for key in ["test_wape", "baseline_wape", "test_bias"]}
    for field in ["test_rmsle", "test_coverage_80", "test_pinball_p10", "test_pinball_p90", "test_interval_width"]:
        if all(field in m for m in context["metrics"].values()):
            metrics[field] = sum(m[field] for m in context["metrics"].values()) / len(context["metrics"])
    candidate = {**{key: context[key] for key in [
        "history_rows", "origin_date", "curated_prefix", "model_package_arn", "model_data_url",
        "target", "point_statistic", "feature_profile", "active_series", "historical_series"]},
        "metrics": metrics, "forecast_key": forecast_key, "run_id": run_id,
        "serving_image": context['model_image']}
    from infra.aws.inference_outputs import finalize_candidate
    options = {} if generate_ai_report is None else {'generate_ai_report': generate_ai_report}
    candidate = finalize_candidate(s3, candidate, **options)
    prior = {k: v for k, v in active.items() if k != "previous"}
    if publish_result:
        publish(s3, candidate, prior, etag)
    return candidate


def run(mode, evaluated_execution=None, completed_execution=None):
    """Le mensuel entraîne ; le quotidien utilise exclusivement le modèle actif."""
    from infra.sagemaker.launch import _sm_client

    sm, s3 = _sm_client(), s3_client()
    previous, etag = read_active(s3, optional=mode == "training")
    run_id = uuid.uuid4().hex
    recovered_prefix = None
    if mode == "training":
        from infra.sagemaker.pipeline import build_pipeline

        from infra.sagemaker.register import ensure_group
        ensure_group(sm)
        if completed_execution:
            from infra.sagemaker.recovery import completed_training
            package_arn, recovered_prefix = completed_training(sm, s3, completed_execution)
        elif evaluated_execution:
            from infra.sagemaker.recovery import recover_registration
            package_arn = recover_registration(sm, s3, evaluated_execution)
        else:
            pipeline = build_pipeline(SETTINGS.wape_threshold, ",".join(map(str, HORIZONS)))
            pipeline.upsert(role_arn=SETTINGS.role_arn)
            execution_arn = pipeline.start().arn
            wait_pipeline(sm, execution_arn)
            packages = []
            gates = []
            for page in sm.get_paginator("list_pipeline_execution_steps").paginate(
                PipelineExecutionArn=execution_arn
            ):
                gates.extend(step for step in page["PipelineExecutionSteps"] if step["StepName"] == "GateWAPE")
                packages.extend(step["Metadata"]["RegisterModel"]["Arn"]
                                for step in page["PipelineExecutionSteps"]
                                if "RegisterModel" in step.get("Metadata", {}))
            if (len(gates) != 1 or gates[0]["StepStatus"] != "Succeeded"
                    or gates[0].get("Metadata", {}).get("Condition", {}).get("Outcome") != "True"):
                raise RuntimeError("aucune preuve de réussite du gate indépendant")
            if len(packages) != 1:
                raise RuntimeError("version de registre ambiguë pour cette exécution")
            package_arn = packages[0]
    else:
        if (SETTINGS.model_profile == "median_calendar_real_v1"
                and previous.get("feature_profile") != "median_calendar_real_v1"):
            raise ValueError("entraîner d'abord un modèle réel avec retail-csv-training")
        prefix = SETTINGS.curated_prefix
        if prefix == "curated/sales/" and previous.get("curated_prefix"):
            prefix = previous["curated_prefix"]
        context_key = f"inference/runs/{run_id}/context.json"
        prepare_inference(context_key, curated_prefix=prefix)
        forecast_prepared(context_key)
        return
    # Une importation explicite utilise son instantané ; sinon reprendre celui du manifeste.
    prefix = recovered_prefix or SETTINGS.curated_prefix
    if mode != "training" and prefix == "curated/sales/" and previous.get("curated_prefix"):
        prefix = previous["curated_prefix"]
    if prefix == "curated/sales/":
        candidate = run_forecast(sm, s3, package_arn, run_id)
    else:
        candidate = run_forecast(sm, s3, package_arn, run_id, curated_prefix=prefix)
    from infra.aws.inference_outputs import finalize_candidate
    # Tous les résultats annexes sont liés au candidat ; rien ne relit le manifeste actif.
    candidate = finalize_candidate(s3, candidate)
    # Historique borné : conserve le dernier manifeste, sans récursion infinie.
    prior = {k: v for k, v in previous.items() if k != "previous"} if previous else None
    publish(s3, candidate, prior, etag)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["training", "inference"])
    parser.add_argument("--evaluated-execution", default=None)
    parser.add_argument("--completed-execution", default=None)
    args = parser.parse_args(argv)
    if args.evaluated_execution and args.mode != "training":
        parser.error("la reprise concerne uniquement le workflow training")
    if args.completed_execution and (args.mode != 'training' or args.evaluated_execution):
        parser.error('--completed-execution exige training, sans --evaluated-execution')
    run(args.mode, args.evaluated_execution, args.completed_execution)


if __name__ == "__main__":
    main()
