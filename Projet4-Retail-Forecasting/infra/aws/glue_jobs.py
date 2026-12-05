"""Déploiement des deux jobs Glue utilisés par les workflows actuels."""

from pathlib import Path

from retail_forecast.config import SETTINGS

GLUE_JOB = "retail-etl-raw-to-curated"
LOADER_JOB = "retail-load-dataset"


def deploy_glue_job(c: dict, role: str) -> None:
    """Dépose le script Spark dans S3 et crée (ou met à jour) le job Glue."""
    from retail_forecast.ingest.storage import s3_client

    spark_script = Path(__file__).resolve().parents[1] / "glue" / "etl_spark.py"
    key = "code/glue/etl_spark.py"
    s3_client().put_object(
        Bucket=SETTINGS.bucket,
        Key=key,
        Body=spark_script.read_bytes(),
        ContentType="text/x-python",
    )
    script_location = f"s3://{SETTINGS.bucket}/{key}"

    job = {
        "Name": GLUE_JOB,
        "Role": role,
        "Command": {
            "Name": "glueetl",
            "ScriptLocation": script_location,
            "PythonVersion": "3",
        },
        "DefaultArguments": {
            "--BUCKET": SETTINGS.bucket,
            "--job-language": "python",
            "--enable-metrics": "true",
            "--enable-continuous-cloudwatch-log": "true",
        },
        "GlueVersion": "4.0",
        "WorkerType": "G.1X",
        "NumberOfWorkers": 2,  # minimum : c'est ce qui fixe le prix (0,15 $/run)
        "Timeout": 15,
        "MaxRetries": 0,  # un retry doublerait la facture
        "ExecutionProperty": {"MaxConcurrentRuns": 1},
    }

    try:
        c["glue"].get_job(JobName=GLUE_JOB)
        # ``JobUpdate`` n'accepte pas ``Name`` (déjà dans JobName).
        update = {k: v for k, v in job.items() if k != "Name"}
        c["glue"].update_job(JobName=GLUE_JOB, JobUpdate=update)
        print(f"[glue] {GLUE_JOB} mis à jour ({script_location})")
    except c["glue"].exceptions.EntityNotFoundException:
        c["glue"].create_job(**job)
        print(f"[glue] {GLUE_JOB} créé ({script_location})")


def deploy_loader_job(c: dict, role: str) -> None:
    """Déploie le chargeur CSV vers Parquet, sans dépendance Firehose par défaut.

    La source est fournie à chaque exécution ; aucun flux de streaming n'est requis.
    """
    from retail_forecast.ingest.storage import s3_client

    script = Path(__file__).resolve().parents[1] / "glue" / "import_csv.py"
    key = "code/glue/import_csv.py"
    s3_client().put_object(
        Bucket=SETTINGS.bucket,
        Key=key,
        Body=script.read_bytes(),
        ContentType="text/x-python",
    )
    script_location = f"s3://{SETTINGS.bucket}/{key}"

    job = {
        "Name": LOADER_JOB,
        "Role": role,
        "Command": {
            "Name": "glueetl",
            "ScriptLocation": script_location,
            "PythonVersion": "3",
        },
        # ``--SOURCE`` volontairement absent : il doit être fourni à chaque
        # lancement (« Run with parameters »), sinon on ne saurait pas quel
        # dataset est ingéré. Le script échoue alors avec un message explicite.
        "DefaultArguments": {
            "--BUCKET": SETTINGS.bucket,
            "--DATASET": "extrait",
            "--extra-py-files": f"s3://{SETTINGS.bucket}/code/glue/etl_spark.py",
            "--job-language": "python",
            "--enable-metrics": "true",
            "--enable-continuous-cloudwatch-log": "true",
        },
        "GlueVersion": "4.0",
        "WorkerType": "G.1X",
        "NumberOfWorkers": 2,
        "Timeout": 15,
        "MaxRetries": 0,
        "ExecutionProperty": {"MaxConcurrentRuns": 1},
    }

    try:
        c["glue"].get_job(JobName=LOADER_JOB)
        update = {k: v for k, v in job.items() if k != "Name"}
        c["glue"].update_job(JobName=LOADER_JOB, JobUpdate=update)
        print(f"[glue] {LOADER_JOB} mis à jour ({script_location})")
    except c["glue"].exceptions.EntityNotFoundException:
        c["glue"].create_job(**job)
        print(f"[glue] {LOADER_JOB} créé ({script_location})")
