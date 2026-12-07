"""Image, client SageMaker et empaquetage immuable partagés par le pipeline/HPO."""

from __future__ import annotations

import hashlib
import io
import tarfile
import re
from pathlib import Path

from retail_forecast.config import ROOT, SETTINGS

# Image managée SageMaker scikit-learn (us-east-1), publiée par AWS.
IMAGE = (
    "683313688378.dkr.ecr.us-east-1.amazonaws.com/"
    "sagemaker-scikit-learn:1.4-2-py312-cpu-py3"
)

PROGRAM = "train_entry.py"
SOURCEDIR_KEY = "code/sourcedir.tar.gz"
INSTANCE = "ml.m5.large"  # 2 vCPU / 8 Go — le moins cher qui suffit
MAX_RUNTIME = SETTINGS.training_max_runtime_seconds  # 3 h par défaut pour le catalogue Favorita


def immutable_image(uri):
    """Refuse les tags mutables pour les images préparées validées."""
    if not re.fullmatch(r'[a-zA-Z0-9./:_-]+@sha256:[0-9a-f]{64}', uri):
        raise ValueError('image préparée : digest sha256 immuable requis')
    return uri


def _sm_client():
    """Client boto3 SageMaker (S3 et SageMaker ne partagent pas le même client)."""
    import boto3

    kwargs: dict = {"region_name": SETTINGS.region}
    if SETTINGS.s3_access_key:  # uniquement en mode S3 local
        kwargs["aws_access_key_id"] = SETTINGS.s3_access_key
        kwargs["aws_secret_access_key"] = SETTINGS.s3_secret_key
    return boto3.client("sagemaker", **kwargs)


def build_tarball() -> bytes:
    """Empaquette le paquet retail_forecast + le script d'entrée + requirements."""
    src = ROOT / "src" / "retail_forecast"
    entry = Path(__file__).with_name("train_entry.py")
    handler = Path(__file__).with_name("inference.py")
    reqs = Path(__file__).with_name("requirements.txt")

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path in sorted(src.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            tar.add(path, arcname=str(Path("retail_forecast") / path.relative_to(src)))
        tar.add(entry, arcname=PROGRAM)
        tar.add(handler, arcname="inference.py")
        tar.add(reqs, arcname="requirements.txt")
    return buf.getvalue()


def upload_code(client, bucket: str) -> str:
    """Dépose sourcedir.tar.gz dans S3 et renvoie son URI."""
    body = build_tarball()
    key = f"code/{hashlib.sha256(body).hexdigest()}/sourcedir.tar.gz"
    client.put_object(Bucket=bucket, Key=key, Body=body, ContentType="application/gzip")
    uri = f"s3://{bucket}/{key}"
    print(f"[launch] code empaqueté : {len(body) / 1024:.0f} Ko -> {uri}")
    return uri
