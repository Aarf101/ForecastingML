"""Configuration centrale du projet.

Un seul endroit pour tout ce qui change entre la démo locale et l'AWS Learner
Lab (bucket, backend d'ingestion, provider LLM, seuils). Le reste du code ne
fait jamais de ``if os.environ[...]`` éparpillé.

Usage::

    from retail_forecast.config import SETTINGS, RAW_DIR

    print(SETTINGS.s3_uri("raw", "sales"))
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CURATED_DIR = DATA_DIR / "curated"
FORECAST_DIR = DATA_DIR / "forecast"
DOCS_DIR = ROOT / "docs"


def _load_dotenv() -> None:
    """Charge ``.env`` si python-dotenv est installé (optionnel en CI).

    Les variables AWS laissées vides dans ``.env`` sont supprimées : sinon boto3
    reçoit ``AWS_PROFILE=""`` et lève un ``ProfileNotFound``.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - dépendance optionnelle
        return
    load_dotenv(ROOT / ".env")
    for key in ("AWS_PROFILE", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        if os.environ.get(key) == "":
            os.environ.pop(key)


def clear_missing_aws_profile() -> None:
    """Retire la sélection d'un profil dont l'absence a déjà été constatée."""
    os.environ.pop("AWS_PROFILE", None)


@dataclass(frozen=True)
class Settings:
    """Paramètres figés, construits depuis l'environnement."""

    region: str
    role_arn: str
    bucket: str
    profile: str
    s3_endpoint_url: str
    s3_access_key: str
    s3_secret_key: str
    kafka_bootstrap: str
    kafka_topic: str
    wape_threshold: float
    llm_provider: str
    llm_endpoint: str
    ollama_model: str
    ollama_base_url: str
    curated_prefix: str = "curated/sales/"
    model_profile: str = "median_calendar_v1"

    training_max_runtime_seconds: int = 10800
    pipeline_timeout_seconds: int = 14400
    lifecycle_max_runtime_seconds: int = 18000
    generate_ai_report: bool = False
    processing_image_uri: str = ""
    serving_image_uri: str = ""
    alert_email: str = ""

    @classmethod
    def load(cls, env: dict[str, str] | None = None) -> "Settings":
        _load_dotenv()
        e = os.environ if env is None else env
        return cls(
            processing_image_uri=e.get("PROCESSING_IMAGE_URI", ""),
            serving_image_uri=e.get("SERVING_IMAGE_URI", ""),
            alert_email=e.get("ALERT_EMAIL", "").strip(),
            training_max_runtime_seconds=int(e.get("TRAINING_MAX_RUNTIME_SECONDS", "10800")),
            pipeline_timeout_seconds=int(e.get("PIPELINE_TIMEOUT_SECONDS", "14400")),
            lifecycle_max_runtime_seconds=int(e.get("LIFECYCLE_MAX_RUNTIME_SECONDS", "18000")),
            generate_ai_report=e.get("GENERATE_AI_REPORT", "false").lower() == "true",
            curated_prefix=e.get("CURATED_PREFIX", "curated/sales/"),
            model_profile=e.get("MODEL_PROFILE", "median_calendar_v1"),
            region=e.get("AWS_REGION", "us-east-1"),
            role_arn=e.get("SAGEMAKER_ROLE_ARN", ""),
            bucket=e.get("S3_BUCKET", ""),
            profile=e.get("AWS_PROFILE", ""),
            s3_endpoint_url=e.get("S3_ENDPOINT_URL", ""),
            s3_access_key=e.get("AWS_ACCESS_KEY_ID", ""),
            s3_secret_key=e.get("AWS_SECRET_ACCESS_KEY", ""),
            kafka_bootstrap=e.get("KAFKA_BOOTSTRAP", "localhost:19092"),
            kafka_topic=e.get("KAFKA_TOPIC", "sales.events"),
            wape_threshold=float(e.get("WAPE_THRESHOLD", "0.30")),
            llm_provider=e.get("LLM_PROVIDER", "ollama").lower(),
            llm_endpoint=e.get("LLM_ENDPOINT", "retail-llm-hf"),
            ollama_model=e.get("OLLAMA_MODEL", "qwen2.5:3b"),
            ollama_base_url=e.get("OLLAMA_BASE_URL", "http://localhost:11434"),
        )

    # ---- helpers S3 -----------------------------------------------------
    @property
    def is_aws_configured(self) -> bool:
        """Vrai si un bucket est renseigné : bascule les I/O vers S3."""
        return bool(self.bucket)

    def s3_uri(self, *parts: str) -> str:
        """``SETTINGS.s3_uri("raw", "sales")`` -> ``s3://bucket/raw/sales``."""
        if not self.bucket:
            raise ValueError("S3_BUCKET non configuré (voir .env)")
        tail = "/".join(p.strip("/") for p in parts if p)
        return f"s3://{self.bucket}/{tail}" if tail else f"s3://{self.bucket}"


SETTINGS = Settings.load()
