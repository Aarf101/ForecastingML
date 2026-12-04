"""Configuration hermétique des tests : ``.env`` et le shell n'influencent rien.

Ce module est importé par pytest avant les tests, donc avant que
``retail_forecast.config`` construise SETTINGS. python-dotenv ne remplace pas
les variables déjà présentes : les valeurs fixées ici l'emportent sur ``.env``.
Exception assumée à la règle « os.environ uniquement dans config.py ».
"""

import os

_TEST_ENV = {
    "AWS_REGION": "us-east-1",
    "SAGEMAKER_ROLE_ARN": "arn:aws:iam::000000000000:role/LabRole",
    "S3_BUCKET": "test-bucket",
    "S3_ENDPOINT_URL": "",
    "CURATED_PREFIX": "curated/sales/",
    "MODEL_PROFILE": "median_calendar_v1",
    "GENERATE_AI_REPORT": "false",
    "TRAINING_MAX_RUNTIME_SECONDS": "10800",
    "PIPELINE_TIMEOUT_SECONDS": "14400",
    "LIFECYCLE_MAX_RUNTIME_SECONDS": "18000",
    "KAFKA_BOOTSTRAP": "localhost:19092",
    "KAFKA_TOPIC": "sales.events",
    "WAPE_THRESHOLD": "0.30",
    "LLM_PROVIDER": "ollama",
    "LLM_ENDPOINT": "retail-llm-hf",
    "OLLAMA_MODEL": "qwen2.5:3b",
    "OLLAMA_BASE_URL": "http://localhost:11434",
}

# Aucun identifiant ni profil réel ne doit atteindre boto3 pendant les tests.
for _key in ("AWS_PROFILE", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
    os.environ[_key] = ""
os.environ.update(_TEST_ENV)
