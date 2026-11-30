"""Groupe de registre partagé par le pipeline et sa reprise contrôlée."""

from botocore.exceptions import ClientError

GROUP = "retail-forecast-lgbm"


def ensure_group(sm) -> None:
    """Crée le model package group s'il n'existe pas."""
    try:
        sm.describe_model_package_group(ModelPackageGroupName=GROUP)
        print(f"[registry] groupe existant : {GROUP}")
    except ClientError as exc:
        if exc.response['Error']['Code'] != 'ValidationException':
            raise
        sm.create_model_package_group(
            ModelPackageGroupName=GROUP,
            ModelPackageGroupDescription="Prévision de la demande J+1 à J+16 (LightGBM).",
        )
        print(f"[registry] groupe créé : {GROUP}")
