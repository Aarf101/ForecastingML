# Projet 4 — Retail ML Forecasting

Prévisions de ventes J+1 à J+16 sur AWS Learner Lab. Deux entrées sont conservées :
**CSV réel → S3 → Glue** et **Kafka sur EC2 → Firehose → S3 → Glue**.
Le traitement utilise SageMaker Pipelines, une évaluation indépendante, un gate
WAPE, le registre, Batch Transform et un dashboard Streamlit.

## Start here: real sales CSV, AWS console workflow

This route uses **your uploaded data**. It does not generate sales or require
Kafka/Firehose for historical import. Earlier v8 metrics below describe the
synthetic benchmark, not your real dataset.

**One-time deployment**, from the project folder after installing `.[aws,ui]`
and configuring the bucket, LabRole and AWS authentication:

```bash
make aws-workflows-up
```

This installs the CSV importer, ETL, and the two console workflows below. It
starts no data-processing jobs and leaves schedules disabled.

**For each training run, use the AWS console (us-east-1):**

1. S3 → your project bucket → upload the CSV under `uploads/`, for example
   `uploads/sales.csv`.
2. Step Functions → **retail-csv-training** → Start execution. Use this input,
   replacing the bucket name:

   ```json
   {"source": "s3://YOUR_BUCKET/uploads/sales.csv"}
   ```

3. Follow **ImportCSV → RunETL → Lifecycle**. Inside Lifecycle, inspect the
   SageMaker Pipeline for features, training, independent evaluation and the
   WAPE gate. Only a successful full run publishes forecasts.
4. For a later CSV, start **retail-csv-inference** with the same JSON structure.
   Supply updated historical data, including the past observations needed for
   lags; a file containing only the newest day is insufficient. This uses the
   active real-data model without retraining.
5. Open the dashboard on AWS. From a configured terminal outside a notebook
   being created, this command creates the dashboard notebook if absent and
   configures its startup:

   ```bash
   .venv/bin/python -m infra.aws.dashboard_host --create
   ```

   Once `retail-forecast-nb` is InService, open Jupyter and replace `/tree...`
   with `/proxy/8501/`. If an existing notebook is running without this project's
   startup configuration, stop it first using the console, then rerun the command.
   If you already work inside a notebook, you can instead run Streamlit there
   with `--server.address 0.0.0.0 --server.port 8501` and use its `/proxy/8501/`.

Use comma-separated CSV with ISO dates (`YYYY-MM-DD`). The CSV must contain daily sales with **date, store_id, item_id, units** (or mapped
names), one total per series/day. Decimal nonnegative quantities are supported.
Use at least six months of history with sufficient daily coverage for all active
series. Missing dates remain unknown. Optional fields receive documented
fallbacks; no future holiday calendar is invented. Contradictory duplicate daily
records, invalid required values and negative returns are rejected.

For different column names, the execution input can include:

```json
{
  "source": "s3://YOUR_BUCKET/uploads/sales.csv",
  "mapping": "Date=date,Store=store_id,Product=item_id,Sales=units",
  "constants": "category=unknown"
}
```

Each run writes under `real/training/<execution-name>/` or
`real/inference/<execution-name>/`, isolated from old synthetic data. The active
manifest selects both forecasts and their matching history. A failed quality
gate preserves the previous active result; it does not guarantee a real-data
model will pass the existing threshold of 0.45.

Training, Glue and the dashboard notebook incur AWS charges. Stop the notebook
and wait for jobs to finish before ending your lab. Local tests cover this
connection; **a real CSV AWS run still needs validation after upload**.

## Installation et configuration

Python 3.10+ ; lancer les commandes dans `Projet4-Retail-Forecasting`.

```bash
make setup             # seulement les dépendances AWS + dashboard
make env               # crée .env sans écraser un fichier existant
```

Dans `.env`, renseigner `S3_BUCKET`, `SAGEMAKER_ROLE_ARN` et `AWS_REGION`.
Laisser `S3_ENDPOINT_URL=` vide pour AWS. Sur votre ordinateur, configurer les
identifiants temporaires du lab dans `~/.aws/credentials` sous `[lab]` et ajouter
`AWS_PROFILE=lab` à `.env`. Dans un notebook AWS, utiliser son rôle IAM sans
copier de credentials ni configurer de profil. Détails : [accès au lab](docs/learner_lab.md).

Si le bucket n'existe pas encore : `make aws-bucket` le crée sans générer de données.
Sous Windows : [lanceur PowerShell](docs/windows.md).

## Streaming Kafka et Firehose

La machine de streaming reste indépendante de l'import CSV. Les commandes
suivantes créent du calcul facturé ; les règles récurrentes restent désactivées.

```bash
make aws-firehose-up
make kafka-up
make kafka-run
```

Le replay EC2 lit le Parquet canonique `raw/historique/sales.parquet` du bucket.
Il faut y déposer les ventes réelles à rejouer avant `kafka-run` ; aucun générateur
n'est lancé par cette préparation. Le producteur et le pont tournent sur EC2 via
SSM, avec le rôle IAM. L'archive de code est maintenant publiée automatiquement
par le bootstrap Kafka, sans script d'upload séparé.

Ensuite lancer **retail-training** ou **retail-inference** dans Step Functions
avec `{}`. Pour le CSV isolé, utiliser les machines **retail-csv-*** décrites plus
haut. Ne pas confondre leurs préfixes de données.

Arrêter les ressources après démonstration : `make kafka-down`,
`make aws-firehose-down`, `make sagemaker-deploy-down` si un endpoint a été créé,
et arrêter le notebook depuis SageMaker après la fin des jobs.
`make aws-inventory` affiche les ressources SageMaker du projet ;
`make kafka-status` affiche l'EC2 et Kafka.

## Commandes conservées

| Usage | Commande |
|---|---|
| Déployer les workflows CSV et streaming | `make aws-workflows-up` |
| Créer/démarrer le notebook dashboard | `make aws-dashboard-create` |
| Consulter le dashboard depuis ce poste | `make dashboard` |
| KPI Athena sur le lot actif | `make athena` |
| Endpoint de démonstration optionnel | `make sagemaker-deploy` / `make sagemaker-deploy-invoke` |
| HPO optionnel, sans promotion automatique | `make sagemaker-tune` |
| Rapport LLM optionnel | installer `.[llm]`, puis `make brief` |
| Tests hors ligne | installer `.[dev,llm]`, puis `make test` |
| Diagrammes / slides / PDF du rapport | `make diagram` / `make slides` / `make report-final` |

Installer `.[docs]` pour régénérer les livrables.

Les dépendances sont déclarées uniquement dans `pyproject.toml`. Le petit
`infra/sagemaker/requirements.txt` est le contrat de serving embarqué dans les
artefacts SageMaker ; il reste nécessaire.

Pour le développement local seulement, `make up/down`, `produce/consume`, `e2e`,
`etl`, `data` et `train-quick` restent disponibles. `data` génère une fixture
synthétique ; il n'appartient pas au parcours CSV réel. Le test local d'ingestion
force s3mock et des identifiants factices, sans utiliser le bucket AWS.

## Code et documentation

- `infra/aws/workflows.py` : unique orchestration Step Functions.
- `infra/aws/glue_jobs.py`, `infra/glue/` : import CSV et ETL partagés.
- `infra/sagemaker/` : entraînement, évaluation, publication et serving.
- `src/retail_forecast/` : données, features, modèle, métriques et ingestion Kafka.
- `dashboards/streamlit/app.py` : lecture du manifeste et du lot actif.
- [Parcours console et limites de validation](docs/learner_lab_workflows.md).
- [Architecture détaillée](docs/architecture.md).

## Rendus et preuves historiques

Les deux PDF du sujet, les diagrammes, slides, vidéos, rapports et preuves AWS
sont conservés. Les résultats médiane/Chronos des 26–27 novembre portent sur les
anciens jeux synthétiques et ne décrivent pas la précision d'un CSV réel.
Les lanceurs de ces expériences terminées ont été retirés du code de déploiement.

- [Rapport final historique](docs/rapport_final.md), `output/pdf/rapport_final.pdf`.
- `docs/slides.pptx`, [script oral](docs/soutenance_10min.md), [vidéo](docs/video.md).
- [Migration médiane](docs/median_production.md), [comparaison Chronos](docs/chronos_full_validation.md).
- `docs/evidence/` et `reports/` : preuves et résultats conservés.

La connexion CSV est testée localement. Sa validation dans AWS avec votre fichier
réel reste à effectuer après l'upload. Le nettoyage du dépôt ne modifie aucune
ressource AWS déjà déployée ; déployer le nouveau code pour l'appliquer.
