# Projet 4 — Retail ML Forecasting

**Nouveau compte Learner Lab :** suivre le [guide de départ de zéro](docs/fresh_learner_lab.md).
Le parcours a été exécuté dans le lab de développement ; une installation complète
dans un compte vierge reste à valider.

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
   WAPE gate. Only a successful full run publishes forecasts, after output quality checks,
   Athena KPIs and the optional AI report.
4. For a later daily sales file, start **retail-csv-inference**. Upload a CSV
   containing **only one new observed day**, later than the active model's last
   date, and use the same mapping. This uses the active real-data model without
   retraining; Glue merges the new day with the active curated history.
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
For **training**, use at least six months of history with sufficient daily
coverage for all active series. For **inference**, use a single new observed
day for those same series; the prior history comes from the active snapshot.
Missing dates remain unknown. Optional fields receive documented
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
and wait for jobs to finish before ending your lab. Offline tests cover this route,
and real CSV runs have also succeeded in the development lab. A new account
and a new dataset still require their own validation.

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

## Streaming Kafka et Firehose — depuis le même CSV

Pour démontrer les deux entrées du PDF, préparer une fois Kafka sur EC2 et
redéployer les workflows :

```bash
.venv/bin/python -m infra.aws.workflows up --with-streaming
```

Cette commande crée ou redémarre l'EC2 `retail-kafka`, installe le runtime et
connecte les workflows CSV à son identifiant. **L'EC2 est facturée tant qu'elle
reste active.** Ne pas redéployer pendant une exécution en cours. Un déploiement
sans `--with-streaming` désactive cette option dans les nouvelles définitions.
Les horaires restent désactivés.

Dans Step Functions → `retail-csv-training`, lancer le fichier Favorita avec :

```json
{
  "source": "s3://YOUR_BUCKET/uploads/train.csv",
  "mapping": "store_nbr=store_id,family=item_id,sales=units",
  "streaming": true
}
```

Le workflow training suit **ImportCSV → CheckStreaming → ReplayKafka → StreamingETL →
Lifecycle**. Le dernier jour observé est rejoué depuis le Parquet normalisé,
sans inventer de ventes : Kafka → pont DirectPut → Firehose → S3. Le reste du
CSV fournit l'historique. Il s'agit d'une simulation de flux à partir de ventes
réelles, pas d'un connecteur vers des caisses en direct ni de données futures.

Chaque replay utilise un topic et un stream Firehose uniques ; la livraison va
sous `real/<mode>/<execution>/raw/sales/`. L'étape attend les événements réellement
livrés dans S3, vérifie leur contenu et écrit `proof/streaming.json` avant de
lancer Glue. Glue fusionne ce flux et l'historique du même run ; aucun ancien
préfixe synthétique n'est lu. Les quantités décimales sont conservées. Les doublons
identiques du jour rejoué sont admis par l'ETL.

Le stream Firehose temporaire et le topic sont supprimés après la tentative de
replay ; les données et la preuve restent en S3. L'EC2 est conservée pour les
exécutions suivantes. Un arrêt forcé du worker peut empêcher son nettoyage :
contrôler les streams `retail-replay-*` après une interruption.

Avec `streaming: false` ou sans ce champ, le parcours reste CSV direct.
Après un entraînement réel réussi, l'inférence reçoit un fichier delta d'une
seule journée. Avec `"streaming": true`, son parcours est **ImportCSV →
ReplayKafka → StreamingETL → PrepareInferenceFeatures → BatchInference** : le
CSV ne sert qu'au staging du jour, Kafka/Firehose livre les événements, Glue les
fusionne au snapshot actif, puis Batch Transform prédit J+1 à J+16. Un delta
daté au plus tard comme l'historique actif est refusé.

Les commandes avancées `aws-firehose-up`, `kafka-up/run` et les machines
`retail-training/inference` restent disponibles pour l'ancien replay canonique
`raw/historique/sales.parquet`. Elles ne sont pas nécessaires au parcours console
ci-dessus.

Après démonstration :

```bash
.venv/bin/python -m infra.aws.ec2_kafka down
```

Arrêter aussi le notebook dashboard et tout endpoint optionnel. `make aws-inventory`
affiche les ressources SageMaker ; `make kafka-status` affiche l'EC2 et Kafka.
Le parcours CSV avec Kafka/Firehose a réussi dans le lab de développement.
Cela ne valide pas automatiquement un nouveau compte ou un autre CSV.

## Inférence quotidienne, qualité et rapports

Après un premier entraînement réel **réussi**, `retail-csv-inference` utilise le
modèle actif sans réentraînement. Fournir un CSV delta contenant une seule date
strictement postérieure au dernier jour de l'historique actif ; rejouer le CSV
d'entraînement complet est volontairement refusé.

Pour configurer le parcours quotidien Favorita avec Kafka/Firehose :

Le fichier `daily_delta.csv` doit être remplacé avant chaque passage par une seule
nouvelle journée observée. Une clé fixe ne produit pas de nouvelles ventes.

```bash
.venv/bin/python -m infra.aws.workflows up --with-streaming \
  --daily-source s3://YOUR_BUCKET/uploads/daily_delta.csv \
  --daily-mapping 'store_nbr=store_id,family=item_id,sales=units' \
  --daily-streaming
```

Pour rafraîchir les workflows sans redémarrer une EC2 déjà préparée, remplacer
`--with-streaming` par `--streaming-instance-id i-IDENTIFIANT_KAFKA`. Cette variante
valide l'instance et ne lance aucun calcul ; le replay redémarrera l'EC2 si besoin.

La préparation `--with-streaming` démarre l'EC2 Kafka (facturée). La règle EventBridge
`retail-inference` vise désormais **retail-csv-inference**, avec cette source,
ce mapping et `streaming: true`. Elle reste **DISABLED**. L'activer manuellement
seulement après une exécution validée et avec un budget de lab suffisant.
Sans `--daily-source`, un paramétrage CSV existant est conservé ; si aucun
n'existe, aucune ancienne cible synthétique n'est conservée sur la règle quotidienne.

Quand le replay retrouve une EC2 Kafka arrêtée, il la redémarre puis demande son
arrêt après la tentative. Une instance déjà active reste active. Une instance
terminée exige une nouvelle préparation. Un arrêt brutal du pilote exige un
contrôle manuel des ressources.

Dans `BatchInference`, après Batch Transform et **avant** la publication atomique :

1. Contrôles des 16 horizons par série, dates, nombres de lignes, valeurs finies,
   non négatives, version unique et intervalles ; rapport S3
   `quality/runs/<run_id>/quality.json`.
2. Tables Athena isolées par run et deux KPI : ventes historiques sur 90 jours,
   prévisions par magasin/horizon. Requêtes et résultats sous
   `athena-results/runs/<run_id>/`, synthèse `reports/runs/<run_id>/athena.json`.
3. Rapport IA **facultatif**, demandé par `"ai_report": true` dans le JSON.
   Il invoque uniquement un endpoint SageMaker compatible déjà configuré avec
   `LLM_ENDPOINT`. Aucun endpoint n'est créé automatiquement. Pour le quotidien,
   ajouter `--daily-ai-report` lors de la préparation. Sans cette option, aucun
   appel LLM n'est fait. Résultat : `reports/runs/<run_id>/brief.md`.
4. Publication de `deployment/active.json` avec les clés de tous ces résultats.
   Une erreur de qualité, Athena ou du rapport demandé conserve le lot précédent.

Le dashboard lit le même manifeste et propose les contrôles/KPI/rapport en
téléchargement. Il faut créer/démarrer son notebook séparément ; un run ne
le démarre pas automatiquement et ne le laisse pas consommer des crédits à votre insu.
Les métriques WAPE du rapport sont celles du test historique du modèle,
**pas** une mesure de précision sur des ventes futures encore inconnues.

Les nouveaux jobs autorisent 3 h d'entraînement, 4 h pour le Pipeline et 5 h pour
le pilote Lifecycle (configurables dans `.env.example`). Cela corrige le plafond
explicite d'une heure, sans accélérer le calcul ni garantir son coût final.
Des exécutions réelles avec streaming et rapport ont réussi dans le lab de
développement. Les tests hors ligne ne remplacent pas un contrôle dans un nouveau lab.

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
- `output/pdf/slides.pdf` (LaTeX, `make slides`), [script oral](docs/soutenance_10min.md), [vidéo v14](docs/video.md) `output/video/demo_projet4.mp4` ; ancienne vidéo v7 sous `output/video/archive/`.
- [Migration médiane](docs/median_production.md), [comparaison Chronos](docs/chronos_full_validation.md).
- `docs/evidence/` et `reports/` : preuves et résultats conservés.

Le parcours CSV est testé hors ligne et a été exécuté dans le lab de développement.
Une installation de zéro dans un autre compte n'a pas encore été validée. Le
nettoyage du dépôt ne modifie pas les ressources déjà déployées.

Pour analyser les prévisions déjà actives sans relancer le pipeline, voir le
[guide agent et documents internes](docs/agent_usage.md).

Conversation avec le modèle actif et replays de soutenance :
[guide](docs/conversation_and_replay.md).
