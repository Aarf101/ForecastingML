# Architecture — Projet 4 « Retail ML Forecasting »

> Livrable n°3 du rendu (« un diagramme d'architecture AWS clair et documenté »).
> Le diagramme est **généré par code** (donc versionnable et modifiable sans
> outil graphique) : source `docs/diagrams/architecture.py`, régénération avec
> `make diagram`.

![Architecture AWS du pipeline Retail ML Forecasting](diagrams/architecture.png)

Version vectorielle (rapport, zoom sans perte) : [`diagrams/architecture.svg`](diagrams/architecture.svg).

État réellement exécuté et preuves : [rapport final](rapport_final.md) et
[validation du 26 novembre](evidence/completion_2026-11-26.json).
Model Monitor et QuickSight restent des options de la cible, non démontrées.

## 1. Les 8 étapes du pipeline

| # | Étape | Services | Rôle dans le projet |
|---|-------|----------|---------------------|
| ① | Sources | ventes réelles CSV/Parquet, simulateur POS | deux modes d'entrée : backfill historique et flux temps réel |
| ② | Ingestion | topic Kafka `sales.events` (**Redpanda** en local, **Kafka EC2** sur AWS), pont **Firehose DirectPut** | bus d'événements, micro-batch vers le lac de données |
| ③ | Lake & ETL | **S3** `raw/` (JSON.gz) → **Glue ETL** PySpark via Step Functions (clean, dédup, typage) → **S3** `curated/` (Parquet, partitionné store/date) → **DDL Glue/Athena** | zone brute immuable + zone curée requêtable |
| ④ | SageMaker ML | **Processing Job** (features) → **Training Job** (LightGBM global) + **HPO** → **Evaluation / ConditionStep** (WAPE) → **Model Registry** | pipeline reproductible avec porte de qualité |
| ⑤ | Serving | **Endpoint serverless** (temps réel) · **Batch Transform** 16 j → `S3 forecast/` (médiane et P10/P90) · **Model Monitor optionnel** | deux modes de consommation ; surveillance optionnelle |
| ⑥ | Agent LLM | **Agent LangGraph** (6 outils en lecture seule) + LLM **Hugging Face Qwen2.5 sur endpoint SageMaker** (Ollama en local) | rapport optionnel et chat ; budget de pas, trace auditable, aucune action d'écriture |
| ⑦ | Dashboard | **Streamlit** (QuickSight en option « production ») | restitution métier : KPI, historique, prévisions et P10/P90 |
| ⑧ | MLOps transversal | **EventBridge** → **Step Functions / SageMaker Pipelines**, CloudWatch, versioning S3, tags de coût, teardown | industrialisation et maîtrise du budget |

## 2. Flux de données (le récit de la soutenance)

1. Le backfill historique est rejoué dans Kafka (ou chargé directement dans
   `S3 raw/` selon `INGEST_BACKEND`).
2. Kafka alimente Firehose, qui écrit des micro-lots JSON.gz dans `S3 raw/`.
3. Step Functions déclenche le job Glue : nettoyage, déduplication, typage →
   `S3 curated/` en Parquet, catalogué par DDL SQL (requêtable dans Athena).
4. `S3 curated/` est la source du **Processing Job** qui calcule les features
   (lags, moyennes glissantes, calendrier, promos).
5. Le **Training Job** apprend un modèle global LightGBM ; l'**HPO** règle les
   hyperparamètres ; l'étape d'évaluation bloque le pipeline si le WAPE dépasse
   le seuil (`WAPE_THRESHOLD=0.45`). Le HPO exploratoire sur J+1 optimise valid_wape et ne remplace pas automatiquement la référence.
6. Le modèle actif désigné par le manifeste est déployé sur un endpoint
   serverless (`make sagemaker-deploy`, interrogé par l'outil `forecast` de
   l'agent avec `--live-endpoint`) *et* exécuté en Batch Transform quotidien pour produire 16 jours
   de prévisions quantiles dans `S3 forecast/`.
7. L'**agent LangGraph** (`agent/analyst.py`) alterne un nœud `agent`, où le
   LLM SageMaker choisit l'outil suivant, et un nœud `tools` qui exécute des
   outils LangChain en lecture seule : volumes, métriques, intervalles, séries,
   documents internes et prédictions P10/P50/P90 du modèle SageMaker actif.
   L'état du graphe conserve les observations ; un budget de pas borne la boucle.
   Les chiffres viennent des outils, le texte du LLM est validé avant sa
   sauvegarde dans S3, et l'agent n'a aucune action d'écriture.
8. Le **dashboard Streamlit** consulte le manifeste actif et affiche l'historique,
   les prévisions, les quantiles et des filtres. Il ne déclenche pas de réentraînement.

## 3. Décisions de modélisation

| Sujet | Choix | Justification |
|-------|-------|---------------|
| Cible | `units[t + h]`, h = 1…16 (direct multi-horizon) | un modèle par horizon évite la propagation d'erreur du récursif |
| Modèle | LightGBM **global** (catalogue actif), médiane et quantiles | Profil `median_calendar_real_v1` : objectif quantile alpha 0,5 ; P10/P90 calibrés par conformal (CQR) sur la validation ; historique complet du magasin |
| Baseline | dernière date disponible du même jour de semaine que la cible | obligatoire pour prouver l'apport : Favorita magasin 1, v14 AWS **WAPE 0,1199 contre 0,1446 (−17,1 %)** |
| Features | lags 1/7/14/21/28/35, rolling 7/14/28, calendrier origine, promo/prix connus, calendrier cible enrichi (fériés, week-end, limites du mois, cycles annuels) | [Contrat versionné commun au train et au serving](median_production.md), sans prix ni promotion futur observé |
| Anti-fuite | `stock_on_hand` et `stockout` **exclus** ; split **temporel purgé**, dates manquantes inconnues | ce sont des conséquences de la demande (censoring) |
| Métriques | **WAPE** (principale), RMSE, RMSLE, MAPE (hors zéros), pinball P10/P90 et couverture | WAPE reste défini avec des ventes nulles ; le pinball et la couverture évaluent les quantiles, sans garantir une politique de stock |
| HPO | SageMaker Automatic Model Tuning : `num_leaves`, `learning_rate`, `n_estimators` | 6 essais sur J+1, objectif valid_wape ; durée bornée |

Hyperparamètres de départ (identiques en local et dans le Training Job) :
`learning_rate=0.05`, `num_leaves=63`, `min_child_samples=40`,
`subsample=0.8` (`subsample_freq=1`), `colsample_bytree=0.8`, `reg_lambda=1.0`,
`n_estimators=400` avec early stopping (patience 40).

## 4. Rapport LLM optionnel

L'agent LangGraph (`agent/analyst.py`) alterne nœud LLM et nœud outils : le LLM
choisit parmi six outils en lecture seule (synthèse, qualité, incertitude, séries,
documents, prédiction du modèle SageMaker actif), avec un budget de 7 pas et une
trace JSON. Sur AWS, le LLM est Qwen2.5-0.5B-Instruct (Hugging Face) sur un endpoint
SageMaker (`ai_report=true`) ; en local, Ollama. Le rapport est validé puis publié
sous `reports/runs/`. La prévision fonctionne sans LLM ; les recommandations restent à
examiner par un responsable métier.

## 5. Contraintes AWS Learner Lab et plan B

| Contrainte | Impact | Plan B intégré |
|-----------|--------|----------------|
| MSK non autorisé / coûteux | pas de Kafka managé | Redpanda en Docker en local, **Kafka EC2 + pont Firehose DirectPut** côté AWS |
| Bedrock souvent inaccessible | pas de Claude | **Hugging Face (Qwen2.5) sur SageMaker** ou **Ollama** local |
| QuickSight absent du lab | pas de BI managée | **Streamlit** (QuickSight documenté comme option production) |
| `iam:CreateRole` interdit | pas de rôle custom | tout passe par `LabRole` (`SAGEMAKER_ROLE_ARN`) |
| Crédits limités, credentials ~4 h | risque de coupure | endpoint **serverless**, `scripts/teardown.sh`, `max_runtime_in_seconds` |

Le coût dépend des durées réelles de Glue, Processing, Training, HPO et du notebook.
Aucun total non mesuré n'est promis. Les horaires sont désactivés, le notebook est
arrêté et l'endpoint de test supprimé après validation ; S3 et le disque conservé
peuvent continuer à être facturés.

## 6. Source Mermaid (rendu GitHub / VS Code)

```mermaid
flowchart LR
    A1["Ventes réelles CSV/Parquet"] --> B1
    A2["POS event simulator"] --> B1
    B1["Kafka sales.events<br/>Redpanda / Kafka EC2"] --> B2["Pont Firehose DirectPut"]
    B2 --> C1["S3 raw/ JSON.gz"]
    C1 --> C2["Glue ETL clean/dedupe"]
    C2 --> C3["S3 curated/ Parquet"]
    C3 -.-> C4["DDL Glue / Athena"]
    C3 --> D1["Processing Job<br/>features"]
    D1 --> D2["Training Job<br/>LightGBM + HPO"]
    D2 --> D3["Evaluation<br/>WAPE · ConditionStep"]
    D3 --> D4["Model Registry"]
    D4 --> E1["Endpoint serverless"]
    D4 --> E2["Batch Transform 16 j"]
    E2 --> E3["S3 forecast/ médiane·P10·P90 + manifeste"]
    E1 -.-> E4["Model Monitor"]
    E3 --> F1["Agent LangGraph<br/>LLM HF sur SageMaker"]
    F1 --> F3["Weekly brief → S3"]
    E3 -.-> H1["Streamlit dashboard"]
    E3 -.-> H2["QuickSight (option)"]
```

## 7. Régénérer le diagramme

```bash
make diagram          # ou : python3 docs/diagrams/architecture.py
```

Le script ne dépend que de `matplotlib` ; il écrit `architecture.png` (190 dpi)
et `architecture.svg` dans `docs/diagrams/`.

## 8. Équivalents locaux (développement sans AWS)

Le code ne change pas : seules les variables d'environnement changent.

| Brique | AWS | Local (Docker) | Variable |
|--------|-----|----------------|----------|
| Bus d'événements | Kafka EC2 | **Redpanda** (`:19092`) | `KAFKA_BOOTSTRAP` |
| Buffer micro-lot | Firehose | consumer (flush taille/temps) | `--batch-size`, `--flush-seconds` |
| Stockage objet | S3 | **s3mock** (`:9090`) | `S3_ENDPOINT_URL` |
| ETL | Glue (PySpark) | pandas (`etl/build_curated.py`) | — |
| Entraînement | SageMaker Training | LightGBM local | — |
| LLM | Endpoint SageMaker Hugging Face | Ollama | `LLM_PROVIDER` |

Vérifié de bout en bout : 2 000 événements → 4 objets gzip de 500 messages dans
`s3://retail-forecast-local/raw/sales/ingest_date=…/` (`make e2e`).
