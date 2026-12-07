# AGENTS.md — carte du dépôt

Projet 4 : prévision des ventes observées J+1…J+16 sur AWS Learner Lab.
Deux entrées maintenues : CSV réel et Kafka EC2 → Firehose. Lire ce guide avant
les fichiers ; n'ouvrir ensuite que ceux qui concernent la tâche.

## Commandes

| Commande | Usage |
|---|---|
| `make setup` / `make env` | venv AWS + UI et modèle de configuration, sans données générées |
| `make aws-bucket` | créer le bucket absent, chiffré et privé |
| `make aws-workflows-up` | installer les deux jobs Glue et les quatre workflows, horaires désactivés |
| Console `retail-csv-training` / `retail-csv-inference` | importer un CSV réel sous uploads/, entraîner ou prévoir |
| `make aws-firehose-up` / `make kafka-up` / `make kafka-run` | streaming EC2 + Kafka + Firehose |
| `make aws-training-run` / `make aws-inference-run` | workflows de streaming ; pas le parcours CSV isolé |
| `make aws-dashboard-create` | créer le notebook absent et démarrer le dashboard |
| `make aws-inventory` / `make kafka-status` | état SageMaker / EC2 |
| `make athena` / `make brief` | KPI / rapport LLM optionnel |
| `make sagemaker-tune` | HPO optionnel, aucune promotion automatique |
| `python -m infra.sagemaker.backtest` | backtest local à origines glissantes (preuve docs/evidence/backtest_*.json) |
| `make sagemaker-deploy[-invoke\|-down]` | endpoint serverless du modèle actif ; `brief --live-endpoint` le fait interroger par l'agent |
| `make test` | tests hors ligne ; installer .[dev,llm] |
| `make diagram` / `make slides` / `make report-final` | livrables, installer .[docs] ; slides et rapport en LuaLaTeX (`docs/build_latex.py`, thème `docs/latex/rayon.sty`) |
| `make up/down`, `produce/consume`, `e2e`, `etl`, `data`, `train-quick` | développement local uniquement |

Utiliser **`.venv/bin/python`**, jamais le Python système pour le code du projet.
Sous Windows : `scripts/run.ps1`. Dépendances : **pyproject.toml**, seule source
pour l'installation ; infra/sagemaker/requirements.txt reste le contrat de serving
embarqué dans les artefacts, pas un doublon de dépendances de développement.

## Carte du code

- `src/retail_forecast/config.py` : SETTINGS et seul accès à os.environ.
- `data/load.py` : import canonique ; `data/simulate.py` : fixtures de tests/dev.
- `features/build.py` : lags, rolling, calendrier, catalogue actif, split purgé.
- `features/target_calendar.py`, `train/profiles.py` : profils versionnés et calendrier cible.
- `train/train_lgbm.py` : paramètres/fit partagés et entraînement local.
- `evaluate/metrics.py` : métriques WAPE, RMSLE, biais et quantiles.
- `ingest/` : producteur, consumer local, pont Kafka/Firehose et stockage.
- `etl/build_curated.py` : miroir pandas de la déduplication Glue.
- `agent/analyst.py` : agent LangGraph (nœuds agent ⇄ tools), outils LangChain en lecture seule.
- `agent/brief.py`, `agent/conversation.py` : rapport optionnel et chat, Ollama ou SageMaker.
- `infra/aws/workflows.py` : unique orchestrateur maintenu et archive en liste blanche.
- `infra/aws/workflow_layout.py` : découpe chaque parcours CSV en parent + enfants
  (`-input`, `-kafka-firehose`, `-training-publication`, `-finalization`) et ajoute
  les Retry bornés aux erreurs API passagères ; `replay_states.py` : états SSM
  du replay Kafka et de la finalisation exécutée sur l'hôte EC2.
- `infra/sagemaker/prepared_images.py`, `Dockerfile.{processing,serving}` : images
  préparées optionnelles (PROCESSING_IMAGE_URI / SERVING_IMAGE_URI).
- `infra/aws/glue_jobs.py`, `infra/glue/` : import CSV et ETL.
- `infra/aws/ec2_kafka.py`, `firehose_direct.py` : streaming ; bootstrap partagé avec workflows.
- `infra/aws/streaming_replay.py` : replay du dernier jour réel, preuve Firehose S3 avant Glue.
- `infra/aws/resources.py`, `dashboard_host.py` : bucket/inventaire et notebook dashboard.
- `infra/sagemaker/` : empaquetage, Pipeline, train, évaluation, cycle de publication,
  registre, reprise contrôlée, serving, endpoint et HPO. Aucun second parcours de promotion.
- `infra/aws/inference_outputs.py` : qualité persistante, Athena par candidat, rapport IA optionnel avant publication.
- `infra/athena/setup.py`, `dashboards/streamlit/app.py` : KPI et interface du lot actif.
- `docs/learner_lab_workflows.md` : guide opérationnel, limites et preuves historiques.

## Conventions

- Docstrings/commentaires français ; identifiants anglais ; CLI argparse + main.
- Aucun os.environ hors de config.py. Ne pas réintroduire des credentials dans les archives.
- Exclure stock_on_hand et stockout des features ; cible = ventes observées,
  pas estimation de la demande perdue pendant les ruptures.
- Découpage temporel purgé uniquement. Lags, rolling et cibles calendaires ;
  dates manquantes inconnues, jamais imputées à zéro.
- Tests sans AWS/Docker/Kafka réels. Les adaptateurs pandas des tests Glue ne
  remplacent pas une validation dans le runtime Spark/AWS.
- Petites modifications ciblées ; ne jamais modifier .env ou les données de l'utilisateur
  lors d'un nettoyage. Le nettoyage du dépôt n'arrête ni ne supprime les ressources AWS.

## Profils et données

Le parcours réel utilise `median_calendar_real_v1` (P50 et P10/P90, sans jours
fériés du simulateur). Les profils `median_calendar_v1` et `legacy_l2` sont
conservés pour relire les anciens artefacts, pas comme parcours concurrents.

CSV → ImportCSV → RunETL → Lifecycle. Chaque exécution écrit dans
`real/<mode>/<nom-exécution>/` et transmet ce préfixe au Pipeline
et au Batch Transform. L'inférence CSV exige un modèle réel déjà actif et un
historique suffisant ; les quatre champs obligatoires sont date/store/item/units.
Déployer avec `python -m infra.aws.workflows up --with-streaming` pour préparer
Kafka EC2, puis `streaming: true` dans le JSON console : ImportCSV → ReplayKafka
→ StreamingETL → Lifecycle. Firehose par run, livraison isolée vérifiée en S3,
preuve `proof/streaming.json`. Dernier jour observé rejoué, pas de nouvelles ventes.
Stream/topic temporaires nettoyés ; EC2 à terminer après démo. Aucun nouveau
test AWS pour cette connexion à ce stade.
Les replays identiques passent ; des dernières versions contradictoires sont
refusées avant écriture. Les quantités décimales réelles sont conservées.

La publication conditionnelle de `deployment/active.json` lie modèle, prévisions,
métriques et historique. Ne jamais sélectionner simplement le dernier Approved.
Conserver le précédent si échec ; les sorties sont immuables dans forecast/runs/.

## Périmètre et preuves

Kafka open-source remplace MSK refusé ; Streamlit remplace QuickSight. L'agent LLM
est un graphe LangGraph borné : le LLM choisit les outils (volumes, qualité,
intervalles, séries, documents, prédictions du modèle SageMaker actif), sans
action d'écriture ni commande ; budget de pas et trace auditable. Le PDF autorise Hugging Face/OpenLLM sur
SageMaker si Bedrock est inaccessible ; Ollama est le backend local historique.

Dernière validation AWS (5 décembre 2026) : Favorita magasin 1 (33 familles,
historique 2013-01-01 → 2017-08-14), modèle v14 avec P10/P90 calibrés (CQR) :
WAPE 0,1199 contre 0,1446 baseline, couverture 78,6 %. Entraînement et inférence
CSV (streaming) réussis ; endpoint serverless v14 invoqué (P10/P50/P90 identiques au
Batch Transform) ; voir docs/evidence/favorita_2026-12-05.json. Backtest 6 plis
(nov. 2016 → août 2017) : 6/6 plis gagnés, gain moyen 16,5 % (4,9 % à 25,6 %).
Le 6 décembre : agent `--live-endpoint` servi par l'endpoint (docs/evidence/agent_live_2026-12-06.*)
et dashboard vérifié au navigateur sur le notebook (docs/evidence/dashboard_2026-12-06.png). CI GitHub Actions :
`../.github/workflows/tests.yml` (tests hors ligne). Ne pas
affirmer un état AWS courant sans contrôle. Ancienne référence synthétique v8 :
docs/evidence/median_aws_integration.json.

Les anciens lanceurs Kinesis, orchestrateur Lambda/gate, bootstrap monolithiques,
CloudFormation alternatif et expériences Chronos/médiane terminées ont été retirés.
Conserver les rapports, preuves, PDFs du sujet, slides et vidéos comme archives ;
ne pas les présenter comme mesures sur les futures données réelles.

Pièges : AWS_PROFILE vide est supprimé par config.py ; garder ce comportement.
Kafka-python 3.x reçoit des bytes à décoder. La fin du lab ne remplace pas la
vérification des jobs/instances/endpoints encore actifs.

Glue peut omettre les valeurs CLI vides : les workflows passent __NONE__ pour
MAPPING/SET/SALES_SOURCE absents ; les scripts les reconvertissent en chaîne vide.
Ne pas réintroduire --SET ou --SALES_SOURCE avec une valeur vide dans les jobs.

Inférence complète : finalisation avant CAS du manifeste, qualité JSON sous
quality/runs/, Athena et rapport facultatif sous reports/runs/. Le rapport exige
ai_report=true et un endpoint LLM SageMaker existant ; jamais créé implicitement.
EventBridge quotidien configurable sur retail-csv-inference (--daily-source,
--daily-mapping, --daily-streaming) et mensuel sur retail-csv-training
(--monthly-source, --monthly-mapping, --monthly-streaming), toujours désactivés
au déploiement ; sans source, la règle mensuelle n'a plus de cible. Les parents
CSV journalisent leurs erreurs dans /aws/vendedlogs/states/retail-csv-workflows
(ignoré si LabRole refuse) et ont une alarme CloudWatch `<parcours>-failed` ;
ALERT_EMAIL (optionnel) l'abonne par e-mail au topic SNS `retail-workflow-alerts`. Les anciens
inputs synthétiques ne restent pas sur cette règle. EC2 redémarrée par le replay
uniquement si arrêtée, puis arrêtée si ce replay l'avait démarrée.
Limites configurables TRAINING_MAX_RUNTIME_SECONDS=10800,
PIPELINE_TIMEOUT_SECONDS=14400, LIFECYCLE_MAX_RUNTIME_SECONDS=18000.
