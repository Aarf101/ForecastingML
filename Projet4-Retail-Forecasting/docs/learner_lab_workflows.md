# Parcours AWS actuels

Le seul orchestrateur maintenu est `infra.aws.workflows`. Il déploie deux jobs
Glue et quatre machines Step Functions : les deux parcours CSV réels et les
deux parcours Kafka/Firehose. Les horaires sont désactivés au déploiement.

## Parcours CSV réel depuis la console (30 novembre)

Le déploiement `make aws-workflows-up` installe aussi `retail-load-dataset`,
`retail-csv-training` et `retail-csv-inference`. Chaque parent délègue à des
sous-workflows synchrones visibles dans la console : `-input` (validation),
`-kafka-firehose` (replay, si une EC2 est connectée), `-training-publication`
(entraînement) ou `-finalization` (qualité, Athena, rapport puis publication).
Ils se lancent manuellement ; les horaires EventBridge restent désactivés.
Leur entrée minimale est :

```json
{"source": "s3://VOTRE_BUCKET/uploads/ventes.csv"}
```

Les champs facultatifs `mapping` et `constants` sont des chaînes de paires
séparées par des virgules (`Sales=units`, `item_id=TOTAL`). La source doit être
un CSV dans `uploads/` du bucket configuré. Le CSV représente des totaux
journaliers par magasin/article, pas des transactions à sommer implicitement.
Les enregistrements exactement identiques sont dédupliqués ; des valeurs
contradictoires, des champs obligatoires invalides ou des ventes négatives
font échouer l'import avant écriture. Les ventes décimales sont conservées.
Prévoir au moins six mois d'historique et la couverture journalière des séries
actives ; les dates absentes ne deviennent jamais des ventes nulles.

Pour training, ImportCSV écrit l'historique complet dans
`real/training/<nom-exécution>/raw/historique/`. Pour inference, il écrit
uniquement le delta quotidien dans `real/inference/<nom-exécution>/raw/daily-delta/`.
Le delta doit contenir une date unique strictement postérieure au dernier jour
du manifeste actif. Glue lit alors ce snapshot actif et lui ajoute le delta,
puis écrit un nouveau dossier `curated/sales/` immutable pour le run.
Le Processing pilote transmet ce préfixe au SageMaker Pipeline et au Batch
Transform ; `deployment/active.json` conserve le préfixe avec les prévisions.
Le dashboard relit l'historique de ce même manifeste. L'inférence CSV exige un
modèle actif de profil réel ; le premier entraînement doit donc réussir avant
la première inférence. Elle reçoit la nouvelle journée, pas l'historique complet :
les lags proviennent du snapshot curated actif.

Le profil `median_calendar_real_v1` conserve la régression médiane et les
P10/P90 mais exclut le calendrier des jours fériés du simulateur. Les profils
anciens restent compatibles ; les scores v8 historiques ne mesurent pas les
performances sur le CSV réel. Le gate reste indépendant et garde son seuil.

Pour héberger le dashboard dans un compte neuf :
`python -m infra.aws.dashboard_host --create` crée le notebook absent avec
LabRole et le lifecycle du projet ; cela démarre du calcul facturé. S'il existe
et fonctionne sans lifecycle du projet, l'arrêter d'abord depuis la console.
Attendre InService, ouvrir Jupyter puis `/proxy/8501/`. Depuis un notebook déjà
utilisé comme poste de travail, Streamlit peut aussi être lancé directement
avec `.venv/bin/python -m streamlit run dashboards/streamlit/app.py
--server.address 0.0.0.0 --server.port 8501`.

Après une publication réelle, `make athena` crée/actualise la table historique
`curated_sales_real` sur l'instantané réel actif (ventes FLOAT). Cette actualisation doit être relancée
après une nouvelle publication si les KPI historiques Athena sont utilisés.

Validation : tests locaux avec contrats de services simulés, et entraînement/
évaluation/serving de petits artefacts de test. Aucun CSV réel n'a encore été
fourni ni aucun nouveau job AWS exécuté ; ne pas annoncer une validation cloud
ou des scores réels avant cette exécution. Le rapport de tests est
`reports/cleanup_tests.xml`.

## Parcours streaming

Le producteur sur EC2 rejoue des ventes Parquet canoniques depuis
`raw/historique/sales.parquet`, dans Kafka puis Firehose. Les JSONL gzip arrivent
sous `raw/sales/`. Après livraison, lancer `retail-training` ou `retail-inference`
avec `{}`. Glue lit le flux et l'historique, puis écrit `curated/sales/`.
Les points d'entrée sont `make aws-firehose-up`, `make kafka-up`, `make kafka-run`
et les contrôles `make kafka-status` / `make aws-firehose-status`.

Le chemin CSV ne lit jamais ces préfixes : il garde ses instantanés `real/`.

## Contrat de publication

Le modèle couvre les 16 horizons. L'évaluation indépendante et le gate précèdent
l'inscription, puis un Batch Transform complet et validé précède la publication.
Le manifeste `deployment/active.json` sélectionne l'artefact, le lot et son
historique ; les fichiers précédents restent immuables. La comparaison d'ETag
empêche une publication concurrente d'écraser un autre résultat.

L'inférence quotidienne reprend le modèle actif. Les quantiles P10/P90 sont
vérifiés ; la demande perdue pendant les ruptures n'est pas reconstituée. Les
lags, cibles et splits sont calendaires, sans imputation à zéro des dates absentes.

## Arrêt et coûts

Glue, Training, Processing, Transform, EC2 et le notebook peuvent être facturés.
Attendre la fin des jobs, arrêter l'EC2 et le notebook, supprimer les endpoints
optionnels et garder les horaires désactivés avant End Lab. Le pilote tente
l'arrêt des jobs imbriqués sur interruption Python, mais pas après une destruction
forcée du conteneur : contrôler les jobs restants dans les consoles AWS.

Le nettoyage local n'a exécuté aucun appel AWS. Les ressources des anciens
parcours ne sont pas supprimées automatiquement par une mise à jour du dépôt.

## Preuves antérieures et validation réelle à venir

Le v8 médian a été validé sur les données synthétiques historiques :
[preuve de migration](evidence/median_aws_integration.json),
[workflows antérieurs](evidence/aws_workflows.json),
[inventaire historique](evidence/aws_inventory.json).
Les comparaisons Chronos et médiane restent documentées dans leurs rapports.
Elles ne constituent pas une validation de votre CSV réel.

Les anciennes machines `retail-forecast-pipeline`, Lambda de registre, Kinesis
et leurs lanceurs ne sont plus installés par ce code. Les fichiers d'expériences
terminées sont retirés ; le pipeline, HPO, serving LightGBM, CSV et Kafka restent
maintenus. Le rapport des tests actuels est `reports/cleanup_tests.xml`.

## Replay console Kafka / Firehose avec le CSV réel

Préparer avec `.venv/bin/python -m infra.aws.workflows up --with-streaming`
(EC2 facturée), puis ajouter `"streaming": true` à l'entrée de
`retail-csv-training` ou `retail-csv-inference`. Voir le JSON Favorita et les
instructions de nettoyage dans le README.

Après import du CSV, `ReplayKafka` attend un job Processing qui pilote le replay
sur EC2 via SSM. Le dernier jour observé traverse un topic Kafka unique, le pont
DirectPut et un Firehose temporaire. Les objets S3 sont vérifiés contre les
événements attendus avant le succès de cette étape. Pour training,
`StreamingETL` lit ces objets et l'historique isolé du même run, puis
`Lifecycle` entraîne/prévoit et publie. Pour inference, Glue lit les objets
Firehose et le snapshot du manifeste actif, puis les états explicites
`PrepareInferenceFeatures` et `BatchInference` préparent les lags et exécutent
Batch Transform sans réentraîner le modèle.
Preuve : `real/<mode>/<execution>/proof/streaming.json`.

Il s'agit de transport simulé de ventes observées ; aucun nouveau jour n'est
inventé. Le flux n'est pas une source temps réel externe. Les topics et streams
temporaires sont nettoyés ; l'EC2 doit être terminée après démonstration. En cas
d'arrêt brutal, contrôler aussi les streams `retail-replay-*`. Cette connexion
n'a pas encore été exécutée dans AWS ; les preuves historiques ne la valident pas.

## Finalisation de l'inférence

Le pilote exécute désormais, avant la publication : contrôles de sorties et
rapport qualité persistant → KPI Athena du candidat → rapport SageMaker optionnel.
Les tables et rapports sont propres au run ; aucune branche ne relit un manifeste
actif potentiellement modifié. Le dashboard expose les artefacts du même instantané.
Les erreurs d'une branche requise empêchent le changement de `active.json`.

La règle quotidienne peut être configurée sur `retail-csv-inference` avec
`--daily-source`, `--daily-mapping` et `--daily-streaming` (voir README). Elle reste
désactivée. La règle mensuelle `retail-training` se configure de même sur
`retail-csv-training` avec `--monthly-source` et `--monthly-mapping` ; sans source,
elle reste sans cible. Les erreurs des parents sont journalisées dans CloudWatch
Logs (`/aws/vendedlogs/states/retail-csv-workflows`) et une alarme
`retail-csv-<mode>-failed` passe en ALARM dès qu'une exécution échoue.
Les tâches Glue, SageMaker et sous-workflows retentent jusqu'à 3 fois les
erreurs d'API passagères (quota, limitation), jamais un job démarré puis en échec.
Le CSV doit être actualisé par l'utilisateur ; l'orchestration ne peut
inventer de nouvelles ventes. Les limites 3 h/4 h/5 h des nouveaux jobs sont
indépendantes des limites par défaut du service AWS.

Vérification du 30 novembre : import réel Favorita, replay Kafka/Firehose et ETL
terminés dans le lab, préparation des features réussie, entraînement interrompu
sur demande avant achèvement. Aucun manifeste réel actif dans le nouveau bucket.
La finalisation complète, Athena/rapport et l'inférence réelle restent à valider
après déploiement de ces changements ; ne pas les déclarer validés en AWS.
