# Rapport final - Retail ML Forecasting

Validation AWS du 2026-12-05 (Favorita).

## 1. Besoin et pipeline complet

Un responsable des achats doit savoir, chaque matin, combien chaque rayon d'un magasin va vendre dans les 16 prochains jours, avec une fourchette de risque. L'application prévoit les ventes observées de J+1 à J+16 par couple (magasin, famille de produits) et fournit une médiane P50 et une bande P10/P90. Elle ne passe aucune commande : elle éclaire une décision humaine.

Les données sont réelles : le fichier train.csv du concours Kaggle « Store Sales – Time Series Forecasting » (Corporación Favorita  Équateur). Pour tenir dans le budget du Learner Lab  le parcours utilise le magasin 1 et ses 33 familles  du 2013-01-01 au 2017-08-14  soit 55 539 lignes (date  magasin  famille  ventes  nombre d'articles en promotion). Le même code accepte les 54 magasins : seul le coût change.

Le parcours mensuel (Step Functions retail-csv-training) importe le CSV déposé sous uploads/ avec Glue, rejoue le dernier jour observé dans Kafka sur EC2, le relaie par Firehose vers S3 et vérifie la livraison avant de lancer l'ETL Glue. SageMaker Pipelines calcule alors les features, entraîne, évalue indépendamment, applique le seuil de qualité, inscrit le modèle au registre puis valide un Batch Transform candidat avant de publier le manifeste actif.

Le parcours quotidien (retail-csv-inference) reçoit le CSV du nouveau jour, le fait passer par la même chaîne Kafka → Firehose → Glue, prépare les features sur l'historique actif, lance le Batch Transform du modèle actif puis la finalisation : contrôle qualité, KPI Athena et rapport IA facultatif, avant de remplacer le manifeste par une écriture conditionnelle S3.

## 2. Services AWS et substitutions du Learner Lab

S3 est le lac unique : uploads/, raw/ (JSON.gz Firehose), curated/ (Parquet dédupliqué), modèles, prévisions immuables sous forecast/runs/, qualité, KPI et rapports. Glue (PySpark) assure l'import CSV et l'ETL ; le catalogue Glue et Athena exposent les KPI du lot actif.

SageMaker couvre le cycle ML : Processing (features, évaluation indépendante), Training Job LightGBM, Pipelines avec ConditionStep, Model Registry, Batch Transform pour les 16 horizons et endpoint serverless temps réel (v14 déployé et invoqué le 5 décembre 2026 : P10/P50/P90 identiques au lot Batch Transform). Un HPO SageMaker est disponible mais ne promeut jamais un modèle automatiquement.

Step Functions orchestre chaque parcours : un workflow parent lisible délègue à des sous-workflows synchrones (entrée, Kafka/Firehose, entraînement-publication, finalisation). Les appels Glue, SageMaker et Step Functions réessaient trois fois les erreurs passagères d'API, jamais un job démarré puis en échec. EventBridge déclenche le mensuel (1er du mois, 02:00 UTC) et le quotidien (04:00 UTC) ; les deux règles restent désactivées pour préserver le crédit. CloudWatch reçoit les erreurs des parents et une alarme par parcours. Durées mesurées : entraînement 23,9 min, inférence 13,0 min, essentiellement le démarrage des machines Glue et SageMaker.

Substitutions imposées par le lab : MSK est refusé, Kafka open-source tourne sur EC2 (piloté par SSM) ; Bedrock n'est pas accessible, le LLM Hugging Face est hébergé sur SageMaker comme le prévoit le sujet ; QuickSight est hors lab, le dashboard Streamlit tourne sur un notebook SageMaker. Tous les services passent par l'unique LabRole.

## 3. Modèle et choix des hyperparamètres

Le modèle est un LightGBM global, partagé par toutes les séries, en stratégie directe : un booster par horizon (16), plus deux boosters quantiles P10 et P90 par horizon, soit 48 boosters. La stratégie directe évite d'accumuler les erreurs d'une prévision récursive. L'objectif du point central est la régression quantile à 0,5 (médiane), cohérente avec la métrique WAPE.

Features disponibles à l'origine t uniquement : retards 1/7/14/21/28/35 jours, moyennes et écarts-types glissants 7/14/28 jours, maximum 14 jours, promotion du jour, calendrier de l'origine et de la date cible (jour de semaine, mois, saisonnalité annuelle). Les jours absents restent inconnus et ne sont jamais imputés à zéro. Le découpage est temporel et purgé : test sur les 28 dernières origines, validation sur les 56 précédentes, sans cible qui franchit une frontière.

Hyperparamètres : learning rate 0,05, 63 feuilles, 40 exemples minimum par feuille, sous-échantillonnage 0,8 des lignes et colonnes, régularisation L2 = 1, au plus 400 arbres avec arrêt anticipé après 40 itérations sans gain sur la validation. Des arbres plus petits (15 feuilles, learning rate 0,03) ont été testés : WAPE 0,1302 contre 0,1188, donc rejetés.

Le levier décisif a été l'historique. Le modèle v13 n'avait vu qu'un an (WAPE 0,1459, baseline 0,1446 : pas de gain). Avec tout l'historique du magasin (2013-2017), les arbres apprennent les saisonnalités et les effets de promotion : WAPE 0,1199. Un retard annuel (lag 364) n'apporte rien de plus (WAPE 0,1201) et n'a pas été retenu.

Les quantiles bruts couvraient seulement 70,8% des ventes pour 80 % visé. Une calibration conforme (CQR) calcule sur la validation, pour chaque horizon, la marge qui ramène la couverture au niveau nominal ; elle est stockée dans l'artefact et appliquée au serving comme à l'évaluation indépendante.

## 4. Évaluation et résultats

Sur les 16 horizons, le WAPE moyen test du modèle actif est 0,1199 contre 0,1446 pour la baseline saisonnière (même jour de semaine, dernière valeur connue), soit un gain de 17,1%. Le modèle bat la baseline sur 16 horizons sur 16. RMSLE moyen 0,4004, biais 2,2%.

La bande P10/P90 couvre 78,6% des ventes du test pour 80 % nominal, avec une largeur moyenne de 108,4 unités contre 130,0 pour l'ancien modèle : plus juste et plus étroite. Une couverture moyenne n'est pas une garantie série par série, et on ne somme pas des P90 quotidiens pour obtenir un P90 cumulé.

Robustesse — backtest à origines glissantes (infra/sagemaker/backtest.py) : le même entraînement est rejoué sur 6 fenêtres de test de 28 jours espacées de huit semaines, de novembre 2016 à août 2017, période de Noël comprise. Le modèle bat la baseline sur 6 plis sur 6 : WAPE moyen 0,161 ± 0,044 contre 0,193 ± 0,054, gain moyen 16,5% (de 4,9% à 25,6%). Couverture P10/P90 moyenne 79,1%. Le pli le plus faible (fin 2017-02-27, 14 horizons gagnés sur 16) montre que l'avance sur la baseline varie selon la période.

L'étape Processing d'évaluation recharge les boosters et recalcule WAPE, RMSLE, couverture et pinball loss sur ses propres features ; le seuil (WAPE moyen ≤ 0,45) n'approuve que si ce recalcul est complet. La publication du manifeste deployment/active.json est conditionnelle (IfMatch) : une exécution concurrente ou une sortie invalide laisse l'ancien modèle actif.

Dernière vérification dans le lab (2026-12-05) : entraînement full-history-cqr-20261205-1450 SUCCEEDED, modèle v14 approuvé ; inférence infer-v14-20261205-1515 SUCCEEDED, 528 prévisions (33 séries × 16 jours) à partir du 2017-08-15, contrôle qualité PASSED.

## 5. Intégration du LLM et de l’agent

Le LLM ne calcule aucune prévision. L'agent est un graphe LangGraph à deux nœuds (agent ⇄ outils) : le LLM choisit parmi six outils LangChain en lecture seule — volumes par horizon, qualité du lot, largeurs P10/P90, séries principales, recherche dans les documents et journaux internes, et prévision P10/P50/P90 d'une série demandée en temps réel à l'endpoint SageMaker du modèle actif (option --live-endpoint), avec repli tracé sur le lot Batch Transform si l'endpoint est absent. Exécution du 6 décembre 2026 avec le LLM du lab : prévision servie par l'endpoint (source « endpoint »), trace dans docs/evidence/agent_live_2026-12-06.*.

Le graphe est borné (7 pas, limite de récursion), chaque appel d'outil est validé et tracé, et le rapport final ne peut citer que des chiffres présents dans les observations. Aucune action d'écriture ni commande n'est exposée. La trace JSON accompagne le rapport pour l'audit.

Le modèle de langage est Qwen2.5-0.5B-Instruct servi par le conteneur Hugging Face sur un endpoint SageMaker (Bedrock inaccessible). Dans le parcours quotidien, ai_report=true produit le rapport avant publication ; l'endpoint n'est jamais créé implicitement, ce qui maîtrise le coût. En local, le même graphe fonctionne avec Ollama.

## 6. Dashboard, exploitation et limites

Le dashboard Streamlit, hébergé sur le notebook SageMaker, lit le manifeste actif : prévu vs réalisé, bande P10/P90, signaux de dérive, liste des risques de rupture, KPI Athena, version du modèle, et un chat qui interroge l'agent sur le lot affiché. Vérifié dans un navigateur le 6 décembre 2026 sur le lot v14 (capture docs/evidence/dashboard_2026-12-06.png).

Reproduction : make setup, make aws-workflows-up, dépôt du CSV sous uploads/, puis exécution de retail-csv-training et retail-csv-inference depuis la console. La suite de 356 tests tourne sans AWS, Docker ni Kafka réels.

Limites : un seul magasin pour le budget ; la cible est la vente observée, pas la demande perdue pendant les ruptures ; les jours fériés équatoriens ne sont pas encore fournis au modèle ; Model Monitor n'est pas déployé ; le petit LLM impose un rapport court et vérifié. Après la démonstration, il faut arrêter l'instance EC2 Kafka, le notebook et tout endpoint.
