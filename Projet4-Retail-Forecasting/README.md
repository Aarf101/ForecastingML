# Projet 4 — Retail ML Forecasting (MIT 2026)

Prédiction de la demande de produits : pipeline complet **Kafka EC2 → Firehose DirectPut → S3 → ETL →
SageMaker → prévisions → dashboard**, avec rapport LLM optionnel, selon le sujet n°4 du PDF
`1 Déroulement Cours Projet CL ML 2026.pdf` (« Données de ventes (S3/Kafka),
modèle de prévision dans SageMaker, dashboard dynamique »).

![Architecture](docs/diagrams/architecture.png)

Diagramme détaillé et justifications : **[docs/architecture.md](docs/architecture.md)**.

## Modèle actif : LightGBM médian v8

Le pipeline principal utilise désormais **P50 LightGBM + calendrier cible enrichi**,
avec deux modèles P10/P90 par horizon, soit 48 boosters. La validation AWS
indépendante donne **40,46 % de WAPE**, contre **42,26 % pour v7** et **41,48 %
pour Chronos-2** sur le test historique du même catalogue actif. RMSLE :
**0,5134** ; couverture P10/P90 : **79,22 %** pour 80 % nominal.

Le workflow complet a réussi, **19 200 prévisions** ont été publiées et leurs
valeurs correspondent exactement à l'artefact évalué. v7 reste conservé dans
le manifeste précédent. **224 tests passent** ; notebook arrêté, aucun endpoint,
jobs terminés, horaires désactivés.
Voir [l'intégration](docs/median_production.md) et
[la preuve AWS](docs/evidence/median_aws_integration.json).
Les livrables et preuves v7 ci-dessous décrivent l'état antérieur à cette migration.

**Revue du 19 novembre 2026 :** voir [docs/review.md](docs/review.md) pour les
écarts aux deux PDF, les corrections vérifiées et les limites restantes.
Évaluation AWS indépendante du code corrigé : **WAPE moyen 0,422609** contre
**0,559139** pour la baseline, sur les 16 horizons. Voir
[la preuve JSON](docs/evidence/aws_evaluation.json). Les autres anciennes métriques
ci-dessous précèdent la correction du split et de la baseline.

## Rendu du 26 novembre 2026

Le workflow mensuel complet a réussi sans reprise, avec **v7**, **19 200 prévisions**
et des quantiles **P10/P90** sur les 16 horizons. L’évaluation indépendante mesure
une couverture empirique de **78,3 %**, pour 80 % nominal. Le HPO a terminé ses
six essais sur J+1 ; son objectif est `valid_wape`. **224 tests locaux passent**, dont les contrôles des benchmarks, de l'intégration médiane et des erreurs d'ingestion/orchestration.

- [Rapport final PDF](output/pdf/rapport_final.pdf) et [version texte](docs/rapport_final.md).
- [Diapositives éditables](docs/slides.pptx) et [PDF](output/pdf/slides.pdf).
- [Vidéo de deux minutes](output/video/demo_projet4.mp4).
- [Script de soutenance de dix minutes](docs/soutenance_10min.md).
- [Preuves du 26 novembre](docs/evidence/completion_2026-11-26.json).

Les dates cibles sont relatives au **30 décembre 2024**, dernière observation du
jeu synthétique ; il ne s’agit pas de prévisions commerciales actuelles.
Les anciens rapports ci-dessous sont conservés comme historique.
En fin de test : notebook arrêté, endpoint supprimé, aucun job actif, horaires
désactivés ; données et modèles conservés. Voir [la preuve de nettoyage](docs/evidence/cleanup_2026-11-26.json).

## État d'avancement

| Phase | Contenu | État |
|-------|---------|------|
| 0 | Squelette du repo, config, venv, tests | ✅ |
| 1 | Données : générateur synthétique (schéma compatible M5/Rossmann) | ✅ |
| 2 | Features + métriques + baseline LightGBM locale | ✅ |
| 3a | Ingestion Kafka → S3 (Redpanda + s3mock en local) | ✅ |
| 3b | ETL : nettoyage/dédup → `curated/` Parquet | ✅ Glue exécuté dans AWS |
| 4 | SageMaker : Processing / Training / évaluation / Registry / Batch | ✅ v8 médian actif, P10/P90 et Batch validés ; HPO et endpoint testés avec l'ancienne v7 |
| 5 | Rapport LLM LangChain / Ollama, sans agent autonome | ✅ Génération réelle validée et publiée dans S3 |
| 6 | Dashboard Streamlit | ✅ Hébergé et testé sur le notebook AWS, données S3 actives |
| 7 | Rapport, vidéo 2 min, soutenance | ✅ PDF, slides, vidéo et script livrés ; répétition personnelle restante |

## Workflows AWS Learner Lab

Les nouveaux entraînements utilisent **LightGBM médian + calendrier cible**
(`median_calendar_v1`), avec P10/P90 et compatibilité des anciens artefacts L2.
Voir [l'intégration et sa preuve AWS](docs/median_production.md).

Les corrections du 29 novembre sont testées localement : contrôle des accusés
Kafka, clés de lots uniques, déduplication locale et demande d'arrêt du pipeline
si le pilote échoue pendant l'attente. Le code AWS n'a pas été redéployé à cette
occasion ; actualiser les workflows avec `make aws-workflows-up` à la prochaine
session du lab, puis rafraîchir séparément le dépôt des éventuels workers EC2.

Le parcours corrigé est décrit dans [docs/learner_lab_workflows.md](docs/learner_lab_workflows.md).
`make aws-workflows-up` déploie les workflows mensuel et quotidien, horaires
désactivés. Une première exécution de `retail-training` doit réussir avant
`retail-inference` : le modèle actif et ses prévisions sont publiés ensemble
dans `deployment/active.json`. Les 16 jours J+1 à J+16 sont tous prédits.
Le test réel EventBridge -> Glue -> inférence -> publication a réussi, en
conservant le modèle v6 : [preuves AWS](docs/evidence/aws_workflows.json).
Le notebook `retail-forecast-nb` héberge le dashboard (`/proxy/8501/` depuis
Jupyter). Les horaires récurrents restent désactivés.

## Essai d’un modèle préentraîné

Le benchmark Chronos-2 compare un candidat zero-shot à LightGBM v7 sur les mêmes
couples origine/cible. Le [protocole et les résultats](docs/chronos_benchmark.md)
distinguent cet essai exploratoire du modèle actif. Commande : `make benchmark-chronos`
après installation des dépendances optionnelles et récupération des poids.
Sur les 120 séries appariées : WAPE **41,30 %** pour Chronos-2 contre **42,34 %**
pour LightGBM, soit **2,45 %** de réduction relative d’erreur. Ce résultat est
exploratoire ; Chronos n'a pas été activé à la suite de cet essai.

Le [benchmark complet et la validation AWS](docs/chronos_full_validation.md)
couvrent désormais les **1 200 séries** : WAPE **41,48 %** pour Chronos contre
**42,26 %** pour LightGBM (**1,85 %** de réduction relative). Six jobs AWS ont
terminé et un vrai Batch Transform de **19 200 lignes** a passé les contrôles.
Chronos n'a pas été activé ; le modèle courant est désormais le LightGBM médian v8.
Les ressources de test Chronos sont arrêtées.

## Rapport LLM optionnel

Installer les dépendances avec `.venv/bin/python -m pip install -e '.[llm,aws]'`.
Démarrer `ollama serve`, puis `ollama pull qwen2.5:3b` si le modèle manque.
Configurer `LLM_PROVIDER=ollama` et `OLLAMA_MODEL=qwen2.5:3b`, puis `make brief`.
Le modèle choisit deux recommandations autorisées ; les faits sont calculés et
recopiés sous contrôle d’un schéma JSON, puis validés avant publication dans S3.
Les prévisions et le dashboard fonctionnent sans ce rapport textuel.

## Démarrage rapide

```bash
make setup        # venv .venv + dépendances (CPU)
make env          # .env (S3 local par défaut)
make data         # 876 000 lignes -> data/raw/sales.parquet
make test         # tests locaux, sans Docker ni AWS
make train-quick  # LightGBM sur 20 % des séries (~3 s)
make train        # run complet (1 200 séries, ~40 s sur 11 cœurs)

make up           # Redpanda (Kafka) + console + s3mock (S3)  [docker]
make produce      # 5 000 ventes rejouées dans sales.events
make consume      # micro-lots gzip -> s3://retail-forecast-local/raw/sales/
make e2e          # tout enchaîner + vérifier les objets écrits
make down         # arrêter les conteneurs

make diagram      # régénère docs/diagrams/architecture.{png,svg}
make slides       # régénère docs/slides.pptx (soutenance, 5 slides)
```

**Sous Windows** : `make` n'est pas installé par défaut et les venv utilisent
`.venv\Scripts\`. Utiliser `.\scripts\run.ps1 <tâche>` (PowerShell natif), Git Bash
ou WSL — voir [docs/windows.md](docs/windows.md). Le `Makefile` détecte l'OS tout
seul ; seuls les scripts `.sh` demandent bash.

## Ingestion (Phase 3) — la même API que sur AWS

```
data/raw/sales.parquet ──producer──> topic sales.events ──consumer──> S3 raw/
                                                                            └─ raw/sales/ingest_date=YYYY-MM-DD/batch-*.json.gz
```

| Rôle | Local (Docker) | AWS (Learner Lab) |
|------|----------------|-------------------|
| Bus d'événements | Redpanda `localhost:19092` | Kafka open-source sur EC2 + pont Firehose DirectPut |
| Buffer 60 s | consumer (flush par taille/temps) | Firehose |
| Stockage brut | s3mock `localhost:9090` | S3 |

Sémantique **at-least-once** : le commit Kafka n'a lieu qu'après l'écriture de
l'objet → un crash peut dupliquer un lot, l'ETL déduplique sur
`(store_id, item_id, date)`. Console Kafka : <http://localhost:8080>.

## Résultat historique (avant corrections, horizon 1 jour)

| Modèle | WAPE | RMSE |
|--------|------|------|
| Baseline « même jour de la semaine précédente » | 0.568 | 5.36 |
| **LightGBM global + features** | **0.430** | **4.03** |
| Gain | **−24,3 %** | −24,8 % |

Détail : 732 000 lignes d'entraînement, 67 200 de validation, 33 600 de test
(split temporel, dernier mois = test). Rapport machine :
`reports/local_baseline.json`.

## Structure

```
src/retail_forecast/
  config.py            # tout ce qui change entre local et Learner Lab (.env)
  data/simulate.py     # générateur de ventes (saisonnalité, promos, ruptures)
  features/build.py    # features anti-fuite + split temporel
  evaluate/metrics.py  # WAPE, MAPE, RMSE, pinball loss
  train/train_lgbm.py  # entraînement local = miroir du Training Job SageMaker
  ingest/ agent/       # ingestion et rapport LLM optionnel
infra/sagemaker/        # jobs, pipeline, registre et handler d'inférence
dashboards/streamlit/  # interface de consultation
tests/                 # tests sans service externe
docs/diagrams/         # architecture.py + .png + .svg
docs/architecture.md   # diagramme documenté, décisions, coûts, plan B
```

## Compte AWS (Learner Lab)

Le mode local utilise Redpanda + s3mock. Le parcours SageMaker, Athena et le
dashboard sont aussi déployés et validés dans le compte fourni par l'école : voir
**[docs/learner_lab.md](docs/learner_lab.md)** — enrôlement, démarrage de session,
récupération des identifiants dans le profil `lab`, bascule du `.env`, limites du lab
et réflexes qui protègent le crédit.

## Exposé « idée projet » (5 slides)

- **`docs/slides.pptx`** — prêt à présenter (16:9), généré par `make slides`
- **`docs/slides.md`** — même contenu en Markdown, à copier dans Canva / Google Slides
- **`docs/script.md`** — script parlé mot à mot pour les 3 diapositives de `pres.pdf` (+ questions du jury)

Plan : ① application et besoin · ② architecture AWS · ③ données et features ·
④ fonctionnalités et services · ⑤ preuve de faisabilité et planning.
Chaque slide a des notes d'orateur (onglet « Notes » dans PowerPoint).


## Diagrammes (5 versions, toutes générées par code)

| Version | Fichier | Usage |
|---------|---------|-------|
| Détaillée (8 étapes + notes) | `docs/diagrams/architecture.png` | rapport |
| Intermédiaire (16 blocs, icônes AWS) | `docs/diagrams/architecture_medium.png` | slide / oral |
| **Entraînement** (données → modèle → registre) | `docs/diagrams/architecture_training.png` | slide |
| **Inférence** (registre → prévisions → dashboard) | `docs/diagrams/architecture_inference.png` | slide |
| Simple (7 blocs) | `docs/diagrams/architecture_simple.png` | rappel 10 s |

`make diagram` régénère les cinq. Icônes officielles dans `docs/diagrams/icons/`.

## Choix structurants

1. **Un seul module de features** (`features/build.py`) utilisé en local, dans un
   Processing Job SageMaker ; Glue fournit les ventes curated nettoyées.
2. **Split temporel** et exclusion de `stock_on_hand` / `stockout` (fuites) :
   la question classique en soutenance est traitée d'avance.
3. **WAPE** comme métrique principale, RMSLE et pinball loss. Les quantiles
   P10/P90 sont entraînés, évalués indépendamment et livrés avec v7.
4. **Rapport LLM** via `ollama` ou `sagemaker` ; Bedrock n'est pas implémenté.

## Données

Expérience L1/médiane et calendrier cible : `make benchmark-median`, puis
`.venv/bin/python docs/build_median_report.py`. Le protocole utilise une
réplication synthétique indépendante, sélectionne sur la validation et réserve
les 28 derniers jours pour le témoin et le candidat retenu. Voir
[le protocole et les résultats](docs/median_calendar_benchmark.md).
Cette commande locale ne modifie pas le modèle actif sur AWS.

Par défaut : `retail_forecast.data.simulate` (aucun token requis, 2 ans × 20
magasins × 60 articles, ~3,6 % de ruptures). Pour utiliser un vrai jeu :

```bash
# Kaggle (M5 Walmart / Rossmann) : placer le CSV dans data/raw/ puis
.venv/bin/python -m retail_forecast.data.load --source data/raw/ventes.csv
```

Colonnes attendues : `date, store_id, item_id, category, unit_price, promo,
is_holiday, lead_time_days, stock_on_hand, stockout, units`.
Les lags et fenêtres utilisent les dates calendaires réelles. Les doublons
sont refusés ; un jour absent reste inconnu et ne devient pas une vente nulle.
