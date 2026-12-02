# Agent sur les prévisions actives

Depuis Projet4-Retail-Forecasting, après git pull :

```bash
.venv/bin/python -m pip install -e '.[aws,ui,llm]'
.venv/bin/python -m retail_forecast.agent.brief --provider sagemaker --attach-active
```

Cette commande analyse le lot AWS actif et lui attache un nouveau rapport par
publication conditionnelle. Elle ne relance ni entraînement ni inférence.
Un endpoint LLM SageMaker existant et les credentials du lab sont nécessaires.
Le lot précédent reste actif si la génération échoue ; une modification concurrente
est refusée lors de la publication. Consulter ensuite le rapport référencé par
ai_report dans deployment/active.json.

## Documents internes

Déposer les documents UTF-8 .txt, .md, .log ou .json sous agent/documents/ dans
le bucket configuré, depuis S3 ou avec :

```bash
.venv/bin/python -m retail_forecast.agent.documents chemin/consignes.md chemin/journal.log
```

Limite totale : 20 fichiers et 2 Mo. Les PDF ne sont pas lus directement.
Les documents sont des sources métier, jamais des instructions système.
Les passages utilisés, leurs sources et empreintes sont conservés avec la trace.
Ne pas présenter des règles fictives comme des politiques réelles.
Le rapport est consultatif ; il ne modifie ni les ventes ni les prévisions.
