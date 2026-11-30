# Windows

Python 3.10+ et Git sont nécessaires. Depuis PowerShell, ouvrir le dossier
`ForecastingML\Projet4-Retail-Forecasting`, puis :

```powershell
.\scripts\run.ps1 setup
.\scripts\run.ps1 env
```

Configurer `.env` et les credentials comme décrit dans [l'accès AWS](learner_lab.md).
Les profils AWS sont dans `$HOME\.aws\credentials` sous Windows. Les credentials
installés dans WSL appartiennent à son système Linux et ne sont pas partagés
implicitement avec Python Windows.

```powershell
.\scripts\run.ps1 aws-bucket
.\scripts\run.ps1 aws-workflows-up
.\scripts\run.ps1 aws-dashboard-create
```

Ensuite utiliser S3 et Step Functions dans la console pour le [parcours CSV](learner_lab_workflows.md).
`help` affiche uniquement les tâches maintenues. L'installation par défaut inclut
AWS et le dashboard ; pour les tests et le rapport LLM :

```powershell
.\scripts\run.ps1 setup -Extras 'aws,ui,dev,llm'
.\scripts\run.ps1 test
```

Si PowerShell bloque le lanceur, l'invoquer ponctuellement avec
`powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1 help`.

Sous WSL, suivre le README Linux avec `make` et `.venv/bin/python`.
Les démonstrations locales Docker utilisent `scripts/e2e_ingest.sh` sous WSL ;
le parcours AWS ne dépend pas de Docker ni de Bash sous Windows natif.
