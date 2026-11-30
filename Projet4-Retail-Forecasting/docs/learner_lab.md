# Accès AWS Learner Lab

1. Démarrer le lab dans AWS Academy/Vocareum et attendre la pastille verte.
2. Cliquer AWS pour ouvrir la console ; choisir `us-east-1`.
3. Dans IAM → Roles → LabRole, copier l'ARN du rôle existant.
4. Choisir un nom de bucket S3 unique dans votre compte.
5. Copier `.env.example` vers `.env` et renseigner `S3_BUCKET`,
   `SAGEMAKER_ROLE_ARN` et `AWS_REGION`. Laisser `S3_ENDPOINT_URL=` vide.

Sur votre ordinateur, copier les trois credentials temporaires de AWS Details →
AWS CLI dans `~/.aws/credentials` :

```ini
[lab]
aws_access_key_id = VOTRE_ACCESS_KEY
aws_secret_access_key = VOTRE_SECRET_KEY
aws_session_token = VOTRE_SESSION_TOKEN
```

Ajouter `AWS_PROFILE=lab` dans `.env`. Les trois valeurs doivent provenir de la
même session ; ne pas les committer. Dans un notebook AWS, ne pas copier ces
credentials : utiliser le rôle IAM attaché et laisser AWS_PROFILE absent.

Installation dans le dossier du projet : `make setup`, puis `make env` si `.env`
n'existe pas encore. Vérifier l'identité avec :

```bash
.venv/bin/python -c "from infra.sagemaker.pipeline import _boto_session; print(_boto_session().client('sts').get_caller_identity()['Arn'])"
```

Créer le bucket si nécessaire avec `make aws-bucket`, puis déployer uniquement le
code avec `make aws-workflows-up`. Ces commandes ne génèrent pas de ventes.
La suite se déroule dans la console : [parcours CSV et streaming](learner_lab_workflows.md).

Démarrer un lab ne recrée pas les ressources supprimées dans un autre compte.
Le notebook dashboard peut être créé avec `make aws-dashboard-create` ; il est
facturé tant qu'il reste actif. Surveiller les jobs et arrêter les ressources
avant End Lab ; ne pas compter sur la fin de session comme unique nettoyage.
