# Départ de zéro dans son propre AWS Learner Lab

Le code est configurable pour un autre compte. Les parcours ont fonctionné dans
le compte de développement ; l'installation complète dans un compte vierge n'a
pas encore été validée. Les autorisations et quotas peuvent différer entre labs.
Utiliser us-east-1 pour suivre le parcours testé. Ne pas copier le .env, les
credentials, le bucket, les images ECR privées ou les ARN d'exécution d'un tiers.

## 1. Préparer le poste et le lab

Démarrer son Learner Lab. Vérifier dans IAM que le rôle fourni LabRole existe et
copier son ARN. Le projet ne demande pas de créer un nouveau rôle : cette action
est souvent interdite dans les labs. Si LabRole est absent, vérifier le type de
lab et ses consignes avant de poursuivre.

Sur Linux, depuis un poste avec Git et Python 3.11 :

```bash
git clone https://github.com/Aarf101/ForecastingML.git
cd ForecastingML/Projet4-Retail-Forecasting
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[aws,ui,llm]'
```

Python 3.10+ est déclaré dans le projet ; Python 3.11 est un choix pour ce guide,
pas une garantie que toutes les futures versions de Python soient compatibles.
Pour Windows, voir [le guide Windows](windows.md).

## 2. Configurer ses propres accès

Sur son poste, copier les trois valeurs temporaires affichées dans AWS Details
du lab dans ~/.aws/credentials, sous un profil dédié :

```ini
[lab]
aws_access_key_id = VOTRE_ACCESS_KEY
aws_secret_access_key = VOTRE_SECRET_KEY
aws_session_token = VOTRE_SESSION_TOKEN
```

Le token de session est obligatoire. Ne pas publier ce fichier ni ces valeurs.
Renouveler les trois valeurs après le redémarrage du lab si elles ont changé.

Copier .env.example en .env si ce fichier n'existe pas encore, puis renseigner :

```dotenv
AWS_REGION=us-east-1
AWS_PROFILE=lab
S3_BUCKET=VOTRE_NOM_DE_BUCKET_UNIQUE
SAGEMAKER_ROLE_ARN=arn:aws:iam::VOTRE_COMPTE:role/LabRole
S3_ENDPOINT_URL=
MODEL_PROFILE=median_calendar_real_v1
LLM_ENDPOINT=retail-llm-hf
```

Choisir un nom de bucket disponible mondialement, en minuscules, par exemple avec
son ID de compte et un suffixe personnel. Si PROCESSING_IMAGE_URI et
SERVING_IMAGE_URI sont présents, les laisser vides pour utiliser les images AWS
par défaut. Les images privées préparées dans un autre compte ne sont pas transférées.

Dans un notebook AWS utilisant son rôle IAM, ne pas recopier de credentials ni
définir AWS_PROFILE=lab : utiliser le rôle attaché à l'environnement.

Vérifier l'identité depuis la racine du projet :

```bash
.venv/bin/python -c "from infra.sagemaker.pipeline import _boto_session; print(_boto_session().client('sts').get_caller_identity()['Arn'])"
```

L'ARN doit appartenir à son propre compte. Corriger les accès avant de continuer
si le token est invalide. Un refus IAM exige de vérifier les autorisations du lab.

## 3. Créer les ressources du parcours complet

```bash
.venv/bin/python -m infra.aws.resources bucket
.venv/bin/python -m infra.aws.workflows up --with-streaming
.venv/bin/python -m infra.sagemaker.llm_endpoint --create --wait
```

Le bucket, les jobs Glue et les workflows sont préparés. Kafka EC2 est créé ou
démarré et le LLM est déployé : ces ressources consomment des crédits. Aucun
entraînement ni Batch Transform n'est lancé par ces commandes. Les horaires
restent désactivés. Ne pas créer de domaine Studio pour ce parcours.

## 4. Fournir les données réelles

Le dépôt n'apporte pas automatiquement un dataset de ventes. Obtenir un CSV réel
avec date, store_id, item_id, units, ou des noms à mapper. Les quantités doivent
être non négatives et les dates au format YYYY-MM-DD. Garder les dates absentes
inconnues ; ne pas les remplir artificiellement avec des ventes nulles.

Préparer deux fichiers pour la même collection de séries :

- train.csv : historique suffisant, au moins six mois avec couverture quotidienne
  adéquate ; un an est préférable pour un petit essai.
- daily_delta.csv : une seule journée observée, strictement après la dernière
  date de train.csv. Cette journée ne doit pas déjà figurer dans train.csv.

La première exécution devra encore vérifier que les données permettent les splits
temporels purgés pour tous les horizons. Les jeux de test sans ventes réelles connues
ne sont pas des deltas d'observations. Favorita utilise store_nbr/family/sales :
ajouter alors le champ JSON
`"mapping": "store_nbr=store_id,family=item_id,sales=units"` aux deux entrées.

Dans S3, téléverser les deux fichiers sous uploads/ dans son propre bucket.

## 5. Exécuter dans la console AWS

Step Functions → retail-csv-training → Start execution :

```json
{
  "source": "s3://VOTRE_BUCKET/uploads/train.csv",
  "streaming": true,
  "ai_report": true
}
```

Attendre la réussite de toute l'exécution. Le passage de training seul ne suffit
pas : la publication du lot doit aussi réussir. Dans S3, ouvrir
deployment/active.json et vérifier origin_date : elle doit être la dernière
journée de train.csv.

Puis Step Functions → retail-csv-inference → Start execution :

```json
{
  "source": "s3://VOTRE_BUCKET/uploads/daily_delta.csv",
  "streaming": true,
  "ai_report": true
}
```

L'inférence charge l'historique actif et y ajoute cette seule journée. Ne jamais
lui fournir tout l'historique. Après publication, ne pas réutiliser ce delta pour
simuler une nouvelle observation : il est maintenant dans l'historique actif.

Un échec du gate qualité ou du rapport demandé conserve le lot actif précédent.
Un autre dataset peut avoir un autre temps d'exécution et échouer au seuil WAPE.

## 6. Ouvrir le dashboard et la conversation

Après la première publication réussie :

```bash
.venv/bin/python -m infra.aws.dashboard_host --create
```

SageMaker AI → Notebook instances → retail-forecast-nb → attendre InService →
Open Jupyter → remplacer /tree... par /proxy/8501/. Le notebook consomme des crédits.
Actualiser les résultats et vérifier origine, modèle, prévisions et rapport.
La conversation nécessite l'endpoint LLM existant ; elle ne le crée pas implicitement.

Les textes métier sont facultatifs : charger ses fichiers UTF-8 txt/md/log/json
sous agent/documents/ dans S3. Ne pas présenter des exemples fictifs comme des
politiques d'entreprise réelles.

Les replays de soutenance doivent être capturés depuis ses propres exécutions
réussies. Les ARN du compte de développement ne sont pas utilisables dans un
autre compte. Voir [conversation et replays](conversation_and_replay.md).

## 7. Fermer la session

Contrôler les jobs, arrêter le notebook et Kafka EC2, supprimer l'endpoint LLM
si inutile et garder les horaires désactivés. Les commandes d'inventaire sont :

```bash
.venv/bin/python -m infra.aws.resources inventory
.venv/bin/python -m infra.aws.ec2_kafka status
```

La fin du timer ne constitue pas une vérification d'arrêt. Les données S3 et
disques conservés peuvent encore engendrer des frais de stockage.
