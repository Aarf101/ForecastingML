# Conversation et démonstration accélérée

Ces ajouts ne changent ni entraînement, ni prévisions, ni publication du lot actif.
Ils n'activent aucun horaire. Les copies de présentation sont déployées séparément
des workflows réels.

## Conversation avec le modèle actif

Installer depuis la racine du projet :

```bash
.venv/bin/python -m pip install -e '.[aws,ui,llm]'
```

Le dashboard propose « Discuter avec l’agent des prévisions ». Demander par exemple
« Le modèle est-il meilleur que la baseline ? », puis « Et quelles familles sont
les plus incertaines ? ». Le contexte des derniers échanges est transmis au LLM.
Ouvrir « Observations et sources consultées » sous une réponse pour vérifier les
faits. La conversation porte sur le lot entier, indépendamment des filtres.

La mémoire est limitée à la session Streamlit : six messages au maximum sont
transmis au modèle, douze affichés. « Effacer la conversation » la réinitialise.
Un changement de run à l'actualisation remet également la mémoire à zéro. Aucun
historique de chat n'est publié dans S3.

Le modèle ML est consulté par ses sorties Batch Transform et métriques liées au
manifeste actif, sans nouvelle inférence ML ni réentraînement. L'agent choisit les
outils LangChain, puis choisit la réponse factuelle adaptée à la question et au suivi.
Les phrases et chiffres sont formulés à partir des outils ; le texte libre du LLM
n'est pas retransmis comme un fait. Les catégories couvrent qualité/baseline, volumes,
familles, intervalles, documents, usage et limites ; ce n'est pas un chatbot généraliste.
Il consulte les documents sous agent/documents/ et n'exécute aucune commande métier.
Le backend nécessite un endpoint LLM SageMaker existant ; il ne le crée jamais.
Chaque question entraîne des appels facturables et peut prendre plusieurs minutes
à froid. Vérifier les observations : leur présence ne garantit pas à elle seule
toutes les affirmations sémantiques d'une réponse du LLM.

Lors d'une prochaine session de lab, si l'endpoint a été supprimé :

```bash
.venv/bin/python -m infra.sagemaker.llm_endpoint --create --wait
.venv/bin/python -m infra.aws.dashboard_host
```

Ces commandes démarrent des ressources facturables. Le démarrage du notebook
installe ui,llm. L'actualisation à chaud seule ne remplace pas l'installation des
dépendances sur un ancien environnement ; redémarrer le notebook si nécessaire.

## Replays Step Functions

Les replays sont des SIMULATIONS utilisant de vrais résultats enregistrés. Aucun
job Glue, SageMaker, Kafka ou Firehose n'est appelé. Les états Task deviennent des
états Pass : les icônes changent, mais les noms, choix et connexions du graphe
principal sont conservés. Les sous-workflows réels ne sont pas relancés. Le résultat
final porte presentation_replay=true et l'ARN réel source. Les transitions Step
Functions restent facturables. Aucune prévision fictive n'est créée.

Au prochain lab, copier les ARN de deux exécutions RÉELLES SUCCEEDED (entraînement
complet et inférence avec streaming/agent si souhaité). Ne pas choisir une reprise
d'entraînement seule pour représenter un parcours complet.

```bash
.venv/bin/python -m infra.aws.presentation_replay capture \
  --training-execution 'ARN_COMPLET_EXECUTION_RETAIL_CSV_TRAINING' \
  --inference-execution 'ARN_COMPLET_EXECUTION_RETAIL_CSV_INFERENCE'
```

Lecture seule d'AWS ; écrit sous output/presentation_replay/ : définitions .asl.json,
entrées .input.json, preuves .provenance.json et entrées/sorties réelles par état
.evidence.json. Captures non versionnées ; les résultats correspondent à leur
exécution source, pas au modèle actif qui pourrait avoir changé.

Installer les deux copies sans lancer d'exécution :

```bash
.venv/bin/python -m infra.aws.presentation_replay deploy
```

Seuls retail-presentation-replay-training et retail-presentation-replay-inference
sont créés/mis à jour avec le rôle LabRole configuré. Aucun calcul métier ni
horaire n'est créé. Les vrais workflows restent inchangés.

Dans AWS Console → Step Functions, ouvrir chaque copie, Start execution et coller
son fichier .input.json. Le parcours enregistré termine normalement en quelques
secondes. Une autre entrée ne teste pas un nouveau dataset : les résultats restent
ceux de la capture. Montrer l'indicateur presentation_replay et l'exécution réelle
source à l'oral. Les .evidence.json permettent de consulter les entrées/sorties
originales, sans les présenter comme un nouveau calcul.

Les deux copies, capturées depuis les exécutions réelles v14 du 5 décembre
(entraînement full-history-cqr-20261205-1450, 23 min 57 s ; inférence streaming
infer-v14-20261205-1515, 13 min), ont été revalidées dans AWS le 7 décembre :
0,056 s pour l'entraînement et 0,062 s pour l'inférence. Chaque état reçoit la même
entrée et rend la même sortie que l'exécution source ; le dernier état place la
sortie enregistrée intacte sous recorded_output et ajoute presentation_replay,
notice et source_execution_arn. Le manifeste actif n'a pas été modifié. Voir
docs/evidence/presentation_replay_validation.json.

La conversation a aussi été validée sur le LLM AWS : une question et un suivi,
avec mémoire de session et réponses factuelles bornées. Voir
[preuve](evidence/conversation_validation_summary.json). Le notebook a été arrêté
et l’endpoint temporaire supprimé après le contrôle ; les replays restent disponibles.
