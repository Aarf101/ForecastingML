# Soutenance — Projet 4, Retail ML Forecasting

Durée cible : dix minutes, dont deux minutes de démonstration. Support : `output/pdf/slides.pdf` (`make slides`) — une couverture, six diapositives numérotées et une annexe de secours ; tous les chiffres viennent de `docs/evidence/favorita_2026-12-05.json`, comme le rapport final. Répéter à voix haute avant la présentation.

## 0:00–1:00 · Couverture puis slide 1 — besoin et périmètre

Notre projet prévoit les ventes observées de chaque famille de produits d'un magasin pour chacun des seize prochains jours. Le responsable des achats compare les séries, consulte les familles les plus vendues et examine l'incertitude avant de décider. Le système ne passe pas de commande automatiquement.

Les données sont réelles : le jeu Kaggle « Store Sales » de la chaîne équatorienne Favorita, magasin 1, trente-trois familles, du 1er janvier 2013 au 14 août 2017. La dernière observation date donc d'août 2017 ; les prévisions concernent les seize jours suivants.

Une limite métier est essentielle : les ventes observées ne mesurent pas la demande perdue en cas de rupture. Le modèle ne prétend pas reconstruire cette demande cachée.

## 1:00–2:30 · Slide 2 — architecture et contraintes du lab

Deux parcours Step Functions : l'entraînement mensuel et l'inférence quotidienne. Le CSV déposé sous `uploads/` est importé par Glue ; en mode streaming, le dernier jour est rejoué par un producteur Kafka sur EC2, transporté par Firehose vers S3, puis nettoyé et dédupliqué par Glue en Parquet. SageMaker Pipelines enchaîne features, entraînement, évaluation indépendante et registre ; un Batch Transform produit les prévisions.

Le Learner Lab impose des substitutions documentées : Kafka sur EC2 remplace MSK, refusé par le rôle ; Streamlit remplace QuickSight ; le LLM est un modèle Hugging Face servi par un endpoint SageMaker, car Bedrock est inaccessible. Les horaires EventBridge existent mais restent désactivés pour préserver les crédits ; CloudWatch journalise les erreurs et une alarme signale chaque échec de workflow.

## 2:30–4:00 · Slide 3 — données, prévention des fuites et historique

Les entrées sont des retards et statistiques glissantes calculés avec le seul passé disponible, le calendrier de la date cible et la promotion connue. Stock et rupture sont exclus. Le découpage est temporel et purgé : cinquante-six jours de validation, vingt-huit jours de test.

Deux améliorations mesurées ont fait passer le modèle devant la baseline. D'abord l'historique complet du magasin au lieu d'une seule année : c'est le gain principal, visible sur le graphique en barres. Ensuite une calibration conformal des intervalles : la marge est apprise sur la validation pour que la bande P10–P90 couvre réellement environ quatre-vingts pour cent des ventes. Nous avons aussi testé des arbres plus petits et un retard annuel ; ils faisaient moins bien et ont été écartés.

## 4:00–5:30 · Slide 4 — modèle, publication sûre et agent LLM

LightGBM convient aux données tabulaires, aux retards et aux variables calendaires. Nous entraînons un modèle direct par horizon : pour chaque jour, un booster prédit la médiane et deux boosters quantiles produisent P10 et P90, soit les quarante-huit cases de la grille.

L'évaluation indépendante recharge les poids du modèle et recalcule ses prédictions. Le gate impose un WAPE inférieur ou égal à 0,45 avant l'approbation. Un Batch Transform doit ensuite produire un lot complet et valide ; seulement alors une écriture conditionnelle du manifeste relie version, modèle, métriques et prévisions. En cas d'échec, la version précédente reste active.

L'agent est un graphe LangGraph : le LLM choisit parmi six outils en lecture seule — synthèse, qualité, incertitude, séries, documents et prédiction du modèle actif — dans un budget de sept pas, avec une trace auditable. Il ne peut ni écrire ni lancer de commande. Le rapport produit demande toujours une relecture.

## 5:30–6:00 · Slide 5 — lire les résultats

Sur le test, la version 14 obtient un WAPE de 0,120 contre 0,145 pour la baseline saisonnière, soit environ dix-sept pour cent d'erreur en moins, et elle gagne sur les seize horizons. La bande P10–P90 couvre 78,6 % des ventes, pour un objectif de quatre-vingts, et elle est plus étroite qu'avant. La version précédente, entraînée sur un an, perdait légèrement contre la baseline. Pour vérifier que ce n'est pas un hasard de fenêtre, nous avons rejoué le même entraînement sur six périodes de test, Noël compris : le modèle gagne les six fois, avec un gain moyen de seize et demi pour cent, entre cinq et vingt-six selon la période.

Nous allons maintenant voir l'interface hébergée sur le notebook AWS.

## 6:00–8:00 · Démonstration en direct

Démarrer le notebook `retail-forecast-nb` cinq minutes avant la soutenance (`make aws-dashboard`), ouvrir JupyterLab depuis la console SageMaker du Learner Lab puis le chemin `/proxy/8501/`. Montrer dans l'ordre : la version active v14 et les KPI, une série avec sa bande P10/P90, le WAPE du modèle contre la baseline dans la barre latérale, la liste des séries à surveiller, puis une question au chat de l'agent (« le modèle fait-il mieux que la baseline ? »). Ne pas afficher d'identifiants AWS ni d'URL de connexion temporaire.

Si le lab n'est pas disponible, lire `output/video/demo_projet4.mp4` (2 min, enregistrée le 7 décembre sur le lot actif v14, même parcours) en la commentant, ou passer à l'annexe des slides (capture du dashboard du 6 décembre).

## 8:00–9:00 · Slide 6 — incertitude et limites

La couverture de quatre-vingts pour cent est une moyenne mesurée sur le test, pas une garantie par série ni par jour. Additionner les P90 quotidiens ne donne pas un P90 cumulé. Le modèle couvre un seul magasin ; l'étendre aux cinquante-quatre magasins demanderait un nouvel entraînement et une nouvelle validation. Une décision de stock demanderait aussi les délais d'approvisionnement et les coûts de rupture et de surstock.

## 9:00–10:00 · Slide 6 — conclusion

Les preuves conservées comprennent les exécutions Step Functions d'entraînement et d'inférence, les métriques indépendantes, le manifeste actif, le backtest sur six périodes, la prévision servie à l'agent par l'endpoint du modèle actif et le dashboard vérifié dans un navigateur le 6 décembre, ainsi que les tests hors ligne exécutés par la CI. Le rapport final détaille le pipeline, les services, les hyperparamètres et la logique de l'agent. Merci ; nous répondons à vos questions.
