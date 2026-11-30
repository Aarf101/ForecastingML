# Démonstration depuis la console AWS

Le guide unique est désormais [Parcours AWS actuels](learner_lab_workflows.md).

Après le déploiement du code :

1. S3 → votre bucket → `uploads/` → uploader le CSV réel.
2. Step Functions → `retail-csv-training` → Start execution :

   ```json
   {"source": "s3://VOTRE_BUCKET/uploads/ventes.csv"}
   ```

3. Observer ImportCSV → RunETL → Lifecycle. Ouvrir le SageMaker Pipeline pour
   les étapes features, training, évaluation et gate.
4. Après SUCCEEDED, ouvrir le dashboard du notebook via `/proxy/8501/`.
5. Pour une nouvelle prévision sans entraînement : `retail-csv-inference`, avec
   un CSV contenant aussi l'historique nécessaire aux lags.

Pour Kafka/Firehose, les machines `retail-training` et `retail-inference`
consomment les préfixes du streaming ; ne pas les confondre avec les machines CSV.
Les règles récurrentes sont désactivées. Les résultats historiques des rapports
ne remplacent pas la validation de votre dataset réel.
