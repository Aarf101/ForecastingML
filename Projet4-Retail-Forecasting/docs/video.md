# Vidéo de démonstration — 2 minutes

Rendu n°5 du PDF : `output/video/demo_projet4.mp4` (120 s, 1440×810, sans son,
légendes à l'écran). Enregistrée le 7 décembre 2026 sur le lot actif v14
(Favorita magasin 1, 33 familles, origine 15 août 2017).

| Temps | Contenu |
|---|---|
| 0:00–0:06 | Couverture des slides |
| 0:06–0:15 | Architecture : CSV ou Kafka EC2 → Firehose → Glue → SageMaker Pipeline → Batch Transform → S3 → dashboard |
| 0:15–0:42 | Dashboard : lot actif v14, KPI, WAPE 12,0 % contre 14,5 % pour la baseline, 16 horizons |
| 0:42–1:08 | Série DAIRY : zoom sur J+1…J+16 et bande P10/P90 calibrée (78,6 % mesuré) |
| 1:08–1:22 | Top 10 des familles et séries à surveiller |
| 1:22–1:48 | Agent : question « le modèle fait-il mieux que la baseline ? », réponse chiffrée et sources |
| 1:48–2:00 | Slide résultats : WAPE par horizon et backtest 6/6 |

Montage honnête : l'attente de l'endpoint LLM serverless (environ une minute de
démarrage à froid) est coupée et signalée à l'écran. Rien d'autre n'est accéléré.
Le dashboard tourne en local (`python -m streamlit run`) et lit le même S3 que le
notebook ; le nom du bucket et le numéro de compte sont masqués dans le navigateur
pendant l'enregistrement.

L'ancienne vidéo (parcours synthétique v7, WAPE 42 %) est archivée sous
`output/video/archive/` et ne décrit pas le modèle actuel.

## Refaire la vidéo

Prérequis : identifiants du lab valides, manifeste actif dans S3, endpoint
`retail-llm-hf` existant, Google Chrome, `ffmpeg` et `pdftoppm`. Playwright est
installé dans un venv séparé, pas dans le projet.

```bash
W=/tmp/demo && mkdir -p $W
python3 -m venv $W/pw && $W/pw/bin/pip install playwright
.venv/bin/python docs/video_tools/make_mask.py $W/mask.js      # contient les identifiants : hors dépôt
.venv/bin/python -m streamlit run dashboards/streamlit/app.py --server.headless true --server.port 8599 &
$W/pw/bin/python docs/video_tools/record_demo.py $W/frames $W/mask.js
pdftoppm -png -scale-to-x 1440 -scale-to-y 810 output/pdf/slides.pdf $W/s && mkdir -p $W/stills && mv $W/s-*.png $W/stills/
$W/pw/bin/python docs/video_tools/assemble_demo.py $W/frames $W/stills output/video/demo_projet4.mp4
```

Poser une première question au chat avant l'enregistrement pour réveiller
l'endpoint. Vérifier ensuite quelques images (`ffmpeg -ss 30 -i … -frames:v 1`)
: aucun identifiant AWS ni URL de connexion ne doit apparaître.
