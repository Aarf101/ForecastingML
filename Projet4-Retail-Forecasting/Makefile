# Commandes actuelles : CSV réel et streaming Kafka/Firehose.
ifeq ($(OS),Windows_NT)
  VENV_BIN := .venv/Scripts
  PYTHON ?= python
else
  VENV_BIN := .venv/bin
  PYTHON ?= python3
endif
PY := $(VENV_BIN)/python
EXTRAS ?= aws,ui
SOURCE ?=
DEST ?=
LOCAL_ENV := S3_ENDPOINT_URL=http://localhost:9090 AWS_ACCESS_KEY_ID=test AWS_SECRET_ACCESS_KEY=test AWS_SESSION_TOKEN= AWS_PROFILE= S3_BUCKET=retail-forecast-local

.PHONY: help setup env test clean aws-bucket aws-inventory aws-workflows-up \
 aws-workflows-print aws-workflows-status aws-training-run aws-inference-run \
 aws-dashboard aws-dashboard-create aws-firehose-up aws-firehose-status \
 aws-firehose-down kafka-up kafka-run kafka-status kafka-down ingest-firehose \
 sagemaker-tune sagemaker-deploy sagemaker-deploy-invoke sagemaker-deploy-down \
 athena brief dashboard dataset-info ingest-dataset up down ps logs produce \
 consume e2e etl data train train-quick diagram slides report-final

help:
	@echo "Départ : make setup ; make env ; configurer .env et les credentials"
	@echo "AWS : aws-bucket | aws-workflows-up | aws-dashboard-create | aws-inventory"
	@echo "Console : retail-csv-training / retail-csv-inference, avec source S3 uploads/"
	@echo "Streaming : aws-firehose-up | kafka-up | kafka-run | kafka-status | kafka-down"
	@echo "Workflows streaming : aws-training-run | aws-inference-run | aws-workflows-status"
	@echo "Optionnel : athena | brief | sagemaker-tune | sagemaker-deploy[-invoke|-down]"
	@echo "Développement : test | up/down | produce/consume | etl | data | train-quick"
	@echo "Livrables : diagram | slides | report-final"

setup:
	$(PYTHON) -m venv .venv
	$(PY) -m pip install -e ".[$(EXTRAS)]"

env:
	@test -f .env || cp .env.example .env
	@echo ".env prêt ; renseigner le bucket et LabRole avant les commandes AWS"

test:
	$(PY) -m pytest -q

aws-bucket:
	$(PY) -m infra.aws.resources bucket
aws-inventory:
	$(PY) -m infra.aws.resources inventory
aws-workflows-up:
	$(PY) -m infra.aws.workflows up
aws-workflows-print:
	$(PY) -m infra.aws.workflows print
aws-workflows-status:
	$(PY) -m infra.aws.workflows status --mode training
	$(PY) -m infra.aws.workflows status --mode inference
aws-training-run:
	$(PY) -m infra.aws.workflows run --mode training --wait
aws-inference-run:
	$(PY) -m infra.aws.workflows run --mode inference --wait
aws-dashboard:
	$(PY) -m infra.aws.dashboard_host
aws-dashboard-create:
	$(PY) -m infra.aws.dashboard_host --create

aws-firehose-up:
	$(PY) -m infra.aws.firehose_direct up
aws-firehose-status:
	$(PY) -m infra.aws.firehose_direct status
aws-firehose-down:
	$(PY) -m infra.aws.firehose_direct down
kafka-up:
	$(PY) -m infra.aws.ec2_kafka up --with-deps
kafka-run:
	$(PY) -m infra.aws.ec2_kafka run --limit 20000
kafka-status:
	$(PY) -m infra.aws.ec2_kafka status
kafka-down:
	$(PY) -m infra.aws.ec2_kafka down
ingest-firehose:
	$(PY) -m retail_forecast.ingest.kafka_to_firehose --max-messages 20000

sagemaker-tune:
	$(PY) -m infra.sagemaker.tuning --wait
sagemaker-deploy:
	$(PY) -m infra.sagemaker.deploy up
sagemaker-deploy-invoke:
	$(PY) -m infra.sagemaker.deploy invoke
sagemaker-deploy-down:
	$(PY) -m infra.sagemaker.deploy down
athena:
	$(PY) -m infra.athena.setup
brief:
	$(PY) -m retail_forecast.agent.brief
dashboard:
	$(PY) -m streamlit run dashboards/streamlit/app.py --server.port 8501

dataset-info:
	$(PY) -m retail_forecast.data.load --source "$(SOURCE)"
ingest-dataset:
	$(PY) -m retail_forecast.data.load --source "$(SOURCE)" --out "$(DEST)"

# Outils locaux de développement ; aucun n'est requis pour importer un CSV réel.
up:
	docker compose up -d
down:
	docker compose down
ps:
	docker compose ps
logs:
	docker compose logs --tail=50 -f
produce:
	$(PY) -m retail_forecast.ingest.producer --limit 5000
consume:
	$(LOCAL_ENV) $(PY) -m retail_forecast.ingest.to_s3 --max-messages 5000
e2e:
	bash scripts/e2e_ingest.sh
etl:
	$(LOCAL_ENV) $(PY) -m retail_forecast.etl.build_curated
data:
	$(PY) -m retail_forecast.data.simulate --out data/raw/sales.parquet
train:
	$(PY) -m retail_forecast.train.train_lgbm
train-quick:
	$(PY) -m retail_forecast.train.train_lgbm --sample 0.2 --estimators 200

diagram:
	$(PY) docs/diagrams/architecture.py
	$(PY) docs/diagrams/architecture_simple.py
	$(PY) docs/diagrams/architecture_medium.py
	$(PY) docs/diagrams/architecture_split.py
# Slides et rapport : LuaLaTeX + latexmk (TeX Live ou TinyTeX) ; anciennes versions pptx/reportlab conservées.
slides:
	$(PY) docs/build_latex.py slides
report-final:
	$(PY) docs/build_latex.py report
slides-pptx:
	$(PY) docs/build_slides.py
report-final-reportlab:
	$(PY) docs/build_final_report.py

# Les rapports, preuves et données ne sont jamais effacés par clean.
clean:
	rm -rf .pytest_cache
	find src infra tests -type d -name '__pycache__' -prune -exec rm -rf {} +
