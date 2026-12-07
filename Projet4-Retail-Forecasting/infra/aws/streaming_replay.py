"""Relie l'historique importé au vrai transport Kafka → Firehose → S3.

Le dernier jour observé est rejoué comme flux de caisse. Les autres jours restent
l'historique ; aucune vente future ni quantité artificielle n'est créée.
"""

import argparse
import gzip
import io
import json
import logging
import shlex
import time
import uuid

import pandas as pd

from retail_forecast.config import SETTINGS
from retail_forecast.ingest.storage import s3_client

logger = logging.getLogger(__name__)


def latest_sales(client, history, *, require_single_day=False):
    """Ne conserve que le dernier jour global, même sur plusieurs partitions.

    Un delta d'inférence doit représenter une seule journée observée. Refuser
    plusieurs jours évite de perdre silencieusement les plus anciens lors du
    replay Kafka, qui transporte volontairement le dernier jour du CSV.
    """
    root = f"s3://{SETTINGS.bucket}/"
    if not history.startswith(root + "real/"):
        raise ValueError("historique réel du bucket du projet requis")
    latest = pd.DataFrame()
    min_date = max_date = None
    for page in client.get_paginator("list_objects_v2").paginate(
        Bucket=SETTINGS.bucket, Prefix=history[len(root):]
    ):
        for obj in page.get("Contents", []):
            if not obj["Key"].endswith(".parquet"):
                continue
            data = client.get_object(Bucket=SETTINGS.bucket, Key=obj["Key"])["Body"].read()
            frame = pd.read_parquet(io.BytesIO(data))
            if frame.empty:
                continue
            frame["date"] = pd.to_datetime(frame["date"])
            file_min, file_max = frame.date.min(), frame.date.max()
            min_date = file_min if min_date is None else min(min_date, file_min)
            max_date = file_max if max_date is None else max(max_date, file_max)
            frame = frame.loc[frame.date == frame.date.max()]
            latest = pd.concat([latest, frame], ignore_index=True)
            latest = latest.loc[latest.date == latest.date.max()]
    if latest.empty:
        raise ValueError("historique Parquet vide : aucun replay possible")
    if require_single_day and min_date != max_date:
        raise ValueError("le delta d'inférence doit contenir exactement une journée de ventes")
    return latest.reset_index(drop=True)


def signature(record):
    """Compare tout le contenu métier ; les réceptions dupliquées sont admises."""
    return json.dumps({k: v for k, v in record.items() if k != "event_time"},
                      sort_keys=True, ensure_ascii=False, allow_nan=False)


def wait_delivery(client, prefix, expected, timeout=600, poll=3):
    """Attend les événements effectivement livrés par Firehose, pas seulement acceptés."""
    deadline = time.monotonic() + timeout
    seen_keys, delivered = set(), set()
    while True:
        for page in client.get_paginator("list_objects_v2").paginate(
            Bucket=SETTINGS.bucket, Prefix=prefix
        ):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key in seen_keys or not obj.get("Size", 0):
                    continue
                body = client.get_object(Bucket=SETTINGS.bucket, Key=key)["Body"].read()
                if body.startswith(b"\x1f\x8b"):
                    body = gzip.decompress(body)
                received = {signature(json.loads(line)) for line in body.splitlines() if line.strip()}
                if received - expected:
                    raise ValueError("Firehose contient des événements étrangers au replay isolé")
                delivered.update(received)
                seen_keys.add(key)
        if delivered == expected:
            return {"events": len(delivered), "objects": sorted(seen_keys)}
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Firehose : {len(delivered)}/{len(expected)} événements livrés")
        time.sleep(poll)


def worker(history, output, *, require_single_day=False):
    """Sur EC2 : produit, transporte, vérifie la livraison puis supprime le stream temporaire."""
    import boto3
    from infra.aws import firehose_direct
    from retail_forecast.ingest import producer, kafka_to_firehose as bridge

    if not output.startswith("real/") or not output.endswith("/raw/sales/"):
        raise ValueError("préfixe de livraison isolé requis")
    client = s3_client()
    frame = (latest_sales(client, history, require_single_day=True)
             if require_single_day else latest_sales(client, history))
    expected = {signature(producer.record_from_row(row)) for row in frame.to_dict("records")}
    run_id = uuid.uuid4().hex
    topic, stream = "retail-replay-" + run_id, "retail-replay-" + run_id
    firehose = boto3.client("firehose", region_name=SETTINGS.region)
    # UUID neuf : aucun stream existant n'est réutilisé ni reconfiguré.
    try:
        firehose_direct.ensure(firehose, stream, output)
        producer.produce(frame, topic, "localhost:9092")
        consumer = bridge.build_consumer("localhost:9092", topic, topic)
        try:
            stats = bridge.run(consumer, firehose, stream, max_messages=len(frame))
        finally:
            consumer.close()
        if stats.sent != len(frame):
            raise RuntimeError(f"Kafka/Firehose : {stats.sent}/{len(frame)} accusés")
        proof = wait_delivery(client, output, expected)
        proof.update({"topic": topic, "stream": stream, "history": history,
                      "date": frame.date.max().strftime("%Y-%m-%d"), "status": "DELIVERED"})
        key = output.removesuffix("raw/sales/") + "proof/streaming.json"
        client.put_object(Bucket=SETTINGS.bucket, Key=key,
                          Body=json.dumps(proof).encode(), ContentType="application/json")
        print(json.dumps(proof), flush=True)
    finally:
        # Même en cas d'erreur de livraison, les données déjà reçues restent en S3.
        try:
            firehose_direct.down(firehose, stream)
        except Exception:
            logger.exception("nettoyage Firehose impossible : %s", stream)
        try:
            from kafka.admin import KafkaAdminClient
            admin = KafkaAdminClient(bootstrap_servers="localhost:9092")
            try:
                admin.delete_topics([topic])
            finally:
                admin.close()
        except Exception:
            logger.exception("nettoyage du topic temporaire impossible : %s", topic)


def coordinate(instance_id, history, output, *, require_single_day=False):
    """Sur Processing : attend le replay SSM avant d'autoriser Glue à lire S3."""
    from infra.aws import ec2_kafka

    ec2 = ec2_kafka._ec2()
    instance = ec2.describe_instances(InstanceIds=[instance_id])["Reservations"][0]["Instances"][0]
    if not any(t["Key"] == "Name" and t["Value"] == "retail-kafka" for t in instance.get("Tags", [])):
        raise ValueError("le replay ne peut piloter qu'une instance retail-kafka")
    started_here = instance["State"]["Name"] == "stopped"
    command = shlex.join([
        "python3.11", "-m", "infra.aws.streaming_replay", "--worker",
        "--history", history, "--output", output,
        *( ["--single-day"] if require_single_day else [] )])
    environment = shlex.join([
        "env", "PYTHONPATH=/opt/retail/src:/opt/retail",
        "S3_BUCKET=" + SETTINGS.bucket, "AWS_REGION=" + SETTINGS.region,
        "SAGEMAKER_ROLE_ARN=" + SETTINGS.role_arn, "S3_ENDPOINT_URL="])
    script = "set -eu\ncd /opt/retail\n" + environment + " " + command
    failed = False
    try:
        if started_here:
            ec2.start_instances(InstanceIds=[instance_id])
            ec2.get_waiter("instance_running").wait(InstanceIds=[instance_id])
        ec2_kafka.wait_ssm(instance_id)
        ec2_kafka.wait_kafka(instance_id)
        print(ec2_kafka.run_script(instance_id, script, timeout=1000, label="Kafka → Firehose → S3"))
    except BaseException:
        failed = True
        raise
    finally:
        if started_here:
            try:
                ec2.stop_instances(InstanceIds=[instance_id])
            except Exception:
                if not failed:
                    raise
                logger.exception("arrêt EC2 impossible après échec : %s", instance_id)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance-id")
    parser.add_argument("--history")
    parser.add_argument("--output")
    parser.add_argument("--encoded-request", help="URI JSON encodées en base64 pour SSM")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--single-day", action="store_true",
                        help="refuser un CSV delta qui couvre plusieurs jours")
    args = parser.parse_args(argv)
    if args.encoded_request:
        import base64
        if args.history or args.output:
            parser.error("choisir --encoded-request ou --history/--output")
        request = json.loads(base64.b64decode(args.encoded_request, validate=True))
        args.history, args.output = request['history'], request['output']
    if not args.history or not args.output:
        parser.error("--history et --output requis")
    if args.worker:
        worker(args.history, args.output, require_single_day=args.single_day)
    elif args.instance_id:
        coordinate(args.instance_id, args.history, args.output,
                   require_single_day=args.single_day)
    else:
        parser.error("--instance-id requis hors du worker EC2")


if __name__ == "__main__":
    main()
