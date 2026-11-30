"""Job Glue (PySpark) — raw/ -> curated/ : version managée de l'ETL local.

À coller dans Glue Studio (onglet *Script*) ou à déposer dans S3 puis à
référencer depuis la console.

Sources lues (les deux, si présentes) :
  * ``s3://<bucket>/raw/sales/``        micro-lots gzip JSONL produits par le
    consumer Kafka (``to_s3.py``) — un fichier = un flush de 500 événements ;
  * ``s3://<bucket>/raw/historique/``   Parquet historique (rejeu initial).

Ce script fait exactement ce que fait ``retail_forecast.etl.build_curated`` :
déduplication sur (store_id, item_id, date) en gardant la **dernière réception**
(event_time le plus récent), typage, tri, écriture Parquet snappy. Il tourne sur
des DPU Glue, donc il est facturé à la minute (0,44 $/DPU-h, minimum 10 min).

Paramètres de job attendus : ``--BUCKET`` (obligatoire), ``--TARGET`` (optionnel,
défaut ``curated/sales/`` — le dossier lu par le Training Job ; le Parquet
historique reste disponible dans ``raw/historique/`` pour reconstruire un
``curated/`` propre avec ``make etl``).

Pour l'inférence quotidienne, ``--BASE_ACTIVE true`` ajoute l'historique
curated référencé par ``deployment/active.json`` aux seuls nouveaux événements
livrés par Firehose. Le CSV importé sert alors exclusivement de zone de
staging/replay : il ne remplace jamais l'historique du modèle actif.
"""

import sys

from awsglue.context import GlueContext
from awsglue.job import Job
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from pyspark.sql import Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    FloatType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

# Schéma cible commun aux deux sources : un lot JSONL et une ligne Parquet
# n'ont pas les mêmes types (date texte vs timestamp, event_time absent de
# l'historique). On aligne tout avant l'union, sinon Spark lève
# AnalysisException sur un type incompatible.
SCHEMA = {
    "date": "timestamp",
    "store_id": "string",
    "item_id": "string",
    "category": "string",
    "unit_price": "float",
    "promo": "int",
    "is_holiday": "int",
    "lead_time_days": "int",
    "stock_on_hand": "int",
    "stockout": "int",
    "units": "int",
    "event_time": "timestamp",
}

def resolve_args(argv):
    """Résout TARGET uniquement lorsqu'il est fourni, sinon garde le défaut."""
    # Glue peut omettre le jeton vide après un paramètre optionnel.
    # Une sentinelle non vide traverse son lanceur, puis redevient chaîne vide.
    argv = list(argv)
    optional_empty = ('SALES_SOURCE',)
    for index, token in enumerate(argv):
        if token in {"--" + name for name in optional_empty}:
            if index + 1 == len(argv) or argv[index + 1].startswith("--"):
                argv[index] = token + "=__NONE__"
    names = ["JOB_NAME", "BUCKET"]
    for name in ("TARGET", "HISTORY_SOURCE", "SALES_SOURCE", "BASE_ACTIVE"):
        if any(arg == "--" + name or arg.startswith("--" + name + "=") for arg in argv):
            names.append(name)
    resolved = getResolvedOptions(argv, names)
    for name in optional_empty:
        if resolved.get(name) == "__NONE__":
            resolved[name] = ""
    return resolved


args = resolve_args(sys.argv)
# Les imports réels gardent les quantités décimales ; le contrat historique reste inchangé.
if "HISTORY_SOURCE" in args or args.get("BASE_ACTIVE", "").lower() == "true":
    SCHEMA["units"] = "float"
sc = SparkContext.getOrCreate()
glue_context = GlueContext(sc)
spark = glue_context.spark_session
job = Job(glue_context)
job.init(args["JOB_NAME"], args)

bucket = args["BUCKET"]
batches_path = args.get("SALES_SOURCE", f"s3://{bucket}/raw/sales/")
history_path = args.get("HISTORY_SOURCE", f"s3://{bucket}/raw/historique/")
target = f"s3://{bucket}/{args.get('TARGET', 'curated/sales/').lstrip('/')}"


def active_history_path():
    """Résout l'instantané immutable du modèle actif, jamais un préfixe deviné."""
    import boto3
    import json

    body = boto3.client("s3").get_object(
        Bucket=bucket, Key="deployment/active.json"
    )["Body"].read()
    manifest = json.loads(body)
    prefix = manifest.get("curated_prefix", "")
    if not prefix.startswith("real/") or not prefix.endswith("/curated/sales/"):
        raise ValueError("le manifeste actif ne référence pas un historique réel immutable")
    return f"s3://{bucket}/{prefix}"


_TYPES = {
    "timestamp": TimestampType(),
    "string": StringType(),
    "int": IntegerType(),
    "float": FloatType(),
}


def struct():
    """StructType explicite : l'inférence échoue sur les objets gzip de Firehose."""
    return StructType([StructField(n, _TYPES[t], True) for n, t in SCHEMA.items()])


def has_objects(path: str) -> bool:
    """Vrai si le préfixe S3 contient au moins un objet (hors marqueurs _)."""
    jvm = spark._jvm
    fs = jvm.org.apache.hadoop.fs.FileSystem.get(
        jvm.java.net.URI(path), spark._jsc.hadoopConfiguration()
    )
    p = jvm.org.apache.hadoop.fs.Path(path)
    if not fs.exists(p):
        return False
    return any(not s.getPath().getName().startswith("_") for s in fs.listStatus(p))


def align(df):
    """Projette un DataFrame sur ``SCHEMA`` (colonne absente -> NULL typé)."""
    cols = []
    present = set(df.columns)
    for name, dtype in SCHEMA.items():
        if name in present:
            cols.append(F.col(name).cast(dtype).alias(name))
        else:
            cols.append(F.lit(None).cast(dtype).alias(name))
    return df.select(*cols)


frames = []
incoming = []

# 1. micro-lots du flux Kafka (JSONL gzip : Spark gère le .gz nativement).
#    Firehose range les objets sous ``AAAA/MM/JJ/HH/`` : sans listing récursif,
#    Spark ne voit aucun fichier et renvoie un DataFrame vide (0 ligne).
spark.conf.set("mapreduce.input.fileinputformat.input.dir.recursive", "true")
spark.conf.set("spark.hadoop.mapreduce.input.fileinputformat.input.dir.recursive", "true")

if batches_path and has_objects(batches_path):
    batches = spark.read.schema(struct()).json(batches_path)
    n = batches.count()
    if n == 0:
        # Repli si le listing récursif n'est pas honoré par le connecteur S3.
        print("[glue] listing récursif sans effet -> glob explicite")
        batches = spark.read.schema(struct()).json(f"{batches_path}*/*/*/*/*")
        n = batches.count()
    print(f"[glue] lots Kafka lus : {n:,} lignes ({batches_path})")
    if n:
        cleaned = align(batches)
        frames.append(cleaned)
        incoming.append(cleaned)
else:
    print(f"[glue] aucun lot Kafka sous {batches_path}")

# 2. historique Parquet (initial, ou snapshot actif pour l'inférence incrémentale)
if has_objects(history_path):
    history = spark.read.parquet(history_path)
    n = history.count()
    print(f"[glue] historique lu : {n:,} lignes ({history_path})")
    if n:
        cleaned = align(history)
        frames.append(cleaned)
        incoming.append(cleaned)
else:
    print(f"[glue] aucun historique sous {history_path}")

if args.get("BASE_ACTIVE", "").lower() == "true":
    active_path = active_history_path()
    if not has_objects(active_path):
        raise RuntimeError(f"historique du manifeste actif introuvable : {active_path}")
    active = spark.read.parquet(active_path)
    n = active.count()
    print(f"[glue] historique actif lu : {n:,} lignes ({active_path})")
    if n:
        active_clean = align(active)
        if not incoming:
            raise ValueError("delta quotidien absent : aucune vente à ajouter à l'historique actif")
        delta = incoming[0]
        for extra in incoming[1:]:
            delta = delta.unionByName(extra)
        boundary = active_clean.agg(F.max("date").alias("active"))
        delta_bounds = delta.agg(F.min("date").alias("first"), F.max("date").alias("last"))
        check = boundary.crossJoin(delta_bounds).collect()[0]
        if check["first"] != check["last"]:
            raise ValueError("le delta d'inférence doit contenir exactement une journée de ventes")
        if check["first"] <= check["active"]:
            raise ValueError("le delta d'inférence doit être postérieur au dernier jour de l'historique actif")
        frames.append(active_clean)

if not frames:
    raise RuntimeError(f"aucune source exploitable sous s3://{bucket}/raw/")

raw = frames[0]
for extra in frames[1:]:
    raw = raw.unionByName(extra)

total = raw.count()
print(f"[glue] lignes brutes (union) : {total:,}")

# 3. Une égalité au dernier horodatage n'autorise pas un choix arbitraire.
def deduplicate_latest(df):
    """Accepte les replays identiques ; refuse les dernières versions contradictoires."""
    keys = ["store_id", "item_id", "date"]
    window = Window.partitionBy(*keys).orderBy(F.col("event_time").desc_nulls_last())
    latest = (
        df.withColumn("_rank", F.dense_rank().over(window))
        .filter(F.col("_rank") == 1)
        .drop("_rank")
        .dropDuplicates(list(SCHEMA))
    )
    if latest.groupBy(*keys).count().filter(F.col("count") > 1).limit(1).count():
        raise ValueError("événements contradictoires au dernier horodatage : corriger la source")
    return latest.orderBy(*keys)


deduped = deduplicate_latest(raw)

clean = deduped.count()
print(f"[glue] lignes propres : {clean:,} ({total - clean:,} doublons supprimés)")

# 4. écriture Parquet (snappy) lisible par Athena et par le Training Job
(
    deduped.write.mode("overwrite")
    .option("compression", "snappy")
    .parquet(target)
)
print(f"[glue] écrit {target}")

job.commit()
