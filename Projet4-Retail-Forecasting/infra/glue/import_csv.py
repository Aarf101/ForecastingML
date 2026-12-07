"""Glue : CSV réel sous uploads/ vers un historique Parquet isolé.

Le workflow fournit SOURCE, TARGET, MAPPING et SET. Chaque clé magasin/article/
date doit contenir un total journalier unique, positif ou nul. Aucun accès au
streaming : ce script n'utilise ni Kafka ni Firehose.
"""

import sys
import runpy

from awsglue.context import GlueContext
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from pyspark.sql import functions as F

def resolve_args(argv):
    """Résout les paramètres Glue sans dépendre de leur ordre d'injection."""
    # Glue peut omettre le jeton vide après un paramètre optionnel.
    # Une sentinelle non vide traverse son lanceur, puis redevient chaîne vide.
    argv = list(argv)
    optional_empty = ('MAPPING', 'SET')
    for index, token in enumerate(argv):
        if token in {"--" + name for name in optional_empty}:
            if index + 1 == len(argv) or argv[index + 1].startswith("--"):
                argv[index] = token + "=__NONE__"
    names = ["BUCKET", "SOURCE", "JOB_NAME"]
    for name in ("DATASET", "MAPPING", "SET", "TARGET", "CURATED_TARGET", "BASE_ACTIVE"):
        if any(arg == "--" + name or arg.startswith("--" + name + "=") for arg in argv):
            names.append(name)
    resolved = getResolvedOptions(argv, names)
    for name in optional_empty:
        if resolved.get(name) == "__NONE__":
            resolved[name] = ""
    return resolved


def run_curated(args):
    """Enchaîne l'ETL partagé après une écriture raw réussie, sur le même Spark."""
    original_argv = sys.argv
    try:
        sys.argv = ["etl_spark.py", "--JOB_NAME", args["JOB_NAME"], "--BUCKET", args["BUCKET"],
                    "--HISTORY_SOURCE", args["TARGET"], "--SALES_SOURCE", "__NONE__",
                    "--TARGET", args["CURATED_TARGET"]]
        if args.get('BASE_ACTIVE'):
            sys.argv.extend(['--BASE_ACTIVE', args['BASE_ACTIVE']])
        runpy.run_module("etl_spark", run_name="__main__")
    finally:
        sys.argv = original_argv


args = resolve_args(sys.argv)
bucket = args["BUCKET"]
source = args["SOURCE"]
opts = {"--" + key: value for key, value in args.items()}
dataset = args.get("DATASET", "extrait")
target = args.get("TARGET", f"s3://{bucket}/raw/historique/{dataset}.parquet")
if not source.startswith(f"s3://{bucket}/uploads/"):
    raise ValueError("SOURCE doit désigner un CSV sous uploads/ dans le bucket du projet")
if not target.startswith(f"s3://{bucket}/"):
    raise ValueError("destination invalide")

# --- alias de colonnes (mêmes règles que data/load.py) -----------------------
ALIASES = {
    "ds": "date", "day": "date", "datum": "date", "vente_date": "date",
    "store": "store_id", "store_nbr": "store_id", "magasin": "store_id",
    "shop": "store_id", "site": "store_id",
    "item": "item_id", "item_nbr": "item_id", "sku": "item_id",
    "article": "item_id", "product": "item_id",
    "sales": "units", "qty": "units", "quantity": "units", "demand": "units",
    "quantite": "units", "sold": "units",
    "price": "unit_price", "sell_price": "unit_price", "prix": "unit_price",
    "onpromotion": "promo", "promotion": "promo", "is_promo": "promo",
    "holiday": "is_holiday", "ferie": "is_holiday",
    "family": "category", "dept": "category", "department": "category",
    "lead_time": "lead_time_days",
}

explicit = {}
for pair in (opts.get("--MAPPING") or "").split(","):
    if "=" in pair:
        src, _, dst = pair.partition("=")
        explicit[src.strip()] = dst.strip()

# Constantes : colonnes absentes de la source (ex. Rossmann n'a pas d'article).
# Même rôle que ``--set`` dans ``retail_forecast.data.load``.
consts: dict[str, str] = {}
for pair in (opts.get("--SET") or "").split(","):
    if "=" in pair:
        col, _, val = pair.partition("=")
        consts[col.strip()] = val.strip()

spark = GlueContext(SparkContext.getOrCreate()).spark_session
# --- 1. lecture brute -------------------------------------------------------
raw = spark.read.option("header", True).option("inferSchema", True).csv(source)
print(f"[load] {source} : {raw.count():,} lignes · {len(raw.columns)} colonnes")

rename = {}
for col in raw.columns:
    low = col.strip().lower()
    rename[col] = explicit.get(col) or ALIASES.get(low, low)
names = [rename[c] for c in raw.columns]
if len(names) != len(set(names)):
    raise ValueError("mapping ambigu : plusieurs colonnes portent le même nom cible")
df = raw.toDF(*names)

for col, val in consts.items():
    if col not in df.columns:
        df = df.withColumn(col, F.lit(val))
        print(f"[load] colonne constante ajoutée : {col}={val}")

missing = [c for c in ("date", "store_id", "item_id", "units") if c not in df.columns]
if missing:
    raise SystemExit(f"colonnes obligatoires absentes : {missing} (colonnes: {df.columns})")

# --- 2. normalisation -------------------------------------------------------
defaults = {
    "category": "unknown", "unit_price": 0.0, "promo": 0,
    "is_holiday": 0, "lead_time_days": 7, "stock_on_hand": 0, "stockout": 0,
}
for col, value in defaults.items():
    if col not in df.columns:
        df = df.withColumn(col, F.lit(value))

df = (
    df.withColumn("date", F.to_timestamp(F.col("date").cast("string")).cast("date"))
    .withColumn("units", F.col("units").cast("double"))
    .withColumn("promo", F.col("promo").cast("int"))
    .withColumn("is_holiday", F.col("is_holiday").cast("int"))
    .withColumn("lead_time_days", F.col("lead_time_days").cast("int"))
    .withColumn("stock_on_hand", F.col("stock_on_hand").cast("int"))
    .withColumn("stockout", F.col("stockout").cast("int"))
    .withColumn("unit_price", F.col("unit_price").cast("float"))
    .withColumn("store_id", F.col("store_id").cast("string"))
    .withColumn("item_id", F.col("item_id").cast("string"))
    .withColumn("category", F.col("category").cast("string"))
)

if df.filter(F.col("date").isNull() | F.col("store_id").isNull()
             | F.col("item_id").isNull() | F.col("units").isNull()).limit(1).count():
    raise ValueError("date, magasin, article et ventes valides requis pour chaque ligne")
df = df.fillna(defaults)

cols = ["date", "store_id", "item_id", "category", "unit_price", "promo",
        "is_holiday", "lead_time_days", "stock_on_hand", "stockout", "units"]
df = df.select(*cols).dropDuplicates(cols)
if df.filter((F.col("units") < 0) | F.isnan("units") | (F.abs(F.col("units")) == float("inf"))).limit(1).count():
    raise ValueError("les ventes doivent être finies et positives ou nulles ; traiter les retours en amont")
if df.groupBy("store_id", "item_id", "date").count().filter(F.col("count") > 1).limit(1).count():
    raise ValueError("plusieurs ventes contradictoires par jour : agréger ou corriger le CSV en amont")
n = df.count()
if n == 0:
    raise ValueError("aucune ligne de ventes valide dans le CSV")
print(f"[load] normalisé : {n:,} lignes · {df.select('store_id').distinct().count()} magasins"
      f" · {df.select('item_id').distinct().count()} articles")

# --- 3. écriture Parquet (historique) ---------------------------------------
df.write.mode("overwrite").option("compression", "snappy").parquet(target)
print(f"[load] écrit {target}")

if args.get("CURATED_TARGET"):
    # Réutilise le même Spark après l'écriture raw ; aucune seconde implémentation ETL.
    run_curated({**args, "TARGET": target})
