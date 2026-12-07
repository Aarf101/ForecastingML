"""Athena : base + tables externes sur S3, puis quelques KPI en SQL.

Pas de Glue Crawler (facturé au DPU) : les tables sont créées par DDL, ce qui
coûte zéro et reste reproductible. C'est la branche « Athena — KPI historiques »
du diagramme d'inférence.

Usage::

    python -m infra.athena.setup            # crée base + tables + 2 KPI
    python -m infra.athena.setup --kpi-only # seulement les requêtes
"""

from __future__ import annotations

import argparse
import time

from retail_forecast.config import ROOT, SETTINGS
from retail_forecast.ingest.storage import s3_client

DATABASE = "retail_forecast"
WORKGROUP = "primary"
OUTPUT_PREFIX = "athena-results/"

DDL = [
    f"CREATE DATABASE IF NOT EXISTS {DATABASE}",
    f"""CREATE EXTERNAL TABLE IF NOT EXISTS {DATABASE}.curated_sales (
        date TIMESTAMP, store_id STRING, item_id STRING, category STRING,
        unit_price FLOAT, promo INT, is_holiday INT, lead_time_days INT,
        units INT, stock_on_hand INT, stockout INT
    ) STORED AS PARQUET
    LOCATION 's3://{SETTINGS.bucket}/curated/sales/'""",
    f"""CREATE EXTERNAL TABLE IF NOT EXISTS {DATABASE}.forecast_runs (
        store_id STRING, item_id STRING, origin_date TIMESTAMP, target_date TIMESTAMP,
        horizon INT, forecast_units DOUBLE, model_version STRING,
        model_job STRING, run_date STRING
    ) STORED AS PARQUET
    LOCATION 's3://{SETTINGS.bucket}/forecast/runs/'""",
    f"""CREATE EXTERNAL TABLE IF NOT EXISTS {DATABASE}.active_manifest (
        forecast_key STRING, model_package_arn STRING
    ) ROW FORMAT SERDE 'org.openx.data.jsonserde.JsonSerDe'
    LOCATION 's3://{SETTINGS.bucket}/deployment/'""",
    f"""CREATE OR REPLACE VIEW {DATABASE}.forecast_active AS
        SELECT f.* FROM {DATABASE}.forecast_runs f
        CROSS JOIN {DATABASE}.active_manifest a
        WHERE f."$path" = concat('s3://{SETTINGS.bucket}/', a.forecast_key)""",
]

KPI = {
    "top_articles_90j": f"""
        SELECT item_id, SUM(units) AS unites, ROUND(SUM(units * unit_price), 2) AS ca
        FROM {DATABASE}.curated_sales
        WHERE date > (SELECT MAX(date) - INTERVAL '90' DAY FROM {DATABASE}.curated_sales)
        GROUP BY item_id ORDER BY unites DESC LIMIT 10""",
    "prevision_par_magasin": f"""
        SELECT store_id, horizon, ROUND(SUM(forecast_units), 1) AS unites_prevues
        FROM {DATABASE}.forecast_active
        WHERE horizon BETWEEN 1 AND 16
        GROUP BY store_id, horizon ORDER BY store_id, horizon""",
}


def _athena():
    import boto3

    kwargs: dict = {"region_name": SETTINGS.region}
    if SETTINGS.s3_access_key:
        kwargs["aws_access_key_id"] = SETTINGS.s3_access_key
        kwargs["aws_secret_access_key"] = SETTINGS.s3_secret_key
    return boto3.client("athena", **kwargs)


def run_query(client, sql: str, label: str, wait: bool = True, *, output_prefix=None, query_ids=None) -> list[tuple]:
    """Exécute une requête et renvoie les lignes (liste de tuples)."""
    request = {"QueryString": sql,
        "ResultConfiguration": {"OutputLocation": f"s3://{SETTINGS.bucket}/{output_prefix or OUTPUT_PREFIX}"},
        "WorkGroup": WORKGROUP}
    if not sql.lstrip().upper().startswith("CREATE DATABASE"):
        request["QueryExecutionContext"] = {"Database": DATABASE}
    query_id = client.start_query_execution(**request)["QueryExecutionId"]
    if query_ids is not None:
        query_ids.append(query_id)
    if not wait:
        print(f"[athena] {label} lancé ({query_id})")
        return []

    for _ in range(120):
        state = client.get_query_execution(QueryExecutionId=query_id)["QueryExecution"][
            "Status"
        ]["State"]
        if state in {"SUCCEEDED", "FAILED", "CANCELLED"}:
            break
        time.sleep(1)
    if state != "SUCCEEDED":
        if state not in {"FAILED", "CANCELLED"}:
            client.stop_query_execution(QueryExecutionId=query_id)
        reason = client.get_query_execution(QueryExecutionId=query_id)["QueryExecution"][
            "Status"
        ].get("StateChangeReason", "")
        raise SystemExit(f"[athena] {label} : {state} — {reason}")

    result = client.get_query_results(QueryExecutionId=query_id)
    rows = [
        tuple(col.get("VarCharValue") for col in row["Data"])
        for row in result["ResultSet"]["Rows"]
    ]
    # Un DDL ne renvoie aucune ligne : ``len(rows) - 1`` afficherait -1.
    ddl = sql.lstrip().upper().startswith(("CREATE", "DROP", "ALTER", "MSCK"))
    if ddl:
        print(f"[athena] {label} : OK")
    else:
        print(f"[athena] {label} : {max(len(rows) - 1, 0)} lignes")
    return rows


def active_history_ddl(active):
    """Adapte les métadonnées Athena à l'instantané réel effectivement publié."""
    prefix = (active or {}).get("curated_prefix", "curated/sales/")
    if not prefix.startswith("real/"):
        return DDL, []
    safe_prefix = prefix.replace("'", "''")
    statements = [sql.replace(f"{DATABASE}.curated_sales", f"{DATABASE}.curated_sales_real")
                  .replace("units INT,", "units FLOAT,").replace(
        f"s3://{SETTINGS.bucket}/curated/sales/", f"s3://{SETTINGS.bucket}/{safe_prefix}") for sql in DDL]
    updates = [f"ALTER TABLE {DATABASE}.curated_sales_real SET LOCATION 's3://{SETTINGS.bucket}/{safe_prefix}'"]
    return statements, updates


def refresh_snapshot(client, candidate):
    """Crée des tables et KPI immuables pour le candidat, avant sa publication."""
    import re

    run_id = candidate["run_id"]
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise ValueError("identifiant de candidat invalide pour Athena")
    prefix = candidate["curated_prefix"]
    if "'" in prefix or not prefix.endswith("/") or not prefix.startswith(("real/", "curated/")):
        raise ValueError("préfixe historique invalide pour Athena")
    history = f"{DATABASE}.history_{run_id}"
    forecast = f"{DATABASE}.forecast_{run_id}"
    statements = [DDL[0],
        DDL[1].replace(f"{DATABASE}.curated_sales", history).replace("units INT,",
            "units FLOAT," if prefix.startswith("real/") else "units INT,").replace(
            f"s3://{SETTINGS.bucket}/curated/sales/", f"s3://{SETTINGS.bucket}/{prefix}"),
        DDL[2].replace(f"{DATABASE}.forecast_runs", forecast).replace(
            f"s3://{SETTINGS.bucket}/forecast/runs/", f"s3://{SETTINGS.bucket}/forecast/runs/{run_id}/")]
    query_ids = []
    output = f"athena-results/runs/{run_id}/"
    run_query(client, statements[0], "snapshot DDL 0", output_prefix=output, query_ids=query_ids)

    def branch(index, name, sql):
        """Chaque KPI attend sa propre table, sans attendre l'autre branche."""
        own_ids = []
        run_query(client, statements[index], f"snapshot DDL {index}", output_prefix=output, query_ids=own_ids)
        sql = sql.replace(f"{DATABASE}.curated_sales", history).replace(f"{DATABASE}.forecast_active", forecast)
        rows = run_query(client, sql, name, output_prefix=output, query_ids=own_ids)
        return name, rows, own_ids

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = [executor.submit(branch, index, name, sql)
                for index, (name, sql) in enumerate(KPI.items(), 1)]
        completed = [job.result() for job in jobs]
    results = {}
    for name, rows, own_ids in completed:
        results[name] = rows
        query_ids.extend(own_ids)
    return {"history_table": history, "forecast_table": forecast,
            "query_ids": query_ids, "output_prefix": output, "results": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Athena : tables + KPI sur S3.")
    parser.add_argument("--kpi-only", action="store_true")
    parser.add_argument(
        "--drop",
        action="store_true",
        help="supprime les tables (métadonnées seules) avant un import CloudFormation",
    )
    args = parser.parse_args(argv)

    client = _athena()
    if args.drop:
        run_query(client, f"DROP VIEW IF EXISTS {DATABASE}.forecast_active", "drop forecast_active")
        for table in ("forecast_runs", "active_manifest", "forecast", "curated_sales", "curated_sales_real"):
            run_query(client, f"DROP TABLE IF EXISTS {DATABASE}.{table}", f"drop {table}")
        print("[athena] tables supprimées — les fichiers Parquet dans S3 sont intacts")
        return 0

    from infra.sagemaker.lifecycle import read_active
    active, _etag = read_active(s3_client(), optional=True)
    real_history = (active or {}).get("curated_prefix", "").startswith("real/")
    if not args.kpi_only:
        statements, updates = active_history_ddl(active)
        for sql in [*statements, *updates]:
            label = sql.split("(")[0].split()[:5]
            run_query(client, sql, " ".join(label))

    out_dir = ROOT / "reports" / "athena"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, sql in KPI.items():
        if real_history:
            sql = sql.replace(f"{DATABASE}.curated_sales", f"{DATABASE}.curated_sales_real")
        rows = run_query(client, sql, name)
        path = out_dir / f"{name}.csv"
        path.write_text("\n".join(",".join(r) for r in rows), encoding="utf-8")
        print(f"[athena]   -> {path.relative_to(ROOT)}")
        for row in rows[:4]:
            print("          " + " | ".join(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
