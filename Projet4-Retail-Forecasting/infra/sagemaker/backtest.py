"""Backtest à origines glissantes : le même entraînement rejoué sur plusieurs fenêtres de test.

Le modèle publié n'est jugé que sur les 28 derniers jours de l'historique. Ce
backtest tronque l'historique à plusieurs dates de fin, relance **exactement**
``train_entry.main`` (mêmes features, découpage purgé, CQR et baseline) et
agrège les métriques de test de chaque pli : moyenne, écart-type, pire pli et
nombre de plis gagnés contre la baseline saisonnière. Exécution locale, sans AWS.

Usage::

    python -m infra.sagemaker.backtest --source train.csv --store 1 \\
        --mapping family=item_id --last-date 2017-08-14 --folds 6 --step-days 56 \\
        --output docs/evidence/backtest_favorita.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path

import pandas as pd

from retail_forecast.data.load import load_dataset, parse_mapping

# Réglages de l'entraînement publié (Pipeline SageMaker, version v14).
TRAIN_ARGS = ["--horizons", ",".join(map(str, range(1, 17))), "--n-estimators", "400",
              "--early-stopping-rounds", "40", "--model-profile", "median_calendar_real_v1"]
FOLD_KEYS = ("test_wape", "baseline_wape", "test_coverage_80", "test_interval_width", "test_bias")


def fold_ends(last_date, folds: int, step_days: int) -> list[pd.Timestamp]:
    """Dates de fin d'historique, de la plus ancienne à la plus récente."""
    if folds < 1 or step_days < 1:
        raise ValueError("folds et step_days doivent être positifs")
    last = pd.Timestamp(last_date).normalize()
    return [last - pd.Timedelta(days=step_days * k) for k in reversed(range(folds))]


def fold_summary(metrics: dict) -> dict:
    """Moyenne des horizons d'un pli et nombre d'horizons gagnés contre la baseline."""
    rows = list(metrics.values())
    summary = {key: sum(r[key] for r in rows) / len(rows) for key in FOLD_KEYS if all(key in r for r in rows)}
    summary["horizons_won"] = sum(r["test_wape"] < r["baseline_wape"] for r in rows)
    summary["horizons"] = len(rows)
    return summary


def aggregate(folds: list[dict]) -> dict:
    """Agrège les plis : moyenne, écart-type, extrêmes du gain relatif."""
    gains = [(f["baseline_wape"] - f["test_wape"]) / f["baseline_wape"] for f in folds]
    out = {"folds": len(folds), "folds_won": sum(g > 0 for g in gains),
           "gain_vs_baseline_mean": statistics.fmean(gains),
           "gain_vs_baseline_min": min(gains), "gain_vs_baseline_max": max(gains)}
    for key in ("test_wape", "baseline_wape", "test_coverage_80", "test_interval_width"):
        values = [f[key] for f in folds if key in f]
        if values:
            out[f"{key}_mean"] = statistics.fmean(values)
            out[f"{key}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
    return out


def run_fold(sales: pd.DataFrame, end: pd.Timestamp, workdir: Path) -> dict:
    """Entraîne sur l'historique tronqué à ``end`` et renvoie les métriques par horizon."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import train_entry

    channel = workdir / "input" / "data" / "training"
    channel.mkdir(parents=True, exist_ok=True)
    sales[sales["date"] <= end].to_parquet(channel / "sales.parquet", index=False)
    train_entry.BASE = workdir
    argv = sys.argv
    sys.argv = ["train_entry.py", *TRAIN_ARGS]
    try:
        train_entry.main()
    finally:
        sys.argv = argv
    return json.loads((workdir / "model" / "metadata.json").read_text())["metrics"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True, help="CSV/Parquet local ou s3://")
    parser.add_argument("--mapping", default=None, help="renommages source=cible")
    parser.add_argument("--store", default=None, help="restreindre à un magasin")
    parser.add_argument("--last-date", default=None, help="fin du pli le plus récent (défaut : dernière date)")
    parser.add_argument("--folds", type=int, default=6)
    parser.add_argument("--step-days", type=int, default=56)
    parser.add_argument("--output", default=None, help="JSON de preuve à écrire")
    args = parser.parse_args(argv)

    sales = load_dataset(args.source, parse_mapping(args.mapping))
    sales["date"] = pd.to_datetime(sales["date"])
    if args.store is not None:
        sales = sales[sales["store_id"].astype(str) == str(args.store)]
    if sales.empty:
        raise SystemExit("aucune vente après filtrage")

    folds = []
    last = pd.Timestamp(args.last_date) if args.last_date else sales["date"].max()
    for end in fold_ends(last, args.folds, args.step_days):
        with tempfile.TemporaryDirectory(prefix="backtest-") as tmp:
            metrics = run_fold(sales, end, Path(tmp))
        fold = {"history_end": end.date().isoformat(),
                **fold_summary(metrics),
                "by_horizon_test_wape": {h: m["test_wape"] for h, m in metrics.items()}}
        folds.append(fold)
        print(f"[backtest] fin {fold['history_end']} · WAPE {fold['test_wape']:.4f} "
              f"vs baseline {fold['baseline_wape']:.4f} · couverture "
              f"{fold.get('test_coverage_80', float('nan')):.1%} · horizons gagnés "
              f"{fold['horizons_won']}/{fold['horizons']}")

    result = {"protocol": "rolling_origin_purged_v2, test 28 j par pli, réglages v14",
              "train_args": TRAIN_ARGS, "store": args.store, "step_days": args.step_days,
              "summary": aggregate(folds), "folds": folds}
    print(json.dumps(result["summary"], indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
