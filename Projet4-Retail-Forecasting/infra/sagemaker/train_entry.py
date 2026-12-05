"""Point d'entrée du Training Job SageMaker (conteneur SKLearn managé).

Ce script tourne **dans le conteneur** SageMaker, pas en local. Il reprend le
même pipeline que ``retail_forecast.train.train_lgbm`` — mêmes features, mêmes
métriques — pour que les chiffres du local et ceux du cloud soient comparables.

Un modèle **par horizon** est entraîné (stratégie directe multi-horizon : un
booster par h évite d'empiler les erreurs comme le ferait une prévision
récursive). Les features sont calculées une seule fois, seules les cibles
changent — c'est ce qui permet de tenir 4 horizons en quelques minutes.

Convention de montage SageMaker :

* entrée  : ``/opt/ml/input/data/training/`` (les Parquet du canal ``training``)
* modèle  : ``/opt/ml/model/`` (archivé en ``model.tar.gz`` vers S3)
* sorties : ``/opt/ml/output/data/`` (journaux de métriques)

Usage (appelé par SageMaker, pas à la main) ::

    python train_entry.py --horizons 1,7,14,28 --n-estimators 300
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

BASE = Path("/opt/ml")
CODE_DIR = Path(__file__).resolve().parent
# Le paquet retail_forecast est embarqué à côté de ce script dans sourcedir.tar.gz.
sys.path.insert(0, str(CODE_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from retail_forecast.evaluate.metrics import (  # noqa: E402
    bias, conformal_margin, pinball_loss, rmse, rmsle, wape, widen_interval,
)
from retail_forecast.features.build import (  # noqa: E402
    TARGET,
    add_target,
    active_catalog,
    build_features,
    categorical_levels,
    time_split,
    xy,
)
from retail_forecast.train.train_lgbm import (  # noqa: E402
    DEFAULT_PARAMS,
    _fit,
    seasonal_naive,
)

import lightgbm as lgb  # noqa: E402
from retail_forecast.train.profiles import DEFAULT_PROFILE, PROFILES, profile_params, target_features

# Colonnes marqueurs de l'étape PreprocessFeatures (cf. preprocess_entry.py).
PREPROCESSED = ("lag_1", "roll_mean_7")


def _read_channel(name: str) -> pd.DataFrame:
    """Lit tous les Parquet du canal ``name`` (ou ses CSV)."""
    root = BASE / "input" / "data" / name
    files = sorted(root.rglob("*.parquet")) or sorted(root.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"aucun fichier .parquet/.csv dans {root}")
    frames = [
        pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f) for f in files
    ]
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    print(f"[entry] canal {name} : {len(files)} fichier(s), {len(df):,} lignes")
    return df


def _dataset_for_horizon(base: pd.DataFrame, horizon: int, profile=DEFAULT_PROFILE) -> pd.DataFrame:
    """Recolle la cible ``t + horizon`` sur des features calculées une seule fois."""
    df = add_target(base.drop(columns=[TARGET]), horizon=horizon)
    df = target_features(df, profile)
    feat_cols = [c for c in df.columns if c.startswith(("lag_", "roll_"))]
    return df.dropna(subset=[*feat_cols, TARGET, "seasonal_naive"]).reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Training Job LightGBM (SageMaker).")
    # Chaque option accepte aussi sa variante à tiret bas : le HyperParameter
    # Tuning Job transmet les noms tels quels (``--learning-rate`` ou
    # ``--learning_rate`` selon la configuration), on évite ainsi un argparse
    # qui rejette l'essai pour une histoire de tiret.
    ap.add_argument("--horizons", default="1")
    ap.add_argument("--n-estimators", "--n_estimators", dest="n_estimators",
                    type=int, default=400)
    ap.add_argument("--learning-rate", "--learning_rate", dest="learning_rate",
                    type=float, default=DEFAULT_PARAMS["learning_rate"])
    ap.add_argument("--num-leaves", "--num_leaves", dest="num_leaves",
                    type=int, default=DEFAULT_PARAMS["num_leaves"])
    ap.add_argument("--early-stopping-rounds", "--early_stopping_rounds",
                    dest="early_stopping_rounds", type=int, default=50)
    ap.add_argument("--valid-days", "--valid_days", dest="valid_days",
                    type=int, default=56)
    ap.add_argument("--test-days", "--test_days", dest="test_days",
                    type=int, default=28)
    ap.add_argument("--quantiles", type=str.lower, choices=["true", "false"], default="true")
    ap.add_argument("--model-profile", "--model_profile", choices=PROFILES, default=DEFAULT_PROFILE)
    args = ap.parse_args()
    horizons = [int(h) for h in args.horizons.split(",") if h.strip()]

    sales = _read_channel("training")
    # Deux modes, détectés sur les colonnes :
    #  * pipeline SageMaker -> l'étape PreprocessFeatures a déjà écrit les lags,
    #    on ne recalcule rien (une seule définition des features pour tout le
    #    monde : c'est ce qui évite le train/serve skew) ;
    #  * Training Job direct (launch.py) -> on calcule ici, une seule passe
    #    (le rolling coûte cher) et la cible est recollée par horizon.
    if all(c in sales.columns for c in PREPROCESSED):
        base = sales if TARGET in sales.columns else add_target(sales, horizon=1)
        print(
            f"[entry] features précalculées (étape PreprocessFeatures) : "
            f"{len(base):,} lignes, horizons {horizons}"
        )
    else:
        base = build_features(active_catalog(sales), horizon=1, dropna=False)
        print(f"[entry] features calculées : {len(base):,} lignes, horizons {horizons}")

    params = {
        **DEFAULT_PARAMS,
        "n_estimators": args.n_estimators,
        "learning_rate": args.learning_rate,
        "num_leaves": args.num_leaves,
        **profile_params(args.model_profile),
    }

    model_dir = BASE / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    by_horizon: dict[str, dict] = {}
    margins: dict[str, float] = {}
    features: list[str] = []

    for horizon in horizons:
        data = _dataset_for_horizon(base, horizon, args.model_profile)
        train, valid, test = time_split(
            data, valid_days=args.valid_days, test_days=args.test_days
        )
        X_tr, y_tr = xy(train)
        X_va, y_va = xy(valid)
        X_te, y_te = xy(test)
        features = list(X_tr.columns)

        model = _fit(
            lgb.LGBMRegressor(**params), X_tr, y_tr, X_va, y_va, args.early_stopping_rounds
        )
        pred = np.clip(model.predict(X_te), 0, None)
        # WAPE de validation : c'est la mesure qui sert à choisir les
        # hyperparamètres. Le test ne doit servir qu'à juger, une seule fois.
        pred_va = np.clip(model.predict(X_va), 0, None)
        base_pred = np.clip(seasonal_naive(test), 0, None)
        base_wape = wape(y_te, base_pred)

        metrics = {
            "horizon": horizon,
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "n_features": len(features),
            "best_iteration": int(model.best_iteration_ or args.n_estimators),
            "valid_wape": wape(y_va, pred_va),
            "test_wape": wape(y_te, pred),
            "test_rmse": rmse(y_te, pred),
            "test_rmsle": rmsle(y_te, pred),
            "test_bias": bias(y_te, pred),
            "baseline_wape": base_wape,
            "improvement_vs_baseline": (base_wape - wape(y_te, pred)) / base_wape,
        }
        if args.quantiles == "true":
            # Les quantiles sont ajustés sur train et arrêtés sur validation uniquement.
            bounds, valid_bounds = [], []
            for quantile in (0.1, 0.9):
                quantile_params = {**params, "objective": "quantile", "metric": "quantile", "alpha": quantile}
                quantile_model = _fit(lgb.LGBMRegressor(**quantile_params), X_tr, y_tr,
                                      X_va, y_va, args.early_stopping_rounds)
                quantile_model.booster_.save_model(str(model_dir / f"quantile_{horizon}_{int(quantile * 100)}.txt"))
                bounds.append(np.clip(quantile_model.predict(X_te), 0, None))
                valid_bounds.append(np.clip(quantile_model.predict(X_va), 0, None))
            # Calibration conforme (CQR) sur la validation seulement : la marge
            # ramène la couverture visée à 80 % sans toucher au test.
            margin = conformal_margin(y_va.to_numpy(dtype=float), *valid_bounds)
            margins[str(horizon)] = margin
            lower, upper = widen_interval(*bounds, margin)
            metrics.update({"interval_margin": margin,
                            "test_pinball_p10": pinball_loss(y_te, lower, .1),
                            "test_pinball_p90": pinball_loss(y_te, upper, .9),
                            "test_coverage_80": float(np.mean((y_te >= lower) & (y_te <= upper))),
                            "test_interval_width": float(np.mean(upper - lower))})
        by_horizon[str(horizon)] = metrics
        model.booster_.save_model(str(model_dir / f"model_{horizon}.txt"))
        print(
            f"[entry] h={horizon:>2}j  WAPE test {metrics['test_wape']:.4f}"
            f" (valid {metrics['valid_wape']:.4f}, baseline {base_wape:.4f},"
            f" gain {metrics['improvement_vs_baseline']:+.1%})"
        )

    # Le handler d'inférence doit voyager DANS l'artefact (Batch Transform).
    serving_dir = model_dir / "code"
    serving_dir.mkdir(exist_ok=True)
    handler = CODE_DIR / "inference.py"
    if handler.exists():
        shutil.copy(handler, model_dir / "inference.py")
        shutil.copy(handler, serving_dir / "inference.py")
    # Dépendances d'inférence : le conteneur les installe au démarrage via
    # SAGEMAKER_REQUIREMENTS (LightGBM n'est pas dans l'image SKLearn).
    reqs = CODE_DIR / "requirements.txt"
    if reqs.exists():
        shutil.copy(reqs, model_dir / "requirements.txt")
        shutil.copy(reqs, serving_dir / "requirements.txt")

    (model_dir / "metadata.json").write_text(
        json.dumps(
            {
                "framework": "lightgbm",
                "feature_profile": args.model_profile,
                "point_statistic": "median" if args.model_profile != "legacy_l2" else "mean",
                "quantiles": [0.1, 0.9] if args.quantiles == "true" else [],
                "interval_method": ("lightgbm_quantile_cqr_v1" if margins
                                    else "lightgbm_quantile_regression_sorted"),
                "interval_margins": margins,
                "horizons": horizons,
                "features": features,
                "categorical_levels": categorical_levels(base),
                "params": {k: v for k, v in params.items() if k != "n_jobs"},
                "metrics": by_horizon,
                "split": {"valid_days": args.valid_days, "test_days": args.test_days},
                "evaluation_protocol": "rolling_origin_purged_v2",
                "training_scope": "active_catalog_at_latest_date",
            },
            indent=2,
            default=float,
        )
    )

    # Résumé à plat (horizon principal = le premier) pour le Model Registry.
    wapes = [m["test_wape"] for m in by_horizon.values()]
    summary = {
        "horizons": horizons,
        "by_horizon": by_horizon,
        # WAPE moyen des horizons : c'est la valeur que compare le gate (le
        # modèle doit tenir sur tout l'horizon, pas seulement à J+1).
        "mean_wape": sum(wapes) / len(wapes),
        **by_horizon[str(horizons[0])],
    }
    (model_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    out_dir = BASE / "output" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))

    print(
        "[entry] resume "
        + json.dumps({h: round(m["test_wape"], 4) for h, m in by_horizon.items()})
    )
    # Lignes dédiées au HyperParameter Tuning Job : la métrique d'objectif doit
    # apparaître UNE seule fois dans les journaux (le regex CloudWatch ne lit
    # qu'une valeur par événement). L'objectif est la validation ; le test n'est
    # publié que pour information.
    primary = by_horizon[str(horizons[0])]
    print(f"[hpo] valid_wape={primary['valid_wape']:.6f}")
    print(f"[hpo] test_wape={primary['test_wape']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
