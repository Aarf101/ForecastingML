"""Handler d'inférence du modèle (Batch Transform et endpoint).

SageMaker appelle ``model_fn`` puis ``predict_fn``. Un modèle **par horizon**
est stocké dans l'artefact : ``model_1.txt``, ``model_7.txt``, etc. L'entrée
d'inférence porte donc une colonne ``horizon`` qui choisit le bon booster.

Format d'entrée (une ligne JSON par série × horizon) ::

    {"store_id": "S01", "item_id": "I001", "horizon": 7, "lag_7": 4.0, ...}

La sortie est la liste des quantités prédites, dans l'ordre des lignes reçues.
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

DEFAULT_HORIZON = 1


def input_fn(input_data, content_type: str):
    """Décode l'entrée : JSONL (plusieurs objets par requête) accepté aussi.

    Le conteneur SKLearn par défaut fait ``json.loads`` sur tout le corps, ce qui
    échoue quand SageMaker regroupe plusieurs lignes (``Extra data``). On gère
    donc explicitement le cas « plusieurs JSON séparés par des retours ligne ».
    """
    import io

    if isinstance(input_data, bytes):
        input_data = input_data.decode("utf-8")
    if "json" in content_type:
        try:
            return json.loads(input_data)
        except json.JSONDecodeError:
            return [json.loads(line) for line in input_data.splitlines() if line.strip()]
    if "csv" in content_type:
        return pd.read_csv(io.StringIO(input_data))
    raise ValueError(f"content_type non géré : {content_type}")


def model_fn(model_dir: str) -> dict:
    """Charge tous les boosters ``model_<h>.txt`` et la liste des features."""
    from pathlib import Path

    root = Path(model_dir)
    models = {
        int(p.stem.split("_")[1]): lgb.Booster(model_file=str(p))
        for p in sorted(root.glob("model_*.txt"))
    }
    if not models:
        raise RuntimeError(f"aucun model_<h>.txt dans {root}")
    metadata = json.loads((root / "metadata.json").read_text())
    print(f"[inference] horizons chargés : {sorted(models)}")
    quantiles = {h: {q: lgb.Booster(model_file=str(root / f"quantile_{h}_{q}.txt"))
                     for q in (10, 90)} for h in models} if metadata.get("quantiles") else {}
    # Marges conformes par horizon ; absentes des anciens artefacts (= 0).
    margins = {int(h): float(m) for h, m in metadata.get("interval_margins", {}).items()}
    return {"models": models, "features": metadata["features"], "quantiles": quantiles,
            "margins": margins}


def _as_frame(data, features: list[str]) -> pd.DataFrame:
    """Normalise les formats d'entrée du conteneur (dict, liste de dicts, tableau)."""
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if isinstance(data, dict):
        # un seul enregistrement, ou dict de colonnes {"lag_1": [..], ...}
        if all(not isinstance(v, (list, tuple)) for v in data.values()):
            return pd.DataFrame([data])
        return pd.DataFrame(data)
    if isinstance(data, np.ndarray):
        return pd.DataFrame(
            data.reshape(1, -1) if data.ndim == 1 else data,
            columns=(features + ["horizon"])[: data.shape[-1]],
        )
    return pd.DataFrame(data)


def predict_fn(data, model: dict) -> list[float]:
    """Prédit par groupe d'horizon, dans l'ordre des lignes d'entrée."""
    frame = _as_frame(data, model["features"])
    features = model["features"]

    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise ValueError(f"features manquantes dans l'entrée : {missing[:5]}")

    if "horizon" in frame.columns:
        values = pd.to_numeric(frame["horizon"], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all() or not ((values >= 1) & (values == np.floor(values))).all():
            raise ValueError("les horizons doivent être des entiers positifs")
        horizons = values.astype(int)
    else:
        horizons = np.full(len(frame), DEFAULT_HORIZON)
    out = np.full(len(frame), np.nan, dtype=float)
    for horizon, booster in model["models"].items():
        mask = horizons == horizon
        if mask.any():
            pred = booster.predict(frame.loc[mask, features])
            out[mask] = np.clip(pred, 0.0, None)
    if np.isnan(out).any():
        unknown = sorted(set(horizons[np.isnan(out)]))
        raise ValueError(f"aucun modèle pour les horizons {unknown}")
    if "return_quantiles" in frame and frame["return_quantiles"].any():
        if not frame["return_quantiles"].eq(True).all() or not model.get("quantiles"):
            raise ValueError("requête de quantiles incompatible avec le modèle")
        lower, upper = np.full(len(frame), np.nan), np.full(len(frame), np.nan)
        for horizon, boosters in model["quantiles"].items():
            mask = horizons == horizon
            if mask.any():
                bounds = [np.clip(boosters[q].predict(frame.loc[mask, features]), 0, None) for q in (10, 90)]
                # Même calcul que metrics.widen_interval (handler autonome, sans le paquet).
                margin = model.get("margins", {}).get(horizon, 0.0)
                lo = np.clip(np.minimum(*bounds) - margin, 0, None)
                lower[mask], upper[mask] = lo, np.maximum(np.maximum(*bounds) + margin, lo)
        if not np.isfinite(lower).all() or not np.isfinite(upper).all():
            raise ValueError("quantiles non finis")
        return [{"forecast_units": float(point), "p10": float(lo), "p90": float(hi)}
                for point, lo, hi in zip(out, lower, upper)]
    return out.tolist()
