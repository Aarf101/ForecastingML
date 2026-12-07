"""Contrôles, KPI Athena et rapport facultatif avant publication des prévisions."""

import io
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from retail_forecast.config import SETTINGS


def quality_report(frame, candidate):
    """Valide le catalogue, les seize dates et les valeurs effectivement servies."""
    required = {"store_id", "item_id", "origin_date", "target_date", "horizon",
                "forecast_units", "model_version"}
    if not required <= set(frame):
        raise ValueError("colonnes de prévision manquantes")
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError("prévisions vides ou incomplètes")
    expected_rows = candidate["active_series"] * 16
    if len(frame) != expected_rows:
        raise ValueError("nombre de sorties différent du catalogue × 16")
    if frame.duplicated(["store_id", "item_id", "horizon"]).any():
        raise ValueError("prévisions dupliquées")
    expected_horizons = set(range(1, 17))
    if not frame.groupby(["store_id", "item_id"])["horizon"].agg(set).map(
        lambda values: values == expected_horizons
    ).all():
        raise ValueError("chaque série doit couvrir J+1 à J+16")
    origin = pd.to_datetime(frame.origin_date)
    target = pd.to_datetime(frame.target_date)
    if origin.nunique() != 1 or not ((target - origin).dt.days == frame.horizon).all():
        raise ValueError("dates et horizons incohérents")
    if origin.iloc[0].strftime("%Y-%m-%d") != candidate["origin_date"]:
        raise ValueError("origine différente de l'historique évalué")
    if frame.model_version.nunique() != 1:
        raise ValueError("plusieurs versions de modèle dans un même lot")
    for column in ["forecast_units", *[c for c in ("p10", "p90") if c in frame]]:
        if not np.isfinite(frame[column]).all() or (frame[column] < 0).any():
            raise ValueError("prévisions non finies ou négatives")
    if ("p10" in frame) != ("p90" in frame):
        raise ValueError("intervalle incomplet")
    if "p10" in frame and (frame.p10 > frame.p90).any():
        raise ValueError("quantiles croisés")
    return {"status": "PASSED", "run_id": candidate["run_id"],
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "forecast_key": candidate["forecast_key"], "curated_prefix": candidate["curated_prefix"],
            "rows": len(frame), "active_series": candidate["active_series"],
            "history_rows": candidate["history_rows"], "origin_date": candidate["origin_date"],
            "horizons": sorted(expected_horizons), "quantiles": "p10" in frame,
            "training_holdout_metrics": candidate["metrics"],
            "accuracy_note": "Les ventes futures ne sont pas encore observées ; les métriques proviennent du test historique du modèle."}


def finalize_candidate(s3, candidate, *, generate_ai_report=None):
    """Aucun résultat actif n'est changé tant que ces branches n'ont pas réussi."""
    from infra.athena.setup import _athena, refresh_snapshot

    result = dict(candidate)
    data = s3.get_object(Bucket=SETTINGS.bucket, Key=result["forecast_key"])["Body"].read()
    frame = pd.read_parquet(io.BytesIO(data))
    quality_key = f"quality/runs/{result['run_id']}/quality.json"
    try:
        report = quality_report(frame, result)
    except Exception as exc:
        failure = {"status": "FAILED", "run_id": result["run_id"],
                   "forecast_key": result["forecast_key"], "error": str(exc)}
        s3.put_object(Bucket=SETTINGS.bucket, Key=quality_key,
                      Body=json.dumps(failure).encode(), ContentType="application/json")
        raise
    s3.put_object(Bucket=SETTINGS.bucket, Key=quality_key,
                  Body=json.dumps(report).encode(), ContentType="application/json")
    result["quality_key"] = quality_key
    print(f"[quality] PASSED → {quality_key}", flush=True)
    # Créer le client avant les threads : pas de Session boto3 partagée à créer.
    athena_client = _athena()

    def athena_branch():
        """Les KPI dépendent seulement du candidat déjà contrôlé."""
        snapshot = refresh_snapshot(athena_client, candidate)
        key = f"reports/runs/{result['run_id']}/athena.json"
        s3.put_object(Bucket=SETTINGS.bucket, Key=key,
                      Body=json.dumps(snapshot).encode(), ContentType="application/json")
        print(f"[athena] KPI terminés → {key}", flush=True)
        return {"athena": snapshot, "kpi_key": key}

    def agent_branch():
        """Le rapport utilise les prévisions et métriques, pas les résultats Athena."""
        from retail_forecast.agent.brief import generate_brief
        from retail_forecast.agent.documents import load_documents
        frame.attrs["brief_metrics"] = result["metrics"]
        documents = load_documents(s3, SETTINGS.bucket)
        frame.attrs["agent_documents"] = documents
        documents_key = f"reports/runs/{result['run_id']}/documents.json"
        s3.put_object(Bucket=SETTINGS.bucket, Key=documents_key,
                      Body=json.dumps(documents, ensure_ascii=False).encode(), ContentType="application/json")
        trace_key = f"reports/runs/{result['run_id']}/agent_trace.json"
        try:
            text = generate_brief(frame, "sagemaker")
        finally:
            # Garder les réponses invalides même lorsque la publication est bloquée.
            s3.put_object(Bucket=SETTINGS.bucket, Key=trace_key,
                          Body=json.dumps(frame.attrs.get("agent_trace", []), ensure_ascii=False).encode(),
                          ContentType="application/json")
        key = f"reports/runs/{result['run_id']}/brief.md"
        s3.put_object(Bucket=SETTINGS.bucket, Key=key, Body=text.encode(),
                      ContentType="text/markdown; charset=utf-8")
        ai_report = {"status": "GENERATED", "key": key,
                               "trace_key": trace_key,
                               "documents_key": documents_key,
                               "endpoint": SETTINGS.llm_endpoint}
        print(f"[brief] rapport terminé → {key}", flush=True)
        return {"ai_report": ai_report}

    report_enabled = SETTINGS.generate_ai_report if generate_ai_report is None else generate_ai_report
    result["ai_report"] = {"status": "DISABLED"}
    if report_enabled:
        from concurrent.futures import ThreadPoolExecutor
        # Toute erreur remonte après terminaison des branches ; aucune publication partielle.
        with ThreadPoolExecutor(max_workers=2) as executor:
            jobs = [executor.submit(athena_branch), executor.submit(agent_branch)]
            updates = [job.result() for job in jobs]
        for update in updates:
            result.update(update)
    else:
        result.update(athena_branch())
        print("[brief] désactivé ; aucun appel LLM", flush=True)
    return result
