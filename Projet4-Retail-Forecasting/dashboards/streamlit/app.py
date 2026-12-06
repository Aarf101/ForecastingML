"""Dashboard Streamlit — prévision de la demande (rendu n°4 du PDF).

Lit les prévisions produites par le Batch Transform (``forecast/table/``) et
l'historique ``curated/``, en S3 si ``S3_BUCKET`` est configuré, sinon les
fichiers locaux. Aucune écriture : c'est un outil de lecture.

Lancement::

    make dashboard            # ou : streamlit run dashboards/streamlit/app.py
"""

from __future__ import annotations

import io
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from retail_forecast.config import ROOT, SETTINGS
from retail_forecast.ingest.storage import s3_client

BUCKET = SETTINGS.bucket


def _s3():
    """Même configuration S3 que l'ingestion, y compris s3mock en local."""
    return s3_client()


st.set_page_config(page_title="Retail ML Forecasting", page_icon="🛒", layout="wide")

if st.button("Actualiser les résultats"):
    st.cache_data.clear()
    st.rerun()


@st.cache_data(ttl=300, show_spinner=False)
def load_forecast() -> tuple[pd.DataFrame, str, dict]:
    """Prévisions et métriques liées au même manifeste, sinon fichiers locaux."""
    local = ROOT / "data" / "forecast" / "forecast.parquet"
    if BUCKET and not SETTINGS.s3_endpoint_url:
        try:
            from infra.sagemaker.lifecycle import read_active
            client = _s3()
            active, _etag = read_active(client)
            body = client.get_object(
                Bucket=BUCKET, Key=active["forecast_key"]
            )["Body"].read()
            frame = pd.read_parquet(io.BytesIO(body))
            frame.attrs["curated_prefix"] = active.get("curated_prefix", "curated/sales/")
            frame.attrs['chat_manifest'] = {k: active.get(k) for k in
                ('run_id', 'origin_date', 'model_package_arn', 'forecast_key')}
            frame.attrs['brief_metrics'] = active.get('metrics', {})
            frame.attrs["run_artifacts"] = {"Contrôles qualité": active.get("quality_key"),
                "KPI Athena": active.get("kpi_key"),
                "Rapport IA": active.get("ai_report", {}).get("key"),
                "Trace agent LLM": active.get("ai_report", {}).get("trace_key"),
                "Documents consultables par l’agent": active.get("ai_report", {}).get("documents_key")}
            return frame, f"s3://{BUCKET}", active.get("metrics", {})
        except Exception as exc:
            st.error(f"Prévisions actives AWS indisponibles ({type(exc).__name__}). "
                     "Terminer retail-csv-training avant de consulter le dashboard.")
            st.stop()
    if local.exists():
        return pd.read_parquet(local), "local", load_metrics()
    st.error("Aucune prévision trouvée : terminer un workflow de prévision.")
    st.stop()


@st.cache_data(ttl=300, show_spinner=False)
def load_history(prefix="curated/sales/") -> pd.DataFrame:
    """Historique des ventes : S3 (curated) sinon data/raw/."""
    if BUCKET:
        try:
            client = _s3()
            frames = []
            for page in client.get_paginator("list_objects_v2").paginate(
                Bucket=BUCKET, Prefix=prefix
            ):
                for obj in page.get("Contents", []):
                    if obj["Key"].endswith((".parquet", ".pq")):
                        body = client.get_object(Bucket=BUCKET, Key=obj["Key"])["Body"].read()
                        frames.append(pd.read_parquet(io.BytesIO(body)))
            if not frames:
                raise FileNotFoundError("aucune partition curated")
            df = pd.concat(frames, ignore_index=True)
            df["date"] = pd.to_datetime(df["date"])
            return df
        except Exception as exc:
            if not SETTINGS.s3_endpoint_url:
                st.error(f"Historique actif AWS indisponible ({type(exc).__name__}).")
                st.stop()
            st.warning(f"Historique S3 indisponible ({type(exc).__name__}) : repli local.")
    local_raw = ROOT / "data" / "raw" / "sales.parquet"
    if not local_raw.exists():
        st.error(
            "Historique introuvable : ni `curated/sales/` dans S3, ni "
            "`data/raw/sales.parquet` en local."
        )
        st.stop()
    df = pd.read_parquet(local_raw)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=300, show_spinner=False)
def load_metrics() -> dict:
    """Métriques du dernier entraînement (copie locale du rapport)."""
    for name in ("local_baseline.json",):
        path = ROOT / "reports" / name
        if path.exists():
            return json.loads(path.read_text())
    return {}  # sur SageMaker les métriques ne sont pas déposées avec l'app


forecast, source, metrics = load_forecast()
history = load_history(forecast.attrs.get("curated_prefix", "curated/sales/"))

st.title(f"🛒 Prévision de la demande — jusqu'à J+{forecast['horizon'].max()}")
st.caption("Cible : ventes observées ; la demande perdue pendant les ruptures n’est pas estimée.")
st.caption("Données : CSV importé via AWS." if forecast.attrs.get("curated_prefix", "").startswith("real/")
           else "Données : parcours historique antérieur ; ces résultats ne valident pas un nouvel import CSV.")
st.caption(
    f"source prévisions : {source} · origine {forecast['origin_date'].max()} · "
    f"modèle {forecast['model_version'].iloc[0]} ({forecast['model_job'].iloc[0]})"
)

# ---- filtres ---------------------------------------------------------------
stores = sorted(forecast["store_id"].unique())
with st.sidebar:
    st.header("Filtres")
    chosen_stores = st.multiselect("Magasins", stores, default=stores[:3])
    horizons = st.multiselect(
        "Horizons (jours)", sorted(forecast["horizon"].unique()),
        default=sorted(forecast["horizon"].unique())
    )
    st.divider()
    st.caption("WAPE du modèle (test) :")
    if "test_wape" in metrics and "baseline_wape" in metrics:
        wape_model = metrics["test_wape"]
        wape_base = metrics["baseline_wape"]
        st.metric("Modèle", f"{wape_model:.1%}", f"{100 * (wape_model - wape_base):+.1f} points vs baseline",
                  delta_color="inverse")  # WAPE plus bas = meilleur : baisse en vert
        st.metric("Baseline saisonnière", f"{wape_base:.1%}")
    else:
        st.caption("Métriques d'évaluation indisponibles.")

view = forecast[forecast["store_id"].isin(chosen_stores or stores)]
view = view[view["horizon"].isin(horizons or sorted(forecast["horizon"].unique()))]

# ---- KPI -------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Unités prévues", f"{view['forecast_units'].sum():,.0f}")
k2.metric("Séries couvertes", f"{view[['store_id', 'item_id']].drop_duplicates().shape[0]:,}")
k3.metric("Dates cibles", view["target_date"].nunique())
k4.metric("Plage des horizons", f"J+{view.horizon.min()} à J+{view.horizon.max()}")

# ---- prévu vs réalisé ------------------------------------------------------
st.subheader("Prévu vs réalisé — une série")
series = (
    view.groupby(["store_id", "item_id"])["forecast_units"].sum().sort_values(ascending=False)
)
if len(series):
    store, item = series.index[0]
    c1, c2 = st.columns([2, 1])
    with c1:
        label = st.selectbox(
            "Série (magasin · article)",
            [f"{s} · {i}" for s, i in series.index[:50]],
        )
        store, item = (part.strip() for part in label.split("·"))
        hist = history[
            (history["store_id"] == store) & (history["item_id"] == item)
        ].sort_values("date").tail(120)
        fut = view[
            (view["store_id"] == store) & (view["item_id"] == item)
        ].sort_values("target_date")

        fig = px.line(hist, x="date", y="units", labels={"units": "unités", "date": ""})
        fig.update_traces(name="réalisé", line_color="#7aa2f7")
        if len(fut):
            fig.add_scatter(
                x=fut["target_date"],
                y=fut["forecast_units"],
                mode="lines+markers",
                name="prévision",
                line=dict(color="#f7a85b", dash="dash"),
            )
        if {"p10", "p90"}.issubset(fut.columns) and len(fut):
            fig.add_scatter(x=fut["target_date"], y=fut["p10"], mode="lines",
                            line=dict(width=0), name="P10", showlegend=False)
            fig.add_scatter(x=fut["target_date"], y=fut["p90"], mode="lines", fill="tonexty",
                            fillcolor="rgba(247,168,91,0.20)", line=dict(width=0),
                            name="P10–P90 (80 % nominal)")
            st.caption("Intervalle P10/P90 : régressions quantiles calibrées (conformal) sur la validation ; 80 % visé en moyenne, sans garantie par série.")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10),
                          legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")
    with c2:
        total_hist = hist["units"].tail(28).mean()
        total_fut = fut["forecast_units"].mean() if len(fut) else 0
        st.metric("Moyenne 28 j réalisée", f"{total_hist:.1f} u/j")
        st.metric("Moyenne prévue", f"{total_fut:.1f} u/j",
                  f"{(total_fut - total_hist) / total_hist:+.1%}" if total_hist else None)
        st.caption("Un écart fort signale un pic attendu (promo, férié) "
                   "ou une dérive du modèle.")

# ---- top articles ----------------------------------------------------------
left, right = st.columns(2)
with left:
    st.subheader("Top 10 articles — unités prévues")
    top = (
        view.groupby("item_id")["forecast_units"].sum().sort_values(ascending=False).head(10)
    )
    fig = px.bar(top[::-1], orientation="h", labels={"value": "unités", "item_id": ""})
    fig.update_layout(height=360, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

with right:
    st.subheader("Prévisions par magasin")
    by_store = view.groupby("store_id")["forecast_units"].sum().sort_values(ascending=False)
    fig = px.bar(by_store, labels={"value": "unités", "store_id": ""})
    # Identifiants de magasin : axe catégoriel (sinon « 1 » devient une échelle 0,6–1,4).
    fig.update_xaxes(type="category", title_text="magasin")
    fig.update_layout(height=360, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

# ---- liste de risque -------------------------------------------------------
st.subheader("⚠️ Séries à surveiller (volatilité élevée)")
recent = history[history["date"] > history["date"].max() - pd.Timedelta(days=28)]
stats = (
    recent.groupby(["store_id", "item_id"])["units"]
    .agg(moyenne="mean", ecart_type="std")
    .reset_index()
)
stats["variation"] = stats["ecart_type"] / stats["moyenne"].replace(0, pd.NA)
# Sous 1 unité/jour, le coefficient de variation explose sans enjeu de stock :
# ces séries quasi vides masqueraient les séries volatiles qui comptent.
MIN_DAILY_UNITS = 1.0
risk = (
    stats[stats["moyenne"] >= MIN_DAILY_UNITS].merge(
        view.groupby(["store_id", "item_id"])["forecast_units"].sum().reset_index(),
        on=["store_id", "item_id"],
        how="inner",
    )
    .sort_values("variation", ascending=False)
    .head(15)
)
st.dataframe(
    risk.rename(
        columns={
            "store_id": "magasin",
            "item_id": "article",
            "moyenne": "ventes moy. 28 j",
            "ecart_type": "écart-type",
            "variation": "coefficient de variation",
            "forecast_units": "unités prévues",
        }
    ),
    width="stretch",
    hide_index=True,
)
st.caption(
    "Coefficient de variation = écart-type / moyenne sur 28 jours. "
    "Plus il est élevé, plus les ventes observées sont irrégulières ; "
    "séries sous 1 unité/jour exclues. "
    "Une décision de stock exige aussi délais, coûts et niveau de service."
)

with st.expander("Télécharger les prévisions (CSV)"):
    st.download_button(
        "forecast.csv",
        view.to_csv(index=False).encode("utf-8"),
        file_name="forecast.csv",
        mime="text/csv",
    )


if forecast.attrs.get("run_artifacts"):
    with st.expander("Contrôles et rapports du lot actif"):
        for label, key in forecast.attrs["run_artifacts"].items():
            if not key:
                continue
            try:
                data = _s3().get_object(Bucket=BUCKET, Key=key)["Body"].read()
                if label == "Rapport IA" and key.endswith('.md'):
                    st.markdown(data.decode('utf-8'))
                st.download_button(label, data, file_name=key.rsplit("/", 1)[-1],
                                   mime="text/markdown" if key.endswith(".md") else "application/json")
            except Exception as exc:
                st.warning(f"{label} indisponible ({type(exc).__name__}).")


st.subheader('Discuter avec l’agent des prévisions')
st.caption('Questions et suivis sur les sorties du modèle actif. Aucun entraînement, achat ou changement '
           'de prévision. La mémoire reste dans cette session et est effacée quand le lot change. '
           'Le LLM choisit les outils et une réponse factuelle encadrée. '
           'Un endpoint LLM existant est nécessaire ; chaque question appelle cet endpoint.')
chat_manifest = forecast.attrs.get('chat_manifest', {})
chat_run = chat_manifest.get('run_id') or chat_manifest.get('forecast_key') or source
if 'chat_messages' not in st.session_state or st.session_state.get('chat_run') != chat_run:
    st.session_state.chat_run = chat_run
    st.session_state.chat_messages = []
if st.button('Effacer la conversation'):
    st.session_state.chat_messages = []
for message in st.session_state.chat_messages:
    with st.chat_message(message['role']):
        st.write(message['content'])
        if message.get('observations'):
            with st.expander('Observations et sources consultées'):
                st.json(message['observations'])
question = st.chat_input('Exemple : le modèle fait-il mieux que la baseline ?', max_chars=2000,
                         disabled=not (BUCKET and not SETTINGS.s3_endpoint_url))
if question:
    with st.chat_message('user'):
        st.write(question)
    try:
        from retail_forecast.agent.conversation import answer_question
        from retail_forecast.agent.documents import load_documents
        with st.spinner('L’agent consulte le modèle actif et les documents…'):
            chat_frame = forecast.copy()
            chat_frame.attrs['agent_documents'] = load_documents(_s3(), BUCKET)
            reply = answer_question(chat_frame, question, st.session_state.chat_messages)
        st.session_state.chat_messages.extend([
            {'role': 'user', 'content': question},
            {'role': 'assistant', 'content': reply['answer'], 'observations': reply['observations']}])
        st.session_state.chat_messages = st.session_state.chat_messages[-12:]
        st.rerun()
    except Exception as exc:
        st.error(f'Conversation indisponible : {exc}. Les prévisions restent inchangées.')
