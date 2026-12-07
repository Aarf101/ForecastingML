"""Agent de prévision LangChain, SageMaker sur AWS ou Ollama en local.

C'est la boîte « Rapport IA » du diagramme d'inférence : l'agent choisit des
outils de lecture, observe leurs résultats et propose des recommandations.
Il utilise l'endpoint SageMaker configuré ou Ollama en développement local.

Sortie : ``reports/weekly_brief.md`` en local et, si ``S3_BUCKET`` est
configuré, ``s3://bucket/reports/weekly_brief_<date>.md``.

Usage::

    python -m retail_forecast.agent.brief
    python -m retail_forecast.agent.brief --model qwen2.5:3b --no-s3
"""

from __future__ import annotations

import argparse
import io
import json
import urllib.request
from datetime import datetime, timezone
from functools import lru_cache

import pandas as pd

from retail_forecast.config import ROOT, SETTINGS

PROMPT = """Prévisions ponctuelles par horizon : {totaux}.
Ces horizons sont des dates isolées, pas des cumuls hebdomadaires.
Magasins aux volumes prévus les plus élevés : {magasins}.
Séries aux volumes prévus les plus élevés : {volatiles}.
Évaluation : {qualite}.
FAITS_VALIDES_JSON: {faits_json}
ACTIONS_VALIDES_JSON: {actions_json}
Réponds uniquement en JSON avec deux clés : "analyse" et "actions".
Pour "analyse", recopie EXACTEMENT les trois phrases de FAITS_VALIDES_JSON,
dans leur ordre, sans reformulation ni ajout. Pour "actions", choisis exactement
deux phrases différentes de ACTIONS_VALIDES_JSON, recopiées sans modification.
Ne crée aucune phrase : les agrégats ne permettent pas une analyse individuelle
de qualité, de tendance, de rupture ou de production.
"""


def _choices_from_prompt(prompt: str) -> dict[str, list[str]]:
    """Extrait les listes JSON autorisées présentes dans le gabarit de prompt."""
    return {
        line.split(": ", 1)[0]: json.loads(line.split(": ", 1)[1])
        for line in prompt.splitlines()
        if line.startswith(("FAITS_VALIDES_JSON: ", "ACTIONS_VALIDES_JSON: "))
    }


def _ollama(prompt: str, model: str, base_url: str, timeout: int = 180) -> str:
    """Appelle l'API /api/generate d'Ollama (pas de SDK : une requête HTTP)."""
    output_format: str | dict = "json"
    choices = _choices_from_prompt(prompt)
    if choices:
        # Le décodage contraint complète la validation après génération.
        output_format = {"type": "object", "additionalProperties": False,
            "properties": {
                "analyse": {"const": choices["FAITS_VALIDES_JSON"]},
                "actions": {"type": "array", "items": {"type": "string", "enum": choices["ACTIONS_VALIDES_JSON"]},
                            "minItems": 2, "maxItems": 2}},
            "required": ["analyse", "actions"]}
    request_payload = {"model": model, "prompt": prompt, "stream": False,
                       "options": {"temperature": 0, "seed": 42}}
    if not prompt.startswith(('AGENT_PLAN\n', 'AGENT_REPORT\n')):
        request_payload['format'] = output_format
    payload = json.dumps(request_payload).encode()
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())["response"].strip()


@lru_cache(maxsize=4)
def _report_digit_tokens(endpoint: str) -> list[int]:
    """Vérifie le modèle avant d'appliquer les identifiants de son tokenizer."""
    import boto3
    client = boto3.client('sagemaker', region_name=SETTINGS.region)
    detail = client.describe_endpoint(EndpointName=endpoint)
    config = client.describe_endpoint_config(EndpointConfigName=detail['EndpointConfigName'])
    for variant in config['ProductionVariants']:
        model = client.describe_model(ModelName=variant['ModelName'])
        if model.get('PrimaryContainer', {}).get('Environment', {}).get('HF_MODEL_ID') != 'Qwen/Qwen2.5-0.5B-Instruct':
            return []
    # Tokenizer Qwen vérifié, révision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 :
    # les chiffres ASCII individuels sont les tokens 15 à 24. Le validateur reste actif.
    return list(range(15, 25))


def _sagemaker(prompt: str, endpoint: str) -> str:
    """Appelle l'endpoint Hugging Face sur SageMaker (remplace Bedrock)."""
    import boto3
    from botocore.config import Config

    kwargs: dict = {
        "region_name": SETTINGS.region,
        "config": Config(read_timeout=300, retries={"mode": "adaptive", "total_max_attempts": 12}),
    }
    if SETTINGS.s3_access_key:
        kwargs["aws_access_key_id"] = SETTINGS.s3_access_key
        kwargs["aws_secret_access_key"] = SETTINGS.s3_secret_key
    client = boto3.client("sagemaker-runtime", **kwargs)
    # Qwen2.5-0.5B-Instruct sur le conteneur HF n'a pas le décodage grammatical
    # d'Ollama : on amorce le préfixe JSON assistant avec les trois faits
    # imposés et la première action pour que la complétion déterministe
    # choisisse la seconde action valide et referme l'objet JSON.
    choices = _choices_from_prompt(prompt)
    prefix = ""
    if {"FAITS_VALIDES_JSON", "ACTIONS_VALIDES_JSON"} <= set(choices) and choices["ACTIONS_VALIDES_JSON"]:
        facts_json = json.dumps(choices["FAITS_VALIDES_JSON"], ensure_ascii=False)
        first_action = json.dumps(choices["ACTIONS_VALIDES_JSON"][0], ensure_ascii=False)
        prefix = f'{{"analyse": {facts_json}, "actions": [{first_action}, "'
    agent_mode = prompt.startswith(('AGENT_PLAN\n', 'AGENT_REPORT\n', 'AGENT_CHAT_PLAN\n'))
    report_prefix = 'Vérifier ' if prompt.startswith('AGENT_REPORT\n') else ''
    chat = (
        "<|im_start|>system\n" +
        ("Tu es un analyste supply chain. Complète uniquement l'objet JSON "
        "commencé par l'assistant avec exactement une deuxième phrase issue de "
        "ACTIONS_VALIDES_JSON, puis ferme le tableau et l'objet JSON avec ]}, "
        "sans Markdown ni texte hors de cet objet." if prefix else
        "Tu rédiges uniquement en français. Termine une courte recommandation de vérification, sans affirmer de faits nouveaux et sans parler de demande perdue." if report_prefix else
        "You are a sales analyst. Follow the user's response format exactly. Tool names are English; recommendations are French." if agent_mode else
        "Tu es un agent analyste supply chain. Respecte le protocole JSON et les outils décrits par l'utilisateur. "
        "Réponds uniquement avec l'objet JSON de la prochaine action ou de la réponse finale.")
        + "<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{prefix or report_prefix}"
    )
    payload = {
        "inputs": chat,
        "parameters": {
            "max_new_tokens": (12 if prompt.startswith(('AGENT_PLAN\n', 'AGENT_CHAT_PLAN\n')) else 96) if agent_mode else 64 if prefix else 400,
            "do_sample": False,
            "return_full_text": False,
        },
    }
    if report_prefix:
        tokens = _report_digit_tokens(endpoint)
        if tokens:
            payload['parameters']['suppress_tokens'] = tokens
    response = client.invoke_endpoint(
        EndpointName=endpoint,
        ContentType="application/json",
        Body=json.dumps(payload).encode("utf-8"),
    )
    body = json.loads(response["Body"].read())
    text = body[0]["generated_text"] if isinstance(body, list) else str(body)
    text = text.strip()
    if report_prefix and not text.lower().startswith('vérifier'):
        text = report_prefix + text
    if prefix and not text.startswith(("{", "```")):
        text = text.lstrip().removeprefix('"')
        end = text.find('"')
        if end != -1:
            text = f'{prefix}{text[:end]}"' + "]}"
    return text


def generate(prompt: str, provider: str, *, model=None, base_url=None) -> str:
    """Choisit le backend LLM (``ollama`` en local, ``sagemaker`` sur AWS)."""
    if provider == "ollama":
        return _ollama(prompt, model or SETTINGS.ollama_model, base_url or SETTINGS.ollama_base_url)
    if provider == "sagemaker":
        return _sagemaker(prompt, SETTINGS.llm_endpoint)
    raise SystemExit(f"provider inconnu : {provider}")


def _load_forecast() -> pd.DataFrame:
    """Prévisions : S3 si configuré, sinon copie locale."""
    if SETTINGS.bucket and not SETTINGS.s3_endpoint_url:
        from retail_forecast.ingest.storage import s3_client
        from infra.sagemaker.lifecycle import read_active

        try:
            client = s3_client()
            active, _etag = read_active(client)
            body = client.get_object(
                Bucket=SETTINGS.bucket, Key=active["forecast_key"]
            )["Body"].read()
            forecast = pd.read_parquet(io.BytesIO(body))
            # Le contexte voyage avec les lignes, même si une publication survient ensuite.
            forecast.attrs["brief_metrics"] = active.get("metrics", {})
            forecast.attrs["active_manifest"] = active
            forecast.attrs["active_manifest_etag"] = _etag
            return forecast
        except Exception as exc:
            raise RuntimeError("prévisions actives AWS indisponibles") from exc
    return pd.read_parquet(ROOT / "data" / "forecast" / "forecast.parquet")


def _load_metrics() -> dict:
    if SETTINGS.bucket and not SETTINGS.s3_endpoint_url:
        # Sans instantané lié aux prévisions, aucune métrique cloud n'est attribuable.
        return {}
    path = ROOT / "reports" / "local_baseline.json"
    return json.loads(path.read_text()) if path.exists() else {}


def prompt_inputs(forecast: pd.DataFrame) -> dict:
    """Agrège les prévisions puis remplit le gabarit du prompt."""
    totaux = (
        forecast.groupby("horizon")["forecast_units"].sum().round(0).astype(int).to_dict()
    )
    magasins = (
        forecast.groupby("store_id")["forecast_units"]
        .sum()
        .sort_values(ascending=False)
        .head(3)
        .round(0)
        .astype(int)
        .to_dict()
    )
    series = (
        forecast.groupby(["store_id", "item_id"])["forecast_units"]
        .sum()
        .sort_values(ascending=False)
        .head(3)
    )
    metrics = forecast.attrs.get("brief_metrics")
    if metrics is None:
        metrics = _load_metrics()
    if "test_wape" in metrics and "baseline_wape" in metrics:
        quality = (f"WAPE modèle {metrics['test_wape']:.1%}, "
                   f"baseline {metrics['baseline_wape']:.1%}")
        if "test_bias" in metrics:
            quality += f", biais {metrics['test_bias']:+.1%}"
    else:
        quality = "métriques indisponibles ; qualité non évaluée"
    return dict(
        totaux=", ".join(f"J+{h} : {v} u" for h, v in sorted(totaux.items())),
        magasins=", ".join(f"{s} ({v} u)" for s, v in magasins.items()),
        volatiles=", ".join(f"{s}/{i} ({v:.0f} u)" for (s, i), v in series.items()),
        qualite=quality,
        faits_json=json.dumps([
            f"Le volume total prévu sur les {len(totaux)} horizons est de {forecast.forecast_units.sum():.0f} unités.",
            f"Le magasin au plus fort volume cumulé prévu est {next(iter(magasins))} avec {next(iter(magasins.values()))} unités.",
            f"Évaluation globale : {quality}.",
        ], ensure_ascii=False),
        actions_json=json.dumps([
            "Vérifier les stocks disponibles avant de décider des réassorts.",
            "Planifier les livraisons après vérification des délais fournisseurs.",
            "Examiner les intervalles P10/P90 avec le responsable des achats.",
            "Comparer les prévisions aux ventes observées dès leur disponibilité.",
        ], ensure_ascii=False),
    )


def build_prompt(forecast: pd.DataFrame) -> str:
    """Gabarit pur utilisable dans les tests sans backend LLM."""
    return PROMPT.format(**prompt_inputs(forecast))


def validate_brief(text: str, context: str) -> str:
    """Refuse les sorties mal formées et les chiffres absents du contexte."""
    import re
    payload = text.strip()
    # Les modèles instruct entourent parfois un JSON valide de ```json malgré
    # le contrat. On retire uniquement cette enveloppe, puis on applique les
    # mêmes contrôles métier stricts au document obtenu.
    fenced = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", payload, flags=re.DOTALL)
    document = json.loads(fenced.group(1) if fenced else payload)
    if set(document) != {"analyse", "actions"}:
        raise ValueError("structure du rapport LLM invalide")
    for key, size in [("analyse", 3), ("actions", 2)]:
        if not isinstance(document[key], list) or len(document[key]) != size or not all(isinstance(v, str) and v.strip() for v in document[key]):
            raise ValueError("nombre de phrases LLM incorrect")
    result = " ".join(document["analyse"]) + "\n\n" + " ".join(document["actions"])
    numbers = lambda value: {float(v.replace(",", ".")) for v in re.findall(r"\d+(?:[.,]\d+)?", value)}
    if not numbers(result).issubset(numbers(context)):
        raise ValueError("chiffre LLM absent du contexte : publication bloquée")
    if re.search(r"stable|stabilité|volatil", result, re.IGNORECASE):
        raise ValueError("propriété non mesurée dans le rapport LLM")
    allowed = {}
    for line in context.splitlines():
        for prefix in ("FAITS_VALIDES_JSON: ", "ACTIONS_VALIDES_JSON: "):
            if line.startswith(prefix):
                allowed[prefix] = json.loads(line[len(prefix):])
    if allowed:
        if (document['analyse'] != allowed['FAITS_VALIDES_JSON: ']
                or len(set(document['actions'])) != 2
                or any(action not in allowed['ACTIONS_VALIDES_JSON: '] for action in document['actions'])):
            raise ValueError("affirmation LLM non autorisée : publication bloquée")
    return result


def generate_summary(forecast: pd.DataFrame, provider: str, *, model=None, base_url=None) -> str:
    """Chaîne LangChain : agrégation, gabarit de prompt, génération textuelle."""
    from langchain_core.prompts import PromptTemplate
    from langchain_core.runnables import RunnableLambda

    def complete(prompt):
        context = prompt.to_string()
        raw = generate(context, provider, model=model, base_url=base_url)
        return validate_brief(raw, context)

    chain = (RunnableLambda(prompt_inputs) | PromptTemplate.from_template(PROMPT)
             | RunnableLambda(complete))
    return chain.invoke(forecast)


def generate_brief(forecast: pd.DataFrame, provider: str, *, model=None, base_url=None) -> str:
    """Exécute l'agent à outils et attache sa trace au même instantané."""
    from retail_forecast.agent.analyst import AgentRunError, run_agent

    try:
        result = run_agent(forecast, lambda prompt: generate(
            prompt, provider, model=model, base_url=base_url))
    except AgentRunError as exc:
        forecast.attrs["agent_trace"] = exc.trace
        raise
    forecast.attrs["agent_trace"] = result["trace"]
    return result["text"]


def publish_active_report(client, forecast: pd.DataFrame, text: str) -> dict:
    """Ajoute un rapport au même lot actif par CAS, sans changer ses prévisions."""
    import uuid
    from infra.sagemaker.lifecycle import publish

    active = forecast.attrs['active_manifest']
    etag = forecast.attrs['active_manifest_etag']
    prefix = f"reports/runs/{active['run_id']}/agent/{uuid.uuid4().hex}"
    report = {'status': 'GENERATED', 'key': prefix + '/brief.md',
              'trace_key': prefix + '/agent_trace.json',
              'documents_key': prefix + '/documents.json', 'endpoint': SETTINGS.llm_endpoint}
    client.put_object(Bucket=SETTINGS.bucket, Key=report['key'], Body=text.encode('utf-8'),
                      ContentType='text/markdown; charset=utf-8')
    for key, value in [(report['trace_key'], forecast.attrs['agent_trace']),
                       (report['documents_key'], forecast.attrs.get('agent_documents', []))]:
        client.put_object(Bucket=SETTINGS.bucket, Key=key,
                          Body=json.dumps(value, ensure_ascii=False).encode(), ContentType='application/json')
    updated = {**active, 'ai_report': report}
    publish(client, updated, active.get('previous'), etag)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Agent analyste des prévisions (SageMaker ou Ollama).")
    parser.add_argument("--model", default=SETTINGS.ollama_model)
    parser.add_argument("--base-url", default=SETTINGS.ollama_base_url)
    parser.add_argument("--no-s3", action="store_true")
    parser.add_argument('--live-endpoint', action='store_true',
                        help="l'outil forecast interroge l'endpoint SageMaker du modèle actif s'il est InService")
    parser.add_argument('--attach-active', action='store_true',
                        help='lier le rapport au lot actif sans recalculer de prévisions')
    parser.add_argument(
        "--provider", default=SETTINGS.llm_provider, choices=["ollama", "sagemaker"]
    )
    args = parser.parse_args(argv)
    if args.attach_active and (args.no_s3 or args.provider != 'sagemaker' or not SETTINGS.bucket or SETTINGS.s3_endpoint_url):
        parser.error('--attach-active exige SageMaker et S3 AWS, sans --no-s3')

    forecast = _load_forecast()
    if SETTINGS.bucket and not SETTINGS.s3_endpoint_url:
        from retail_forecast.agent.documents import load_documents
        from retail_forecast.ingest.storage import s3_client
        forecast.attrs["agent_documents"] = load_documents(s3_client(), SETTINGS.bucket)
    if args.live_endpoint:
        from infra.sagemaker.deploy import live_forecaster
        forecast.attrs["live_forecast"] = live_forecaster()
    print(f"[brief] provider {args.provider} · {len(forecast):,} prévisions agrégées")
    text = generate_brief(forecast, args.provider, model=args.model, base_url=args.base_url)

    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    content = f"# Brief ventes — {day}\n\n{text}\n"
    out = ROOT / "reports" / "weekly_brief.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    trace = json.dumps(forecast.attrs["agent_trace"], ensure_ascii=False, indent=2)
    out.with_suffix(".trace.json").write_text(trace, encoding="utf-8")
    print(content)
    print(f"[brief] écrit {out.relative_to(ROOT)}")

    if args.attach_active:
        report = publish_active_report(s3_client(), forecast, text)
        print(f"[brief] lié au lot actif : s3://{SETTINGS.bucket}/{report['key']}")
        return 0

    if SETTINGS.bucket and not args.no_s3:
        from retail_forecast.ingest.storage import s3_client

        key = f"reports/weekly_brief_{day}.md"
        s3_client().put_object(
            Bucket=SETTINGS.bucket,
            Key=key,
            Body=content.encode("utf-8"),
            ContentType="text/markdown",
        )
        s3_client().put_object(Bucket=SETTINGS.bucket,
                              Key=key.removesuffix(".md") + ".trace.json",
                              Body=trace.encode("utf-8"), ContentType="application/json")
        print(f"[brief] écrit s3://{SETTINGS.bucket}/{key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
