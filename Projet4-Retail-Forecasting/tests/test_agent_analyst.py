"""Agent : choix des outils, ancrage au lot et arrêt borné sans AWS."""

import json

import pandas as pd
import pytest

from retail_forecast.agent.analyst import run_agent


@pytest.fixture
def forecast():
    frame = pd.DataFrame({"store_id": ["A", "B"], "item_id": ["X", "X"],
                          "horizon": [1, 1], "forecast_units": [10., 20.],
                          "p10": [5., 15.], "p90": [18., 30.]})
    frame.attrs["brief_metrics"] = {"test_wape": .2}
    return frame


def final(evidence=None, text="Comparer les prévisions aux ventes observées."):
    evidence = evidence or ["summary", "quality"]
    return {"final": {"evidence": evidence,
            "recommendations": [{"text": text, "evidence": ["quality"]}]}}


def sequence(responses):
    iterator = iter(responses)
    return lambda prompt: json.dumps(next(iterator))


def test_agent_observes_tools_before_deciding_next_action(forecast):
    prompts = []
    def model(prompt):
        prompts.append(prompt)
        if len(prompts) == 1:
            return '{"tool":"summary","arguments":{}}'
        assert '"units_by_horizon": {"1": 30.0}' in prompt
        if len(prompts) == 2:
            return '{"tool":"quality","arguments":{}}'
        assert '"test_wape": 0.2' in prompt
        return json.dumps(final())
    result = run_agent(forecast, model)
    assert result["status"] == "COMPLETED"
    assert [t.get("tool") for t in result["trace"][:2]] == ["summary", "quality"]
    assert "historical_holdout_metrics" in result["text"]


def test_agent_queries_store_and_uncertainty(forecast):
    result = run_agent(forecast, sequence([
        {"tool": "series", "arguments": {"store_id": "A"}},
        {"tool": "uncertainty", "arguments": {}},
        {"tool": "summary", "arguments": {}},
        {"tool": "quality", "arguments": {}},
        final(["summary", "quality", "series", "uncertainty"])]))
    assert result["trace"][0]["observation"]["top_series"] == [
        {"store_id": "A", "item_id": "X", "forecast_units": 10.}]
    assert result["trace"][1]["observation"]["available"]


@pytest.mark.parametrize("bad", [
    {"tool": "delete_bucket", "arguments": {}},
    {"tool": "summary", "arguments": {"code": "x"}},
    final(),
])
def test_agent_rejects_invalid_action_and_can_recover(forecast, bad):
    result = run_agent(forecast, sequence([bad,
        {"tool": "summary", "arguments": {}},
        {"tool": "quality", "arguments": {}}, final()]))
    assert "error" in result["trace"][0]


@pytest.mark.parametrize("answer", [final(["summary", "quality", "series"]),
    final(text="Commander 999 unités."),
    {"final": {"evidence": ["summary", "quality"], "recommendations": []}}])
def test_agent_blocks_unsupported_final_and_exhausts_budget(forecast, answer):
    with pytest.raises(RuntimeError, match="budget"):
        run_agent(forecast, sequence([
            {"tool": "summary", "arguments": {}},
            {"tool": "quality", "arguments": {}}, answer]), max_steps=3)


def test_brief_runs_agent_and_preserves_trace(forecast, monkeypatch):
    from retail_forecast.agent import brief
    responses = sequence([{"tool": "summary", "arguments": {}},
                          {"tool": "quality", "arguments": {}}, final()])
    monkeypatch.setattr(brief, "generate", lambda prompt, *a, **kw: responses(prompt))
    assert "Recommandations" in brief.generate_brief(forecast, "sagemaker")
    assert len(forecast.attrs["agent_trace"]) == 3


def test_quality_tool_retains_per_horizon_metrics(forecast):
    forecast.attrs["brief_metrics"] = {"1": {"test_wape": .25}}
    result = run_agent(forecast, sequence([
        {"tool": "summary", "arguments": {}},
        {"tool": "quality", "arguments": {}}, final()]))
    assert result["trace"][1]["observation"]["historical_holdout_by_horizon"] == {
        "1": {"test_wape": .25}}


def test_agent_accepts_first_of_consecutive_tool_objects(forecast):
    replies = iter(['{"tool":"summary","arguments":{}}\n{"tool":"quality","arguments":{}}',
                    '{"tool":"quality","arguments":{"query":"qualite"}}', json.dumps(final())])
    result = run_agent(forecast, lambda prompt: next(replies))
    assert [step.get('tool') for step in result['trace'][:2]] == ['summary','quality']
    assert result['trace'][1]['arguments'] == {}
    assert result['trace'][1]['requested_arguments'] == {'query':'qualite'}


def test_agent_rejects_trailing_prose_and_preserves_failure_trace(forecast):
    from retail_forecast.agent.analyst import AgentRunError
    with pytest.raises(AgentRunError) as error:
        run_agent(forecast, lambda prompt: '{"tool":"summary","arguments":{}} delete data', max_steps=1)
    assert error.value.trace[0]['error']


def test_plain_tool_protocol_writes_a_sourced_recommendation(forecast):
    replies=iter(['summary','quality','uncertainty','finish','Comparer les prévisions aux ventes observées.'])
    prompts=[]
    def model(prompt):
        prompts.append(prompt)
        return next(replies)
    result=run_agent(forecast,model)
    assert result['status']=='COMPLETED'
    assert len(prompts)==5
    assert all(p.startswith('AGENT_PLAN\n') for p in prompts[:-1])
    assert prompts[-1].startswith('AGENT_REPORT\n')
    assert result['trace'][-1]['final']['evidence']==['quality','summary','uncertainty']
    assert 'Comparer les prévisions' in result['text']


def test_plain_protocol_preserves_validation_of_recommendations(forecast):
    replies=iter(['summary','quality','finish','Commander 999 unités.','Vérifier les stocks disponibles.'])
    result=run_agent(forecast,lambda prompt:next(replies))
    assert result['trace'][3]['error']
    assert '999' not in result['text']
    assert 'Vérifier les stocks' in result['text']


def test_agent_reserves_last_call_for_report(forecast):
    replies=iter(['summary=forecast volumes; quality=historical evaluation', 'quality', 'Vérifier les stocks.'])
    prompts=[]
    def model(prompt):
        prompts.append(prompt)
        return next(replies)
    result=run_agent(forecast,model,max_steps=3)
    assert prompts[-1].startswith('AGENT_REPORT\n')
    assert any(step.get('action')=='budget_finish' for step in result['trace'])
    assert result['status']=='COMPLETED'


def test_attaching_report_preserves_model_and_forecast_and_uses_cas(forecast, monkeypatch):
    from unittest.mock import Mock
    from retail_forecast.agent import brief
    from infra.sagemaker import lifecycle
    active={'run_id':'a'*32,'forecast_key':'forecast/runs/a/forecast.parquet',
            'model_package_arn':'model/12','origin_date':'2017-08-15','metrics':{'test_wape':.2},
            'previous':{'run_id':'previous'},'ai_report':{'status':'DISABLED'}}
    forecast.attrs.update(active_manifest=active,active_manifest_etag='original-etag',agent_trace=[{'tool':'summary'}])
    publish=Mock();monkeypatch.setattr(lifecycle,'publish',publish)
    s3=Mock()
    report=brief.publish_active_report(s3,forecast,'Vérifier les stocks.')
    candidate=publish.call_args.args[1]
    assert {k:v for k,v in candidate.items() if k!='ai_report'}=={k:v for k,v in active.items() if k!='ai_report'}
    assert publish.call_args.args[3]=='original-etag'
    assert report['key'].startswith('reports/runs/' + active['run_id'] + '/agent/')
    assert all(c.kwargs['Key'].startswith('reports/') for c in s3.put_object.call_args_list)
    assert active['ai_report']['status']=='DISABLED'


@pytest.mark.parametrize('text', ['Improve communication and transparency.',
    'Vérifier the forecasts before delivery.', 'Vérifier la demande perdue pendant les ruptures.'])
def test_agent_rejects_wrong_language_and_lost_demand(forecast,text):
    replies=iter(['summary','quality',json.dumps(final(text=text))])
    with pytest.raises(RuntimeError,match='budget'):
        run_agent(forecast,lambda prompt:next(replies),max_steps=3)


def test_writing_context_keeps_numbers_in_evidence_only():
    from retail_forecast.agent.analyst import writing_context
    observations={'summary':{'units_by_horizon':{'1':12345.5},'meaning':'Volumes prévus.'},
                  'quality':{'historical_holdout_metrics':{'test_wape':.2,'baseline_wape':.3,'test_bias':.01}},
                  'documents':{'matches':[{'text':'Consulter le journal du 2026-12-02.'}]}}
    context=writing_context(observations)
    assert context['quality']['model_better_than_baseline'] is True
    assert context['quality']['bias_direction']=='surestimation'
    assert '12345' not in json.dumps(context)
    assert '2026' not in json.dumps(context)
    assert observations['summary']['units_by_horizon']['1']==12345.5


def test_report_keeps_one_sentence_and_audits_full_model_response(forecast):
    raw='Vérifier les stocks disponibles. Une autre phrase hors de la recommandation.'
    replies=iter(['summary','quality','finish',raw])
    result=run_agent(forecast,lambda prompt:next(replies))
    assert result['trace'][-1]['response']==raw
    assert result['trace'][-1]['final']['recommendations'][0]['text']=='Vérifier les stocks disponibles.'
    assert 'Une autre phrase' not in result['text']


@pytest.mark.parametrize('model_id,expected', [('Qwen/Qwen2.5-0.5B-Instruct',True),('another/model',False)])
def test_digit_suppression_requires_verified_model_identity(monkeypatch,model_id,expected):
    import boto3
    from unittest.mock import Mock
    from retail_forecast.agent import brief
    client=Mock()
    client.describe_endpoint.return_value={'EndpointConfigName':'config'}
    client.describe_endpoint_config.return_value={'ProductionVariants':[{'ModelName':'model'}]}
    client.describe_model.return_value={'PrimaryContainer':{'Environment':{'HF_MODEL_ID':model_id}}}
    monkeypatch.setattr(boto3,'client',lambda *a,**kw:client)
    brief._report_digit_tokens.cache_clear()
    try:
        tokens=brief._report_digit_tokens('test-endpoint')
        assert bool(tokens)==expected
    finally:
        brief._report_digit_tokens.cache_clear()


def test_plan_prompt_lists_only_allowed_tools_and_maps_echoed_description(forecast):
    # Réponse observée avec Qwen2.5-0.5B : la description recopiée au lieu du nom.
    replies = iter(['Forecast volumes.', 'historical model evaluation', 'Vérifier les stocks.'])
    prompts = []
    def model(prompt):
        prompts.append(prompt)
        return next(replies)
    result = run_agent(forecast, model, max_steps=3)
    assert 'SageMaker model predictions' not in prompts[0]
    assert [s['tool'] for s in result['trace'] if 'tool' in s] == ['summary', 'quality']
    assert result['status'] == 'COMPLETED'


def test_forecast_tool_prefers_live_endpoint_and_falls_back_to_batch(forecast):
    from retail_forecast.agent.analyst import _tools

    store, item = str(forecast.store_id.iloc[0]), str(forecast.item_id.iloc[0])
    forecast.attrs["live_forecast"] = lambda s, i: [{"horizon": 1, "forecast_units": 3.0, "p10": 1.0, "p90": 5.0}]
    live = _tools(forecast)["forecast"].invoke({"store_id": store, "item_id": item})
    assert live["source"] == "endpoint" and live["by_horizon"][0]["forecast_units"] == 3.0

    def broken(s, i):
        raise RuntimeError("endpoint arrêté")
    forecast.attrs["live_forecast"] = broken
    batch = _tools(forecast)["forecast"].invoke({"store_id": store, "item_id": item})
    assert batch["source"] == "batch_transform" and batch["by_horizon"]
    assert "endpoint arrêté" in forecast.attrs["live_forecast_error"]


def test_incomplete_forecast_call_uses_a_series_already_observed(forecast):
    # Réponse observée avec Qwen2.5-0.5B sur le lab : « forecast=PRODUCE », sans magasin.
    calls = []
    forecast.attrs["live_forecast"] = lambda s, i: calls.append((s, i)) or [
        {"horizon": 1, "forecast_units": 3.0, "p10": 1.0, "p90": 5.0}]
    item = str(forecast.item_id.iloc[-1])
    replies = iter(["series", f"forecast={item}", "quality", "summary", "Vérifier les stocks."])
    result = run_agent(forecast, lambda prompt: next(replies), max_steps=5)
    step = next(s for s in result["trace"] if s.get("tool") == "forecast")
    assert step["arguments"]["item_id"] == item and calls == [(step["arguments"]["store_id"], item)]


def test_forecast_without_any_observed_series_is_still_rejected(forecast):
    result = run_agent(forecast, sequence([{"tool": "forecast", "arguments": {}},
        {"tool": "summary", "arguments": {}}, {"tool": "quality", "arguments": {}}, final()]))
    assert "forecast exige store_id et item_id" in result["trace"][0]["error"]
