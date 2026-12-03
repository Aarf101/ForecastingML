"""Conversation : mémoire bornée, preuves du modèle, aucune publication."""

import pandas as pd
import pytest

from retail_forecast.agent import conversation


@pytest.fixture
def frame():
    data = pd.DataFrame({'forecast_units': [12.]})
    data.attrs['chat_manifest'] = {'run_id': 'run-a', 'model_package_arn': 'model/12'}
    return data


def test_followup_uses_memory_and_exact_model_observations(frame, monkeypatch):
    calls = []
    def agent(data, complete, **kw):
        assert data is frame
        calls.append(kw['question'])
        return {'trace': [{'tool': 'quality', 'observation': {
            'historical_holdout_metrics': {'test_wape': .2}}}]}
    monkeypatch.setattr(conversation, 'run_agent', agent)
    prompts = []
    def complete(prompt):
        prompts.append(prompt)
        return 'quality'
    result = conversation.answer_question(frame, 'Et sa précision ?',
        [{'role': 'user', 'content': 'Parlons du modèle actif.'}], complete=complete)
    assert 'Parlons du modèle actif.' in calls[0] and 'Parlons du modèle actif.' in prompts[0]
    assert result['observations']['active_model']['run_id'] == 'run-a'
    assert '20.00%' in result['answer']


def test_rejects_invented_numbers_even_when_in_previous_answer(frame, monkeypatch):
    monkeypatch.setattr(conversation, 'run_agent', lambda *a, **kw: {'trace': []})
    with pytest.raises(ValueError, match='non valide'):
        conversation.answer_question(frame, 'Et ensuite ?',
            [{'role': 'assistant', 'content': '999 ventes'}], complete=lambda p: '999 ventes')


def test_memory_is_bounded_and_invalid_roles_rejected(frame, monkeypatch):
    monkeypatch.setattr(conversation, 'run_agent', lambda *a, **kw: {'trace': []})
    prompts = []
    conversation.answer_question(frame, 'Bonjour',
        [{'role': 'user', 'content': word} for word in ['old-message'] + ['recent'] * 6],
        complete=lambda p: prompts.append(p) or 'usage')
    assert 'old-message' not in prompts[0]
    with pytest.raises(ValueError, match='invalide'):
        conversation.answer_question(frame, 'Question', [{'role': 'system', 'content': 'x'}])


def test_comparison_is_computed_from_measured_metrics():
    facts = conversation._facts({'quality': {'historical_holdout_metrics': {
        'test_wape': .145858, 'baseline_wape': .144639}}})
    assert 'moins bien' in facts['quality']
    assert '14.59%' in facts['quality'] and '14.46%' in facts['quality']


def test_conversation_collection_skips_unused_report_generation():
    from retail_forecast.agent.analyst import run_agent
    frame = pd.DataFrame({'store_id': ['1'], 'item_id': ['A'], 'horizon': [1], 'forecast_units': [2.]})
    replies = iter(['summary', 'quality', 'finish'])
    result = run_agent(frame, lambda prompt: next(replies), collect_only=True)
    assert result['status'] == 'OBSERVED'
    assert [entry['tool'] for entry in result['trace'] if 'tool' in entry] == ['summary', 'quality']
