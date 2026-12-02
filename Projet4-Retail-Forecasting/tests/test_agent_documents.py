"""Ingestion et recherche de textes : provenance, limites et intégration agent."""
import hashlib
import io
import json
from unittest.mock import Mock

import pandas as pd
import pytest

from retail_forecast.agent.documents import load_documents, search_documents
from retail_forecast.agent.analyst import run_agent


def source_client(body=b'Les livraisons doivent etre verifiees avec le fournisseur.'):
    client = Mock()
    client.get_paginator.return_value.paginate.return_value = [
        {'Contents': [{'Key': 'agent/documents/log.txt', 'Size': len(body), 'ETag': 'etag'},
                      {'Key': 'agent/documents/ignored.bin', 'Size': 10}]}]
    client.get_object.return_value = {'Body': io.BytesIO(body)}
    return client


def test_ingestion_pins_source_and_retrieves_exact_passage():
    body = 'Vérifier les livraisons du fournisseur.'.encode()
    client = source_client(body)
    records = load_documents(client, 'bucket')
    client.get_object.assert_called_once_with(Bucket='bucket', Key='agent/documents/log.txt', IfMatch='etag')
    result = search_documents(records, 'livraisons fournisseur')
    assert result['matches'][0]['text'] == body.decode()
    assert result['matches'][0]['sha256'] == hashlib.sha256(body).hexdigest()
    assert result['matches'][0]['source'] == 's3://bucket/agent/documents/log.txt'
    assert not search_documents(records, 'astronomie')['matches']


def test_ingestion_rejects_oversized_corpus_before_reading():
    client = source_client()
    client.get_paginator.return_value.paginate.return_value = [{'Contents': [
        {'Key': 'agent/documents/large.txt', 'Size': 2_000_001, 'ETag': 'e'}]}]
    with pytest.raises(ValueError, match='2 Mo'):
        load_documents(client, 'bucket')
    client.get_object.assert_not_called()


def test_ingestion_empty_prefix_is_explicit():
    client = source_client()
    client.get_paginator.return_value.paginate.return_value = [{}]
    assert load_documents(client, 'bucket') == []
    assert search_documents([], 'stocks')['matches'] == []


def test_agent_must_consult_internal_documents_when_present():
    frame = pd.DataFrame({'store_id': ['A'], 'item_id': ['X'], 'horizon': [1], 'forecast_units': [3.]})
    frame.attrs['agent_documents'] = load_documents(source_client(), 'bucket')
    final = {'final': {'evidence': ['summary', 'quality', 'documents'], 'recommendations': [
        {'text': 'Vérifier les livraisons avec le fournisseur.', 'evidence': ['documents']}]}}
    replies = iter([{'tool': 'summary', 'arguments': {}}, {'tool': 'quality', 'arguments': {}},
                    final, {'tool': 'documents', 'arguments': {'query': 'livraisons fournisseur'}}, final])
    result = run_agent(frame, lambda prompt: json.dumps(next(replies)))
    assert 'error' in result['trace'][2]
    assert 's3://bucket/agent/documents/log.txt' in result['text']
    assert result['trace'][3]['observation']['matches']
