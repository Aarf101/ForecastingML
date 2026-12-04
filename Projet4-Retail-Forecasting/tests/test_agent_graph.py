"""Graphe LangGraph : structure agent ⇄ outils et prédictions du modèle actif."""

import json

import pandas as pd
import pytest

from retail_forecast.agent import conversation
from retail_forecast.agent.analyst import AgentRunError, build_agent_graph, graph_mermaid, run_agent


@pytest.fixture
def forecast():
    frame = pd.DataFrame({"store_id": ["A", "A", "B"], "item_id": ["X", "X", "X"],
                          "horizon": [2, 1, 1], "forecast_units": [11., 10., 20.],
                          "p10": [6., 5., 15.], "p90": [17., 18., 30.]})
    frame.attrs["brief_metrics"] = {"test_wape": .2}
    return frame


def test_graph_has_agent_and_tools_nodes_with_loop(forecast):
    graph = build_agent_graph(forecast, lambda prompt: "summary").get_graph()
    assert {"agent", "tools"} <= set(graph.nodes)
    edges = {(edge.source, edge.target) for edge in graph.edges}
    assert ("tools", "agent") in edges and ("agent", "tools") in edges
    assert "agent" in graph_mermaid() and "tools" in graph_mermaid()


def test_agent_reads_sagemaker_prediction_for_one_series(forecast):
    answers = iter(["forecast:A/X", "summary", "quality", "finish"])
    result = run_agent(forecast, lambda prompt: next(answers), question="Combien pour A / X ?",
                       collect_only=True)
    observation = next(e["observation"] for e in result["trace"] if e.get("tool") == "forecast")
    assert observation["available"] is True
    assert [row["horizon"] for row in observation["by_horizon"]] == [1, 2]
    assert observation["by_horizon"][0]["p90"] == 18.0


def test_forecast_requires_store_and_item(forecast):
    answers = iter([json.dumps({"tool": "forecast", "arguments": {"store_id": "A"}})] * 7)
    with pytest.raises(AgentRunError) as error:
        run_agent(forecast, lambda prompt: next(answers))
    assert "store_id et item_id" in error.value.trace[0]["error"]


def test_budget_is_enforced_by_graph(forecast):
    with pytest.raises(AgentRunError) as error:
        run_agent(forecast, lambda prompt: "unknown", max_steps=3)
    assert len(error.value.trace) == 3


def test_chat_answers_one_series_from_model_predictions(forecast):
    def complete(prompt):
        if prompt.startswith("AGENT_PLAN"):
            if '"forecast"' not in prompt.split("OBSERVATIONS:")[1] and "forecast" in prompt.split("ALLOWED:")[1].split("\n")[0]:
                return "forecast:A/X"
            for name in ("summary", "quality"):
                if name in prompt.split("ALLOWED:")[1].split("\n")[0]:
                    return name
            return "finish"
        return "forecast"
    reply = conversation.answer_question(forecast, "Combien pour A / X ?", complete=complete)
    assert reply["answer"].startswith("Prévisions du modèle SageMaker actif pour A / X")
    assert "J+1 : 10.00 (P10 5.00, P90 18.00)" in reply["answer"]
