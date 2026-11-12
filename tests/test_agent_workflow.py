"""Evaluate workflow boundaries with scripted completions, never live providers."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from llm_cascade import Completion

_path = Path(__file__).parents[1] / "examples" / "agent_workflow.py"
_spec = importlib.util.spec_from_file_location("agent_workflow", _path)
workflow = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(workflow)


def test_demo_passes_context_and_records_actual_route_metadata():
    calls = []

    def complete(task, prompt, **kwargs):
        calls.append((task, json.loads(prompt), kwargs))
        result = workflow.demo_completion(task, prompt)
        result.tier, result.model, result.cost_usd = "local", "test-model", 0.01
        return result

    result = workflow.run_workflow("Design a health check", complete)
    assert [task for task, _, _ in calls] == ["plan", "code", "review"]
    assert "planner" in calls[1][1]["previous_outputs"]
    assert "worker" in calls[2][1]["previous_outputs"]
    assert all(kwargs["max_tokens"] == 800 for _, _, kwargs in calls)
    assert result["status"] == "accepted"
    assert result["total_cost_usd"] == pytest.approx(0.03)
    assert all(item["model"] == "test-model" for item in result["trace"])


@pytest.mark.parametrize("approval", ["true", "false", 1, None])
def test_review_requires_boolean_not_truthy_value(approval):
    with pytest.raises(ValueError, match="JSON boolean"):
        workflow._validate("reviewer", json.dumps({"approved": approval, "reason": "test"}))


def test_rejected_review_does_not_retry_or_claim_success():
    calls = []

    def complete(task, prompt, **kwargs):
        calls.append(task)
        if task == "review":
            return Completion('{"approved": false, "reason": "Missing a timeout"}',
                              "local", "fixture", 0.0)
        return workflow.demo_completion(task, prompt)

    assert workflow.run_workflow("Design", complete)["status"] == "rejected"
    assert len(calls) == 3


@pytest.mark.parametrize("text", ['[]', '{"steps": [], "acceptance": ["test"]}',
                                 '{"steps": ["test"], "acceptance": [false]}', 'not JSON'])
def test_invalid_plan_stops_before_worker(text):
    calls = []

    def complete(task, prompt, **kwargs):
        calls.append(task)
        return Completion(text, "fixture", "fixture", 0.0)

    with pytest.raises(ValueError):
        workflow.run_workflow("Design", complete)
    assert calls == ["plan"]


def test_empty_goal_never_calls_provider():
    def forbidden(*args, **kwargs):
        pytest.fail("provider must not run")

    with pytest.raises(ValueError, match="goal"):
        workflow.run_workflow("  ", forbidden)


def test_blank_worker_output_stops_before_review():
    calls = []

    def complete(task, prompt, **kwargs):
        calls.append(task)
        if task == "code":
            return Completion('{"answer": "  "}', "fixture", "fixture", 0.0)
        return workflow.demo_completion(task, prompt)

    with pytest.raises(ValueError, match="answer"):
        workflow.run_workflow("Design", complete)
    assert calls == ["plan", "code"]
