from __future__ import annotations

import json
from types import SimpleNamespace

import app.citation_verifier as verifier


def _all_schema_keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _all_schema_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _all_schema_keys(item)


def test_gemini_planner_transport_schema_has_no_complex_constraints():
    schema = verifier.GeminiQuestionRequirementPlan.model_json_schema()
    keys = set(_all_schema_keys(schema))
    forbidden = {
        "minLength", "maxLength", "minimum", "maximum",
        "minItems", "maxItems", "pattern", "format",
    }
    assert forbidden.isdisjoint(keys), sorted(forbidden.intersection(keys))
    assert set(schema["properties"]) == {"requirements"}


def test_planner_request_uses_simple_transport_schema_and_strict_local_model(monkeypatch):
    payload = {
        "requirements": [
            {
                "coverage_id": 1,
                "requirement": "Include the documented cost and latency trade-off.",
                "question_quote": "trade-off",
                "evidence_quotes": [
                    {"source_id": "S1", "quote": "may add cost and latency"}
                ],
            }
        ]
    }
    seen = {}

    monkeypatch.setattr(verifier, "get_gemini_client", lambda: object())

    def fake_generate(client, model, contents, config):
        seen["schema"] = config.response_schema
        seen["model"] = model
        return SimpleNamespace(
            parsed=verifier.GeminiQuestionRequirementPlan.model_validate(payload),
            text=None,
        )

    monkeypatch.setattr(verifier, "generate_content_with_retry", fake_generate)
    result = verifier._request_question_requirement_plan("planner test prompt")

    assert seen["schema"] is verifier.GeminiQuestionRequirementPlan
    assert isinstance(result, verifier.QuestionRequirementPlan)
    assert result.requirements[0].coverage_id == 1
    assert result.requirements[0].evidence_quotes[0].source_id == "S1"


def test_planner_request_accepts_json_text_and_applies_strict_local_validation(monkeypatch):
    payload = {
        "requirements": [
            {
                "coverage_id": 1,
                "requirement": "Include the cost and latency trade-off.",
                "question_quote": "trade-off",
                "evidence_quotes": [
                    {"source_id": "S1", "quote": "may add cost and latency"}
                ],
            }
        ]
    }
    monkeypatch.setattr(verifier, "get_gemini_client", lambda: object())
    monkeypatch.setattr(
        verifier,
        "generate_content_with_retry",
        lambda *args, **kwargs: SimpleNamespace(
            parsed=None,
            text=json.dumps(payload),
        ),
    )

    result = verifier._request_question_requirement_plan("planner test prompt")
    assert isinstance(result, verifier.QuestionRequirementPlan)
    assert len(result.requirements) == 1


def test_planner_transport_still_rejects_invalid_data_locally(monkeypatch):
    invalid_payload = {
        "requirements": [
            {
                "coverage_id": 0,
                "requirement": "x" * 600,
                "question_quote": "trade-off",
                "evidence_quotes": [
                    {"source_id": "S1", "quote": "may add cost and latency"}
                ],
            }
        ]
    }
    monkeypatch.setattr(verifier, "get_gemini_client", lambda: object())
    monkeypatch.setattr(
        verifier,
        "generate_content_with_retry",
        lambda *args, **kwargs: SimpleNamespace(
            parsed=verifier.GeminiQuestionRequirementPlan.model_validate(invalid_payload),
            text=None,
        ),
    )

    try:
        verifier._request_question_requirement_plan("planner test prompt")
    except Exception as exc:
        assert "coverage_id" in str(exc) or "greater than or equal" in str(exc)
    else:
        raise AssertionError("Strict local planner validation accepted invalid data.")
