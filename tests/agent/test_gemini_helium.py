"""Gemini Helium: model-family detection, thinkingLevel mapping, pricing, timeouts and the
auxiliary Vertex native ``thinking_config`` it produces."""

from __future__ import annotations

import pytest

from agent.gemini_model_family import (
    GEMINI_DEFAULT_MAX_OUTPUT_TOKENS,
    build_gemini_thinking_config,
    effective_gemini_max_output_tokens,
    gemini_requires_tool_call_ids,
    gemini_sampling_deprecated,
    gemini_uses_thinking_level,
    gemini_version,
)
from agent.reasoning_effort import gemini_thinking_config, is_gemini_helium
from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor
from agent.usage_pricing import CanonicalUsage, estimate_usage_cost

HELIUM_IDS = [
    "gemini-helium", "google/gemini-helium", "models/gemini-helium", "gemini/gemini-helium",
    "gemini-helium-latest", "google/gemini-helium-latest", "gemini-helium:preview", "GOOGLE/Gemini-Helium",
]
VERTEX_BASE = "https://aiplatform.googleapis.com/v1/projects/my-gcp-project/locations/global/publishers/google"


@pytest.mark.parametrize("model", HELIUM_IDS)
def test_helium_ids_are_gemini_4_generation(model):
    assert is_gemini_helium(model)
    assert gemini_version(model) == (4, 0)
    assert gemini_uses_thinking_level(model)
    assert gemini_requires_tool_call_ids(model)
    assert gemini_sampling_deprecated(model)


@pytest.mark.parametrize("model", ["gemini-heliumx", "gemini-4-hydrogen", "my-gemini-helium", "helium", "", None])
def test_non_helium_ids_are_not_matched(model):
    assert not is_gemini_helium(model)


def test_small_cap_gets_headroom_with_and_without_thinking_config():
    # Helium always thinks, so a tiny aux cap (title: 64) must be raised either way.
    assert effective_gemini_max_output_tokens(64, None, model="google/gemini-helium") == GEMINI_DEFAULT_MAX_OUTPUT_TOKENS
    off = build_gemini_thinking_config("google/gemini-helium", {"enabled": False})
    assert effective_gemini_max_output_tokens(64, off, model="google/gemini-helium") == GEMINI_DEFAULT_MAX_OUTPUT_TOKENS


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    [
        ({"enabled": True, "effort": "minimal"}, {"includeThoughts": True, "thinkingLevel": "minimal"}),
        ({"enabled": True, "effort": "low"}, {"includeThoughts": True, "thinkingLevel": "low"}),
        ({"enabled": True, "effort": "medium"}, {"includeThoughts": True, "thinkingLevel": "medium"}),
        ({"enabled": True, "effort": "high"}, {"includeThoughts": True, "thinkingLevel": "high"}),
        ({"enabled": True, "effort": "xhigh"}, {"includeThoughts": True, "thinkingLevel": "high"}),
        ({"enabled": True, "effort": "max"}, {"includeThoughts": True, "thinkingLevel": "high"}),
        ({"enabled": True, "effort": "ultra"}, {"includeThoughts": True, "thinkingLevel": "high"}),
        ({"enabled": True, "effort": "none"}, {"includeThoughts": False, "thinkingLevel": "minimal"}),
        ({"enabled": False}, {"includeThoughts": False, "thinkingLevel": "minimal"}),
        ({"enabled": True}, {"includeThoughts": True, "thinkingLevel": "medium"}),
    ],
)
@pytest.mark.parametrize("model", ["google/gemini-helium", "gemini-helium-latest", "models/gemini-helium"])
def test_helium_thinking_levels(model, reasoning, expected):
    config = build_gemini_thinking_config(model, reasoning)
    assert config == expected
    assert "thinkingBudget" not in config  # Helium 400s on thinkingBudget
    # The plugin-facing helper adds no xhigh lift for Helium.
    assert gemini_thinking_config(model, reasoning) == expected


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    [
        ({"enabled": True, "effort": "minimal"}, {"includeThoughts": True, "thinkingLevel": "low"}),
        ({"enabled": False}, {"includeThoughts": False, "thinkingLevel": "low"}),
        ({"enabled": True, "effort": "xhigh"}, {"includeThoughts": True, "thinkingLevel": "high"}),
    ],
)
def test_gemini_4_mapping_unchanged(reasoning, expected):
    assert build_gemini_thinking_config("google/gemini-4-argon", reasoning) == expected


@pytest.mark.parametrize("model", ["gemini-helium", "gemini-helium-latest", "gemini-helium:preview"])
@pytest.mark.parametrize("provider", ["vertex", "gemini"])
def test_helium_pricing(monkeypatch, model, provider):
    monkeypatch.setattr("agent.usage_pricing.fetch_endpoint_model_metadata", lambda *_a, **_k: {})
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000, cache_read_tokens=1_000_000)
    cost = estimate_usage_cost(f"google/{model}" if provider == "vertex" else model, usage, provider=provider)
    assert (cost.status, cost.source) == ("estimated", "official_docs_snapshot")
    assert str(cost.amount_usd) == "9.075"  # 1.50 + 7.50 + 0.075


@pytest.mark.parametrize("model", ["gemini-helium", "google/gemini-helium", "gemini-helium-latest", "gemini-helium:preview"])
def test_helium_stale_timeout_floor_matches_gemini_4(model):
    assert get_reasoning_stale_timeout_floor(model) == get_reasoning_stale_timeout_floor("gemini-4-argon") == 600.0


@pytest.mark.parametrize(("effort", "level"), [("minimal", "minimal"), ("low", "low"), ("medium", "medium")])
@pytest.mark.parametrize("task", ["curator", "title_generation", "approval", "compression"])
def test_auxiliary_task_effort_reaches_vertex_native_thinking_config(monkeypatch, task, effort, level):
    """``auxiliary.<task>.reasoning_effort`` on Vertex native becomes only ``thinking_config``: no
    leftover ``extra_body.reasoning`` or top-level ``reasoning_effort`` for :generateContent to reject."""
    import agent.auxiliary_client as aux

    task_config = {"provider": "vertex", "model": "google/gemini-helium", "reasoning_effort": effort}
    monkeypatch.setattr(aux, "_get_auxiliary_task_config", lambda _task, *_a: dict(task_config))
    kwargs = aux._build_call_kwargs(
        "vertex", "google/gemini-helium", [{"role": "user", "content": "hi"}], max_tokens=64,
        extra_body=aux._get_task_extra_body(task), base_url=VERTEX_BASE, task=task,
    )
    assert kwargs["extra_body"]["thinking_config"] == {"includeThoughts": True, "thinkingLevel": level}
    assert "reasoning" not in kwargs["extra_body"]
    assert "reasoning_effort" not in kwargs and "_reasoning_config" not in kwargs
