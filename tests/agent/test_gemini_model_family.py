"""Gemini output headroom: hidden thinking on Gemini 3+/4 still bills against maxOutputTokens."""

import pytest

from agent.gemini_model_family import (
    GEMINI_DEFAULT_MAX_OUTPUT_TOKENS,
    effective_gemini_max_output_tokens,
    thinking_requests_output_headroom,
)
from agent.transports.chat_completions import _raise_gemini_thinking_max_tokens

CEILING = GEMINI_DEFAULT_MAX_OUTPUT_TOKENS


@pytest.mark.parametrize(
    ("thinking_config", "expected"),
    [
        ({"includeThoughts": False, "thinkingLevel": "low"}, True),
        ({"include_thoughts": False, "thinking_level": "low"}, True),
        ({"includeThoughts": False, "thinkingBudget": 0}, False),
        ({"includeThoughts": False}, False),
        ({"includeThoughts": True, "thinkingLevel": "high"}, True),
        (None, False),
    ],
)
def test_hidden_thoughts_request_headroom_only_without_an_off_switch(thinking_config, expected):
    assert thinking_requests_output_headroom(thinking_config) is expected


@pytest.mark.parametrize(
    ("requested", "thinking_config", "model", "expected"),
    [
        (200, {"includeThoughts": False, "thinkingLevel": "low"}, "gemini-4-hydrogen", CEILING),
        (200, {"includeThoughts": False, "thinkingBudget": 0}, "gemini-2.5-flash", 200),
        (None, {"includeThoughts": False, "thinkingBudget": 0}, "gemini-2.5-flash", CEILING),
        (200, None, "gemini-2.0-flash", 200),
        (100_000, {"includeThoughts": True, "thinkingLevel": "high"}, "gemini-4-neon", 100_000),
    ],
)
def test_effective_max_output_tokens(requested, thinking_config, model, expected):
    assert effective_gemini_max_output_tokens(requested, thinking_config, model=model) == expected


@pytest.mark.parametrize("model", ["google/gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon", "gemini-3.7-flash"])
@pytest.mark.parametrize("reasoning_config", [None, {"enabled": False}, {"effort": "none"}])
def test_chat_completions_raises_small_cap_on_gemini_3_plus(model, reasoning_config):
    assert _raise_gemini_thinking_max_tokens(model, reasoning_config, 200) == CEILING


@pytest.mark.parametrize("reasoning_config", [None, {"enabled": False}, {"effort": "none"}])
def test_chat_completions_keeps_cap_on_gemini_2_5_when_disabled(reasoning_config):
    assert _raise_gemini_thinking_max_tokens("google/gemini-2.5-flash", reasoning_config, 200) == 200


@pytest.mark.parametrize("model", ["claude-opus-5-5", "gpt-5.6-sol", "gemma-3-27b-it"])
def test_chat_completions_leaves_non_gemini_caps_alone(model):
    assert _raise_gemini_thinking_max_tokens(model, {"enabled": False}, 200) == 200
