"""Google Vertex AI provider profile: Gemini via the native ``generateContent`` API, other Model Garden
slugs via Google Cloud's OpenAI-compatible ``…/endpoints/openapi`` endpoint.

Auth is OAuth2 (service-account JSON or ADC), not a static key: ``agent/vertex_adapter.py``
mints ``(token, base_url)`` and the token is passed as ``api_key``. ``auth_type="vertex"``
keeps it out of the api_key provider path so a credentials-file path is never mistaken for a key.

The native transport belongs to the bundled ``gemini`` profile (``plugins/model-providers/google``).
On a native ``…/publishers/google`` base this profile hands client construction and the
``thinking_config`` shape to that profile through the provider registry instead of importing the
Google package, so Vertex still loads (and builds the OpenAI-compat body) without it.
"""

from typing import Any

from agent.gemini_urls import is_native_gemini_base_url
from providers import get_provider_profile, register_provider
from providers.base import ProviderProfile


def _gemini_profile() -> ProviderProfile | None:
    """The registered ``gemini`` profile, which owns the native generateContent client."""
    profile = get_provider_profile("gemini")
    return profile if profile is not None and profile.name == "gemini" else None


class VertexProfile(ProviderProfile):
    """Vertex AI — Gemini's native client and thinking_config on ``…/publishers/google``."""

    def build_extra_body(self, *, session_id: str | None = None, **context: Any) -> dict[str, Any]:
        """Native ``…/publishers/google`` base: the ``gemini`` profile's ``thinking_config`` (+ long-decode
        budget). An ``…/endpoints/openapi`` base, or no base: ``extra_body.google.thinking_config`` (snake_case)."""
        gemini = _gemini_profile() if is_native_gemini_base_url(context.get("base_url") or "") else None
        if gemini is not None:
            return gemini.build_extra_body(session_id=session_id, **context)
        from agent.gemini_model_family import build_gemini_thinking_config, snake_case_gemini_thinking_config
        from agent.reasoning_effort import gemini_top_thinking_level

        raw = build_gemini_thinking_config(context.get("model") or "", context.get("reasoning_config"))
        raw = gemini_top_thinking_level(context.get("model"), context.get("reasoning_config"), raw) if raw else raw
        thinking_config = snake_case_gemini_thinking_config(raw) if raw else None
        return {"extra_body": {"google": {"thinking_config": thinking_config}}} if thinking_config else {}

    def create_client(self, **client_kwargs: Any) -> Any:
        """Native ``…/publishers/google`` base (Gemini): the ``gemini`` profile's generateContent client, which
        sends the OAuth2 access token as ``Authorization: Bearer``. ``…/endpoints/openapi`` (any other Model
        Garden slug): None, the standard OpenAI client. ``vertex_base_url_for_model`` picks the base per model."""
        if not is_native_gemini_base_url(str(client_kwargs.get("base_url") or "")):
            return None
        gemini = _gemini_profile()
        if gemini is None:
            raise RuntimeError("Vertex Gemini needs the bundled google model-provider plugin (its native "
                               "generateContent client); it is not loaded")
        return gemini.create_client(**client_kwargs)

    def implicit_max_output_tokens(self, *, model: str | None = None, base_url: str = "") -> int | None:
        """Native Gemini sends ``maxOutputTokens`` = the model ceiling when ``max_tokens`` is unset."""
        if "/publishers/google" not in str(base_url or "").lower():
            return None
        from agent.gemini_model_family import GEMINI_DEFAULT_MAX_OUTPUT_TOKENS

        return GEMINI_DEFAULT_MAX_OUTPUT_TOKENS


vertex = VertexProfile(
    name="vertex", aliases=("google-vertex", "vertex-ai", "gcp-vertex", "vertexai"), api_mode="chat_completions",
    env_vars=(),  # OAuth2 via service account / ADC — not a static key env var
    base_url="https://aiplatform.googleapis.com",  # real base_url computed at runtime
    auth_type="vertex", default_aux_model="google/gemini-3.6-flash",
    models_dev_id="google-vertex",
    supports_model_listing=False,  # no publisher /models listing route; setup ships a curated list
    strict_client=True,  # a native client error propagates instead of an OpenAI client 404ing the Gemini base
)

register_provider(vertex)
