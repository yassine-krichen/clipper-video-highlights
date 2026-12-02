"""model alias registry (spec section 7).

spec section 7's original design assumed each alias maps to a different
llm *provider* (gemini, groq, claude, ...), each with its own base_url/api
key. per DECISIONS.md (2026-09-06), every llm call in this codebase instead
routes through one self-hosted openai-compatible proxy (freellmapi), which
routes internally by `model=` name. so this registry's job collapses to:
alias -> the model-name string to send to freellmapi.

CHECKED 2026-10-04 with a live chat call per name (the proxy's `GET /models`
catalog is NOT reliable: it listed gemini-2.5-flash and claude-sonnet-4-5 as
available, but the first rate-limited/404ed). gemini-flash, gemini-pro and
groq-llama answered; claude-sonnet did not (404, not in the catalog). the
free proxy's upstreams churn, so re-check an alias when judge calls start
falling back ("judge_fallback_used" events in log.jsonl). `gemini-pro` has no
real pro model behind it right now.

the model-name strings were originally PLACEHOLDERS. they follow each
provider's own public naming convention (e.g. google's "gemini-2.0-flash",
groq's "llama-3.3-70b-versatile") but this codebase has no way to verify
freellmapi's actual model catalog without calling the real, live proxy,
which the test suite must never do (spec section 13: mock only network
calls). verify/adjust these against freellmapi's real catalog before
depending on them for anything beyond development against mocks. see
DECISIONS.md.
"""

from __future__ import annotations

_MODEL_ALIASES: dict[str, str] = {
    "gemini-flash": "gemini-3.1-flash-lite",
    "gemini-pro": "gemini-3-flash-preview",
    "groq-llama": "llama-3.3-70b-fp8-fast",
    "claude-sonnet": "claude-sonnet-4-5",
    # added 2026-11-18 for the live clipper, per freellmapi docs/en/CAPACITY.md: gemma rows
    # carry 1000 requests/day per key, the gemini 3.x previews only 20.
    "gemma-31b": "gemma-4-31b-it",
    "gemini-3-flash": "gemini-3-flash-preview",
}

# sent as freellmapi's `X-Fallback-Models` header: the pinned model's whole key
# pool is tried first, then each fallback in order. an alias without an entry
# gets no header, so it stays a strict pin (the proxy's default).
#
# llama-3.3-70b (groq) is the last entry of every list that has gemini first: gemini has been
# the flaky family on the proxy (2026-12-02, reported by a second developer), llama the one
# that kept answering. text calls only: it cannot read images.
_DEFAULT_FALLBACKS: dict[str, tuple[str, ...]] = {
    "gemini-flash": ("llama-3.3-70b",),
    "gemma-31b": ("gpt-oss-120b", "llama-3.3-70b"),
    "gemini-3-flash": (
        "gemini-2.5-flash",
        "gemini-3.5-flash",
        "nemotron-3-super-120b",
        "llama-3.3-70b",
    ),
}


def default_fallback_models(alias: str) -> tuple[str, ...]:
    """the fallback model ids sent with `alias`'s calls (empty: strict pin)."""
    return _DEFAULT_FALLBACKS.get(alias, ())


class UnknownModelAliasError(Exception):
    """raised by `resolve_model_alias` for an alias not in `_MODEL_ALIASES`."""


def resolve_model_alias(alias: str) -> str:
    """resolve a config-facing model alias (e.g. `"gemini-flash"`) to the
    model-name string sent to freellmapi's `model=` parameter.

    raises `UnknownModelAliasError` for any alias not in the registry, with
    the list of known aliases in the message.
    """
    try:
        return _MODEL_ALIASES[alias]
    except KeyError:
        known = ", ".join(sorted(_MODEL_ALIASES))
        raise UnknownModelAliasError(
            f"unknown model alias {alias!r}; known aliases: {known}"
        ) from None
