"""tests for `clipper/llm/registry.py`'s model alias resolution."""

from __future__ import annotations

import pytest

from clipper.llm.registry import (
    UnknownModelAliasError,
    default_fallback_models,
    resolve_model_alias,
)


class TestResolveModelAlias:
    @pytest.mark.parametrize("alias", ["gemini-flash", "gemini-pro", "groq-llama", "claude-sonnet"])
    def test_resolves_known_aliases_to_nonempty_model_names(self, alias: str) -> None:
        model_name = resolve_model_alias(alias)

        assert isinstance(model_name, str)
        assert model_name

    def test_raises_clear_error_for_unknown_alias(self) -> None:
        with pytest.raises(UnknownModelAliasError, match="not-a-real-alias"):
            resolve_model_alias("not-a-real-alias")


class TestDefaultFallbackModels:
    def test_gemma_alias_falls_back_to_gpt_oss_then_llama(self) -> None:
        assert resolve_model_alias("gemma-31b") == "gemma-4-31b-it"
        assert default_fallback_models("gemma-31b") == ("gpt-oss-120b", "llama-3.3-70b")

    def test_gemini_aliases_end_with_the_llama_fallback(self) -> None:
        assert default_fallback_models("gemini-flash") == ("llama-3.3-70b",)
        assert default_fallback_models("gemini-3-flash")[-1] == "llama-3.3-70b"

    def test_alias_without_fallbacks_stays_a_strict_pin(self) -> None:
        assert default_fallback_models("groq-llama") == ()
