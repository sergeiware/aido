"""Tests for model_registry — TASK-0 Batch 1."""

import pytest

from aido.model_registry import (
    FOUNDRY_MODEL_NAMES,
    TRANSPORT_CAPABILITIES,
    BackendModelMismatchError,
    TransportCapabilities,
    backend_supports,
    backends_for_model,
    canonical_anthropic_id,
    foundry_model_name,
    model_supports_thinking,
    select_backend,
)


class TestBackendsForModel:
    def test_opus_4_8_is_not_served_by_foundry(self):
        result = backends_for_model("claude-opus-4-8")
        assert "vertex" in result
        assert "foundry" not in result

    def test_opus_4_7_returns_vertex_and_foundry(self):
        result = backends_for_model("claude-opus-4-7")
        assert "vertex" in result
        assert "foundry" in result

    def test_sonnet_returns_vertex_and_foundry(self):
        result = backends_for_model("claude-sonnet-4-6")
        assert "vertex" in result
        assert "foundry" in result

    def test_haiku_full_id_is_not_served_by_vertex(self):
        result = backends_for_model("claude-haiku-4-5-20251001")
        assert "foundry" in result
        assert "vertex" not in result

    def test_haiku_short_id_is_not_served_by_vertex(self):
        result = backends_for_model("claude-haiku-4-5")
        assert "foundry" in result
        assert "vertex" not in result

    def test_unknown_model_returns_empty_list(self):
        result = backends_for_model("claude-mystery-99")
        assert result == []


class TestTransportCapabilitiesDataclass:
    """TransportCapabilities is a typed frozen dataclass (routing-time facts per transport)."""

    def test_frozen(self):
        caps = TransportCapabilities(web_search=True)
        with pytest.raises((AttributeError, TypeError)):
            caps.web_search = False  # type: ignore[misc]

    def test_default_all_false(self):
        caps = TransportCapabilities()
        assert caps.web_search is False

    def test_field_set_correctly(self):
        caps = TransportCapabilities(web_search=True)
        assert caps.web_search is True

    def test_transport_capabilities_dict_values_are_typed(self):
        for backend, caps in TRANSPORT_CAPABILITIES.items():
            assert isinstance(caps, TransportCapabilities), (
                f"{backend!r} entry is {type(caps).__name__}, expected TransportCapabilities"
            )

    def test_foundry_has_web_search(self):
        assert TRANSPORT_CAPABILITIES["foundry"].web_search is True

    def test_vertex_has_no_web_search(self):
        assert TRANSPORT_CAPABILITIES["vertex"].web_search is False


class TestBackendSupports:
    def test_foundry_supports_web_search(self):
        assert backend_supports("foundry", "web_search") is True

    def test_vertex_does_not_support_web_search(self):
        assert backend_supports("vertex", "web_search") is False

    def test_unknown_backend_returns_false(self):
        assert backend_supports("skynet", "web_search") is False

    def test_unknown_capability_name_returns_false(self):
        assert backend_supports("foundry", "batch_processing") is False

    def test_capability_lookup_uses_attribute_not_set_membership(self):
        """backend_supports uses getattr(caps, capability, False) — not 'in' set.
        A field that exists on TransportCapabilities but is False still returns False.
        """
        assert backend_supports("vertex", "web_search") is False
        # vertex.web_search is False (field exists but is False) — must not accidentally
        # return True because the attribute name is a known field name.
        assert backend_supports("vertex", "web_search") is not True


class TestSelectBackend:
    def test_opus_4_8_no_capabilities_returns_vertex(self):
        result = select_backend("claude-opus-4-8")
        assert result == "vertex"

    def test_opus_4_8_with_web_search_raises_error(self):
        """opus-4-8 is vertex-only; vertex has no web_search → no backend qualifies."""
        with pytest.raises(BackendModelMismatchError) as exc_info:
            select_backend("claude-opus-4-8", capabilities={"web_search"})
        msg = str(exc_info.value)
        assert "claude-opus-4-8" in msg
        assert "web_search" in msg
        assert "vertex" in msg  # backends that serve the model

    def test_haiku_no_capabilities_returns_foundry(self):
        result = select_backend("claude-haiku-4-5-20251001")
        assert result == "foundry"

    def test_haiku_short_id_returns_foundry(self):
        result = select_backend("claude-haiku-4-5")
        assert result == "foundry"

    def test_haiku_with_web_search_returns_foundry(self):
        result = select_backend("claude-haiku-4-5-20251001", capabilities={"web_search"})
        assert result == "foundry"

    def test_sonnet_no_capabilities_prefers_vertex(self):
        """sonnet is on both vertex and foundry; vertex is preferred."""
        result = select_backend("claude-sonnet-4-6")
        assert result == "vertex"

    def test_sonnet_with_web_search_returns_foundry(self):
        """web_search is only on foundry; sonnet is on foundry → foundry wins."""
        result = select_backend("claude-sonnet-4-6", capabilities={"web_search"})
        assert result == "foundry"

    def test_unknown_model_raises_error(self):
        with pytest.raises(BackendModelMismatchError) as exc_info:
            select_backend("claude-mystery-99")
        msg = str(exc_info.value)
        assert "claude-mystery-99" in msg
        assert "not in MODEL_BACKEND_REGISTRY" in msg

    def test_empty_capabilities_set_behaves_like_default(self):
        assert select_backend("claude-opus-4-8", capabilities=set()) == "vertex"

    def test_frozenset_capabilities_accepted(self):
        """Default is frozenset(); verify callers can pass frozenset too."""
        result = select_backend("claude-sonnet-4-6", capabilities=frozenset())
        assert result == "vertex"

    def test_error_message_names_model_and_capability(self):
        with pytest.raises(BackendModelMismatchError) as exc_info:
            select_backend("claude-opus-4-8", capabilities={"web_search"})
        msg = str(exc_info.value)
        # Must name the model and the required capability
        assert "claude-opus-4-8" in msg
        assert "web_search" in msg


class TestFoundryModelName:
    """foundry_model_name maps a canonical Anthropic id to the Foundry gateway's
    deployment name. Source of truth for TASK-0's backend-boundary translation."""

    def test_dated_haiku_maps_to_undated(self):
        # The acute bug: Foundry 403s on the dated snapshot; serves the un-dated alias.
        assert foundry_model_name("claude-haiku-4-5-20251001") == "claude-haiku-4-5"

    def test_undated_haiku_is_passthrough(self):
        assert foundry_model_name("claude-haiku-4-5") == "claude-haiku-4-5"

    def test_unmapped_models_pass_through_unchanged(self):
        for m in ("claude-opus-4-7", "claude-sonnet-4-6", "claude-opus-4-8", "anything"):
            assert foundry_model_name(m) == m

    def test_map_is_consistent_with_registry(self):
        # Every dated key that Foundry serves must translate to a name the registry
        # also lists as Foundry-served — otherwise routing and the call disagree.
        for canonical, deployment in FOUNDRY_MODEL_NAMES.items():
            assert "foundry" in backends_for_model(canonical), canonical
            assert "foundry" in backends_for_model(deployment), deployment


class TestVertexPublisherIdNormalization:
    """A Vertex publisher id (``<model>@<version>``) — which legitimately enters
    via an ``ANTHROPIC_DEFAULT_*_MODEL`` env override pinned to the Vertex form —
    must resolve to the same registry entry as its Anthropic-API counterpart
    instead of hard-crashing routing with "not in MODEL_BACKEND_REGISTRY".

    Reproduces the live #106 failure: ``provenance_extraction`` got
    ``claude-haiku-4-5@20251001`` and select_backend raised, emptying the
    provenance ledger.
    """

    def test_canonical_anthropic_id_converts_at_separator(self):
        assert canonical_anthropic_id("claude-haiku-4-5@20251001") == "claude-haiku-4-5-20251001"

    def test_canonical_anthropic_id_passthrough_when_no_at(self):
        for m in ("claude-haiku-4-5-20251001", "claude-opus-4-7", "claude-haiku-4-5"):
            assert canonical_anthropic_id(m) == m

    def test_select_backend_accepts_vertex_haiku_at_form(self):
        # The reported crash: this used to raise BackendModelMismatchError.
        assert select_backend("claude-haiku-4-5@20251001") == "foundry"

    def test_backends_for_model_accepts_vertex_haiku_at_form(self):
        assert backends_for_model("claude-haiku-4-5@20251001") == backends_for_model(
            "claude-haiku-4-5-20251001"
        )
        assert "foundry" in backends_for_model("claude-haiku-4-5@20251001")

    def test_select_backend_at_form_resolves_to_base_when_dated_key_absent(self):
        # opus/sonnet registry keys are undated; a Vertex dated @-form must fall
        # back to the base alias rather than fail.
        assert select_backend("claude-opus-4-7@20250101") == "vertex"
        assert "foundry" in backends_for_model("claude-sonnet-4-6@20250101")

    def test_unknown_at_form_still_raises_fail_loud(self):
        # Normalization must not mask genuinely unknown models.
        with pytest.raises(BackendModelMismatchError):
            select_backend("claude-mystery-99@20250101")


class TestContextVariantSuffixNormalization:
    """A Claude Code model-selector carries a bracketed context-variant suffix
    (e.g. ``claude-opus-4-8[1m]`` for the 1M-context variant). It legitimately
    enters via an ``ANTHROPIC_DEFAULT_*_MODEL`` env override set by the CC
    session, but it is a CC-only selector notation — never a real API model id
    (Vertex/Foundry reject it). The 1M context is a request-time concern (default
    on Opus 4.8; a beta header on older models), not part of the model id, so the
    canonical id must drop the suffix and resolve to the base registry entry.

    Reproduces the live TASK-0 failure: the researcher node received
    ``claude-opus-4-8[1m]`` and select_backend raised "not in
    MODEL_BACKEND_REGISTRY", exhausting every model fallback and killing the run.
    """

    def test_canonical_anthropic_id_strips_context_variant(self):
        assert canonical_anthropic_id("claude-opus-4-8[1m]") == "claude-opus-4-8"

    def test_canonical_anthropic_id_strips_variant_on_dated_id(self):
        assert (
            canonical_anthropic_id("claude-haiku-4-5-20251001[1m]") == "claude-haiku-4-5-20251001"
        )

    def test_canonical_anthropic_id_passthrough_when_no_variant(self):
        for m in ("claude-opus-4-8", "claude-sonnet-4-6", "claude-haiku-4-5"):
            assert canonical_anthropic_id(m) == m

    def test_select_backend_accepts_context_variant_form(self):
        # The reported crash: this used to raise BackendModelMismatchError.
        assert select_backend("claude-opus-4-8[1m]") == "vertex"

    def test_backends_for_model_accepts_context_variant_form(self):
        assert backends_for_model("claude-opus-4-8[1m]") == backends_for_model("claude-opus-4-8")
        assert "vertex" in backends_for_model("claude-opus-4-8[1m]")

    def test_unknown_variant_form_still_raises_fail_loud(self):
        # Normalization must not mask genuinely unknown models.
        with pytest.raises(BackendModelMismatchError):
            select_backend("claude-mystery-99[1m]")


class TestModelSupportsThinking:
    """Haiku 4.5 rejects any thinking block (400 'adaptive thinking is not
    supported on this model'); Opus/Sonnet 4.x support it. Reproduces the live
    #103 provenance_extraction failure (Haiku + effort budget -> 400)."""

    def test_haiku_dated_does_not_support_thinking(self):
        assert model_supports_thinking("claude-haiku-4-5-20251001") is False

    def test_haiku_undated_does_not_support_thinking(self):
        assert model_supports_thinking("claude-haiku-4-5") is False

    def test_haiku_vertex_at_form_does_not_support_thinking(self):
        # The Vertex publisher form must normalize and still resolve to False.
        assert model_supports_thinking("claude-haiku-4-5@20251001") is False

    def test_opus_supports_thinking(self):
        assert model_supports_thinking("claude-opus-4-8") is True
        assert model_supports_thinking("claude-opus-4-7") is True

    def test_sonnet_supports_thinking(self):
        assert model_supports_thinking("claude-sonnet-4-6") is True

    def test_unknown_model_defaults_to_supported(self):
        # Default True: assume capable and let the API fail loudly rather than
        # silently strip thinking from a model that wanted it.
        assert model_supports_thinking("claude-future-99") is True
