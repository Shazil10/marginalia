"""Provider isolation and no-escalation checks; never call external APIs."""

from types import SimpleNamespace

import pytest

from marginalia import llm


def test_gemini_clients_use_only_gemini_credentials(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini")
    monkeypatch.setenv("NEBIUS_API_KEY", "fake-nebius")
    monkeypatch.setattr(llm, "_clients", {})
    monkeypatch.setattr("openai.OpenAI", lambda **kw: SimpleNamespace(**kw))
    for tier in llm.ModelTier:
        client = llm.get_client(tier)
        assert client.api_key == "fake-gemini"
        assert client.base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"


def test_missing_gemini_key_never_uses_nebius(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("NEBIUS_API_KEY", "fake-nebius")
    monkeypatch.setattr(llm, "_clients", {})
    with pytest.raises(llm.LLMError, match="GEMINI_API_KEY not found"):
        llm.get_client()


@pytest.mark.parametrize("failure", ["invalid", "request"])
def test_gemini_failure_does_not_escalate(monkeypatch, failure):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    calls = []

    def fake_chat(*args, **kwargs):
        calls.append(kwargs["tier"])
        if failure == "request":
            raise llm.LLMError("quota exhausted")
        return "invalid"

    monkeypatch.setattr(llm, "chat", fake_chat)
    with pytest.raises(llm.LLMError):
        llm.chat_with_escalation("system", "user", validate=lambda text: False)
    assert calls == [llm.ModelTier.FAST]


def test_nebius_escalation_preserved(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "nebius")
    calls = []

    def fake_chat(*args, **kwargs):
        calls.append(kwargs["tier"])
        return "ok" if kwargs["tier"] == llm.ModelTier.POWER else "invalid"

    monkeypatch.setattr(llm, "chat", fake_chat)
    assert llm.chat_with_escalation("system", "user", validate=lambda x: x == "ok") == "ok"
    assert calls == [llm.ModelTier.FAST, llm.ModelTier.POWER]


def test_chat_forwards_json_output_mode(monkeypatch):
    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok":true}'))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm, "get_client", lambda tier: client)
    monkeypatch.setattr(llm, "_resolve", lambda tier: ("fake-model", "unused"))
    assert llm.chat("system", "user", response_format={"type": "json_object"}) == '{"ok":true}'
    assert captured["response_format"] == {"type": "json_object"}
