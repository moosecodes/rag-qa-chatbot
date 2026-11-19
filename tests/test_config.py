import pytest

from rag_chatbot import config
from rag_chatbot.config import Settings


@pytest.fixture
def clean_env(monkeypatch):
    for k in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_openai_key_uses_default_endpoint(clean_env):
    clean_env.setenv("OPENAI_API_KEY", "sk-123")
    s = Settings()
    assert s.api_key == "sk-123" and s.base_url is None


def test_explicit_base_url_is_respected(clean_env):
    clean_env.setenv("OPENAI_API_KEY", "sk-123")
    clean_env.setenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
    assert Settings().base_url == "http://localhost:8000/v1"


def test_missing_key_gives_clear_error(clean_env):
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        Settings().require_api_key()


def test_cli_exits_cleanly_without_key(clean_env, capsys):
    from rag_chatbot.__main__ import main

    clean_env.setattr(config, "_resolve_api_key", lambda: None)
    with pytest.raises(SystemExit) as exc:
        main(["ask", "hello"])
    assert exc.value.code == 1
    assert "No API key" in capsys.readouterr().err


def _captured_kwargs(settings, **overrides):
    """The keyword arguments LLMClient sends to chat.completions.create."""
    from rag_chatbot.llm import LLMClient
    calls = []

    class _Completions:
        def create(self, **kw):
            calls.append(kw)
            from types import SimpleNamespace as NS
            return NS(choices=[NS(message=NS(content="ok"))],
                      usage=NS(prompt_tokens=1, completion_tokens=1))

    s = settings.with_overrides(api_key="sk-test", **overrides)
    client = LLMClient(s)
    client._client = type("C", (), {"chat": type("Ch", (), {"completions": _Completions()})()})()
    client.chat([{"role": "user", "content": "hi"}], json_mode=True)
    return calls[0]


def test_chat_sends_current_parameter_names(settings):
    kw = _captured_kwargs(settings, chat_model="gpt-6-luna", reasoning_effort="none",
                          max_output_tokens=321)
    assert kw["model"] == "gpt-6-luna" and kw["reasoning_effort"] == "none"
    assert kw["max_completion_tokens"] == 321 and "max_tokens" not in kw
    assert kw["temperature"] == 0.0 and kw["response_format"] == {"type": "json_object"}


def test_reasoning_effort_off_omits_the_parameter(settings):
    assert "reasoning_effort" not in _captured_kwargs(settings, reasoning_effort="off")
