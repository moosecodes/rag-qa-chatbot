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
