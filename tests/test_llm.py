from types import SimpleNamespace

import httpx
import openai
import pytest

from docchat.config import Settings
from docchat.llm import LLMError, OpenAICompatLLM, missing_setup, provider_key


def test_pasted_key_spaces_and_quotes_are_ignored(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", '  "abc123"  ')
    assert provider_key("GEMINI_API_KEY") == "abc123"
    assert missing_setup(Settings(provider="gemini")) is None
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    assert "GEMINI_API_KEY is not set" in missing_setup(Settings(provider="gemini"))


def rejecting_client(status: int):
    request = httpx.Request("POST", "https://example.test/chat/completions")
    body = [{"error": {"code": status, "message": "Please pass a valid API key"}}]  # Gemini
    error = {400: openai.BadRequestError, 401: openai.AuthenticationError}[status](
        f"Error code: {status}", response=httpx.Response(status, request=request), body=body)

    def create(**_):
        raise error

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


@pytest.mark.parametrize("status", [400, 401])
def test_a_rejected_key_gives_a_clear_error(status):
    llm = OpenAICompatLLM("gemini-flash-lite-latest", None, "bad-key",
                          client=rejecting_client(status))
    with pytest.raises(LLMError, match="Check that the API key is correct"):
        llm.generate(system="s", messages=[{"role": "user", "content": "hi"}])
    with pytest.raises(LLMError, match=f"HTTP {status}.*Please pass a valid API key"):
        list(llm.stream(system="s", messages=[{"role": "user", "content": "hi"}]))
