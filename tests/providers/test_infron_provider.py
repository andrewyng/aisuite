import json

import httpx
import pytest

from aisuite import Client
from aisuite.providers.infron_provider import InfronProvider


def test_infron_requires_its_own_key(monkeypatch):
    monkeypatch.delenv("INFRON_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "other-key")
    with pytest.raises(ValueError, match="INFRON_API_KEY"):
        InfronProvider()


def test_explicit_config_wins(monkeypatch):
    monkeypatch.setenv("INFRON_API_KEY", "from-env")
    provider = InfronProvider(api_key="explicit", base_url="https://example.org/v1")
    for client in (provider.client, provider.aclient):
        assert client.api_key == "explicit"
        assert str(client.base_url).rstrip("/") == "https://example.org/v1"
    assert provider.audio is None


@pytest.mark.parametrize("stream", [False, True])
def test_chat_preserves_the_model_id(monkeypatch, stream):
    monkeypatch.setenv("INFRON_API_KEY", "test-infron")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.org/v1")

    def respond(self, request):
        assert str(request.url) == "https://llm.onerouter.pro/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-infron"
        body = json.loads(request.content)
        assert body["model"] == "openai/gpt-5-mini"
        assert body.get("stream", False) is stream
        if stream:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=b'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
                b"data: [DONE]\n\n",
            )
        message = {"role": "assistant", "content": "ok"}
        return httpx.Response(200, json={"choices": [{"index": 0, "message": message}]})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    result = Client().chat.completions.create(
        model="infron:openai/gpt-5-mini",
        messages=[{"role": "user", "content": "hello"}],
        stream=stream,
    )
    if stream:
        assert [chunk.choices[0].delta.content for chunk in result] == ["ok"]
    else:
        assert result.choices[0].message.content == "ok"
