from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from aisuite.providers.openrelay_provider import OpenrelayProvider


@pytest.fixture(autouse=True)
def set_api_key_env_var(monkeypatch):
    """Fixture to set environment variables for tests."""
    monkeypatch.setenv("OPENRELAY_API_KEY", "test-api-key")


def test_init_points_at_openrelay_endpoint():
    provider = OpenrelayProvider()
    assert str(provider.client.base_url) == "https://inference.openrelay.inc/v1/"
    assert str(provider.aclient.base_url) == "https://inference.openrelay.inc/v1/"
    assert provider.client.api_key == "test-api-key"


def test_init_prefers_api_key_from_config():
    provider = OpenrelayProvider(api_key="config-api-key")
    assert provider.client.api_key == "config-api-key"


def test_init_without_api_key_raises(monkeypatch):
    monkeypatch.delenv("OPENRELAY_API_KEY")
    with pytest.raises(ValueError, match="OPENRELAY_API_KEY"):
        OpenrelayProvider()


def test_audio_is_not_offered():
    assert OpenrelayProvider().audio is None


def test_openrelay_provider():
    """The provider is initialized and chat completions are requested successfully."""

    message_history = [{"role": "user", "content": "Hello!"}]
    selected_model = "openrelay/glm-5.3-flash"
    response_text_content = "mocked-text-response-from-model"

    provider = OpenrelayProvider()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message = MagicMock()
    mock_response.choices[0].message.content = response_text_content

    with patch.object(
        provider.client.chat.completions,
        "create",
        return_value=mock_response,
    ) as mock_create:
        response = provider.chat_completions_create(
            messages=message_history,
            model=selected_model,
            temperature=0.75,
        )

        mock_create.assert_called_with(
            messages=message_history,
            model=selected_model,
            temperature=0.75,
        )

        assert response.choices[0].message.content == response_text_content


def test_openrelay_provider_tool_calling():
    """tools are forwarded unchanged and tool_calls in the response survive."""

    messages = [{"role": "user", "content": "What's the weather in SF?"}]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    selected_model = "openrelay/kimi-k3.1-pro"

    provider = OpenrelayProvider()

    tool_call = SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(name="get_weather", arguments='{"city": "SF"}'),
    )
    mock_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(
                    role="assistant", content=None, tool_calls=[tool_call]
                ),
            )
        ]
    )

    with patch.object(
        provider.client.chat.completions,
        "create",
        return_value=mock_response,
    ) as mock_create:
        response = provider.chat_completions_create(
            messages=messages,
            model=selected_model,
            tools=tools,
            tool_choice="auto",
        )

        mock_create.assert_called_with(
            messages=messages,
            model=selected_model,
            tools=tools,
            tool_choice="auto",
        )

        assert response.choices[0].finish_reason == "tool_calls"
        assert response.choices[0].message.tool_calls[0].function.name == "get_weather"
        assert (
            response.choices[0].message.tool_calls[0].function.arguments
            == '{"city": "SF"}'
        )


def test_openrelay_provider_streaming():
    """stream requests reach the API with stream=True and chunks pass through."""

    messages = [{"role": "user", "content": "Count to 3"}]
    selected_model = "openrelay/deepseek-v4.1-flash"
    chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="1"))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="2"))]),
    ]

    provider = OpenrelayProvider()

    with patch.object(
        provider.client.chat.completions,
        "create",
        return_value=iter(chunks),
    ) as mock_create:
        received = list(
            provider.chat_completions_create_stream(
                model=selected_model, messages=messages
            )
        )

        mock_create.assert_called_with(
            model=selected_model,
            messages=messages,
            stream=True,
        )

    assert received == chunks
