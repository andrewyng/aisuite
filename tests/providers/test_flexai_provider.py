"""Tests for the FlexAI provider."""

from unittest.mock import MagicMock, patch
import pytest

from aisuite.provider import LLMError
from aisuite.providers.flexai_provider import FlexaiProvider
from aisuite.framework.chat_completion_response import ChatCompletionResponse


@pytest.fixture(autouse=True)
def set_api_key_env_var(monkeypatch):
    """Fixture to set the FlexAI environment variables for tests."""
    monkeypatch.setenv("FLEXAI_API_KEY", "test-api-key")
    monkeypatch.delenv("FLEXAI_BASE_URL", raising=False)


def _mock_response(content, usage=None, tool_calls=None):
    message = {"content": content, "role": "assistant"}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    data = {
        "choices": [{"message": message}],
        "model": "test-model",
        "created": 12345,
        "id": "chatcmpl-mockid",
    }
    if usage is not None:
        data["usage"] = usage
    mock_response = MagicMock()
    mock_response.model_dump.return_value = data
    return mock_response


def test_flexai_provider():
    """Test that the provider is initialized and chat completions are requested."""

    message_history = [{"role": "user", "content": "Hello!"}]
    selected_model = "our-favorite-model"
    chosen_temperature = 0.75
    response_text_content = "mocked-text-response-from-model"

    provider = FlexaiProvider()
    assert str(provider.client.base_url).rstrip("/") == "https://api.flex.ai/v1"

    with patch.object(
        provider.client.chat.completions,
        "create",
        return_value=_mock_response(response_text_content),
    ) as mock_create:
        response = provider.chat_completions_create(
            messages=message_history,
            model=selected_model,
            temperature=chosen_temperature,
        )

        mock_create.assert_called_once_with(
            messages=message_history,
            model=selected_model,
            temperature=chosen_temperature,
        )

        assert isinstance(response, ChatCompletionResponse)
        assert response.choices[0].message.content == response_text_content
        assert response.usage is None


def test_flexai_provider_with_usage():
    """Tests that usage data is correctly parsed when present in the response."""

    provider = FlexaiProvider()
    usage = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}

    with patch.object(
        provider.client.chat.completions,
        "create",
        return_value=_mock_response("hi", usage=usage),
    ):
        response = provider.chat_completions_create(
            messages=[{"role": "user", "content": "Hello!"}],
            model="our-favorite-model",
        )

    assert response.usage is not None
    assert response.usage.prompt_tokens == 10
    assert response.usage.completion_tokens == 20
    assert response.usage.total_tokens == 30


def test_flexai_provider_tool_calling():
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
    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
        }
    ]

    provider = FlexaiProvider()

    with patch.object(
        provider.client.chat.completions,
        "create",
        return_value=_mock_response(None, tool_calls=tool_calls),
    ) as mock_create:
        response = provider.chat_completions_create(
            messages=messages,
            model="our-favorite-model",
            tools=tools,
            tool_choice="auto",
        )

        mock_create.assert_called_once_with(
            messages=messages,
            model="our-favorite-model",
            tools=tools,
            tool_choice="auto",
        )

    tool_call = response.choices[0].message.tool_calls[0]
    assert tool_call.function.name == "get_weather"
    assert tool_call.function.arguments == '{"city": "SF"}'


def test_flexai_provider_base_url_from_env(monkeypatch):
    """FLEXAI_BASE_URL overrides the default endpoint (e.g. the EU region)."""
    monkeypatch.setenv("FLEXAI_BASE_URL", "https://eu.api.flex.ai/v1")
    provider = FlexaiProvider()
    assert str(provider.client.base_url).rstrip("/") == "https://eu.api.flex.ai/v1"


def test_flexai_provider_base_url_from_config(monkeypatch):
    """An explicit base_url in the config wins over the environment."""
    monkeypatch.setenv("FLEXAI_BASE_URL", "https://eu.api.flex.ai/v1")
    provider = FlexaiProvider(base_url="https://example.test/v1")
    assert str(provider.client.base_url).rstrip("/") == "https://example.test/v1"


def test_flexai_provider_missing_api_key(monkeypatch):
    """A missing key fails fast with a clear message."""
    monkeypatch.delenv("FLEXAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="FLEXAI_API_KEY"):
        FlexaiProvider()


def test_flexai_provider_wraps_errors():
    """Errors from the underlying client surface as LLMError."""
    provider = FlexaiProvider()
    with patch.object(
        provider.client.chat.completions,
        "create",
        side_effect=RuntimeError("boom"),
    ):
        with pytest.raises(LLMError, match="boom"):
            provider.chat_completions_create(
                messages=[{"role": "user", "content": "Hello!"}],
                model="our-favorite-model",
            )
