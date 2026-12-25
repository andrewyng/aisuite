"""Tests for the Groq provider."""

from unittest.mock import MagicMock, patch

import pytest

from aisuite.framework.message import Message
from aisuite.providers.groq_provider import GroqMessageConverter, GroqProvider


@pytest.fixture(autouse=True)
def set_api_key_env_var(monkeypatch):
    """Fixture to set environment variables for tests."""
    monkeypatch.setenv("GROQ_API_KEY", "test-api-key")


def test_groq_provider():
    """Test that the provider is initialized and chat completions are requested."""

    user_greeting = "Hello!"
    message_history = [{"role": "user", "content": user_greeting}]
    selected_model = "our-favorite-model"
    chosen_temperature = 0.75
    response_text_content = "mocked-text-response-from-model"

    provider = GroqProvider()
    mock_response = MagicMock()
    mock_response.model_dump.return_value = {
        "choices": [{"message": {"content": response_text_content}}]
    }

    with patch.object(
        provider.client.chat.completions,
        "create",
        return_value=mock_response,
    ) as mock_create:
        response = provider.chat_completions_create(
            messages=message_history,
            model=selected_model,
            temperature=chosen_temperature,
        )

        mock_create.assert_called_with(
            messages=message_history,
            model=selected_model,
            temperature=chosen_temperature,
        )

        assert response.choices[0].message.content == response_text_content


def test_groq_provider_with_usage():
    """Tests that usage data is correctly parsed when present in the response."""

    user_greeting = "Hello!"
    message_history = [{"role": "user", "content": user_greeting}]
    selected_model = "our-favorite-model"
    chosen_temperature = 0.75
    response_text_content = "mocked-text-response-from-model"

    provider = GroqProvider()
    mock_response = MagicMock()
    mock_response.model_dump.return_value = {
        "choices": [
            {"message": {"content": response_text_content, "role": "assistant"}}
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
        },
    }

    with patch.object(
        provider.client.chat.completions,
        "create",
        return_value=mock_response,
    ):
        response = provider.chat_completions_create(
            messages=message_history,
            model=selected_model,
            temperature=chosen_temperature,
        )

        assert response.usage is not None
        assert response.usage.prompt_tokens == 10
        assert response.usage.completion_tokens == 20
        assert response.usage.total_tokens == 30


def test_groq_replays_assistant_tool_call_without_reasoning_content():
    tool_call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": "{}"},
    }
    assistant = Message(role="assistant", tool_calls=[tool_call])
    result = {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"}

    messages = GroqMessageConverter.convert_request([assistant, result])

    assert "reasoning_content" not in messages[0]
    assert messages[0]["tool_calls"] == [tool_call]
    assert messages[1] == result


def test_groq_preserves_native_reasoning_and_original_history():
    history = {
        "role": "assistant",
        "content": "Sunny",
        "reasoning": "Groq reasoning",
        "reasoning_content": "Other provider reasoning",
    }

    (message,) = GroqMessageConverter.convert_request([history])

    assert "reasoning_content" not in message
    assert message["reasoning"] == "Groq reasoning"
    assert history["reasoning_content"] == "Other provider reasoning"
