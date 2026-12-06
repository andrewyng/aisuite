"""Tests for MartLLM provider functionality."""

from unittest.mock import MagicMock, patch

import pytest

from aisuite.providers.martllm_provider import MartllmProvider
from aisuite.provider import LLMError
from aisuite.providers.message_converter import OpenAICompliantMessageConverter


@pytest.fixture(autouse=True)
def set_env_vars(monkeypatch):
    """Fixture to set environment variables for tests."""
    monkeypatch.setenv("MARTLLM_API_KEY", "test-martllm-api-key")


@pytest.fixture
def martllm_provider():
    """Create a MartLLM provider instance for testing."""
    return MartllmProvider()


class TestMartllmProvider:
    """Test suite for MartLLM provider initialization."""

    def test_provider_initialization(self, martllm_provider):
        """Test that MartLLM provider initializes correctly."""
        assert martllm_provider is not None
        assert hasattr(martllm_provider, "client")
        assert hasattr(martllm_provider, "transformer")
        # Ensure the base URL is properly overridden for MartLLM
        assert str(martllm_provider.client.base_url) == "https://api.martllm.com/v1/"

    def test_provider_missing_api_key(self, monkeypatch):
        """Test initialization fails when API key is missing."""
        monkeypatch.delenv("MARTLLM_API_KEY", raising=False)
        with pytest.raises(ValueError, match="MartLLM API key is missing"):
            MartllmProvider()


class TestMartLLMChatCompletions:
    """Test suite for MartLLM chat completions functionality."""

    @patch("openai.OpenAI")
    @patch.object(OpenAICompliantMessageConverter, "convert_request")
    def test_chat_completions_create_success(
        self, mock_convert, mock_openai_class, martllm_provider
    ):
        """Test successful chat completion request."""
        # Setup mock client and response
        mock_client_instance = mock_openai_class.return_value
        mock_response = MagicMock()
        mock_client_instance.chat.completions.create.return_value = mock_response

        # Inject the mock client into our provider
        martllm_provider.client = mock_client_instance

        # Mock the message converter
        mock_converted_messages = [{"role": "user", "content": "Transformed"}]
        mock_convert.return_value = mock_converted_messages

        original_messages = [{"role": "user", "content": "Hello"}]

        # Execute the method
        result = martllm_provider.chat_completions_create(
            model="martllm:deepseek/deepseek-v4-flash",
            messages=original_messages,
            temperature=0.7,
        )

        # Assertions
        mock_convert.assert_called_once_with(original_messages)
        mock_client_instance.chat.completions.create.assert_called_once_with(
            model="martllm:deepseek/deepseek-v4-flash",
            messages=mock_converted_messages,
            temperature=0.7,
        )
        assert result == mock_response

    @patch("openai.OpenAI")
    def test_chat_completions_create_error_handling(
        self, mock_openai_class, martllm_provider
    ):
        """Test error handling for API failures."""
        # Setup mock client to throw an exception
        mock_client_instance = mock_openai_class.return_value
        mock_client_instance.chat.completions.create.side_effect = Exception(
            "API Error"
        )

        # Inject the mock client
        martllm_provider.client = mock_client_instance

        # Execute and assert the custom LLMError is raised
        with pytest.raises(LLMError, match="An error occurred: API Error"):
            martllm_provider.chat_completions_create(
                model="martllm:deepseek/deepseek-v4-flash",
                messages=[{"role": "user", "content": "Hello"}],
            )
