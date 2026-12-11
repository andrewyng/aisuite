"""Tests for the Fireworks provider."""

from unittest.mock import patch

import httpx
import pytest

from aisuite.provider import LLMError
from aisuite.providers.fireworks_provider import FireworksProvider


def test_http_error_is_raised_as_llm_error():
    """A non-2xx response surfaces as an LLMError with its status and body."""
    provider = FireworksProvider(api_key="test-api-key")
    request = httpx.Request("POST", FireworksProvider.BASE_URL)
    response = httpx.Response(401, request=request, text='{"error": "invalid api key"}')

    with patch("httpx.post", return_value=response):
        with pytest.raises(LLMError) as exc_info:
            provider.chat_completions_create(
                "accounts/fireworks/models/llama-v3p1-8b-instruct",
                [{"role": "user", "content": "Hello!"}],
            )

    message = str(exc_info.value)
    assert "status code: 401" in message
    assert "invalid api key" in message
