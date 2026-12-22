"""FlexAI provider for the aisuite."""

import os
import openai
from aisuite.provider import Provider, LLMError
from aisuite.providers.message_converter import OpenAICompliantMessageConverter

BASE_URL = "https://api.flex.ai/v1"


# pylint: disable=too-few-public-methods
class FlexaiProvider(Provider):
    """Provider for FlexAI.

    FlexAI (https://flex.ai) serves open models through an OpenAI-compatible
    API. Model ids are the bare names returned by ``GET /v1/models``, e.g.
    ``gpt-oss-120b`` or ``DeepSeek-V4.1-Flash-1214``.
    """

    def __init__(self, **config):
        """
        Initialize the FlexAI provider with the given configuration.
        Pass the entire configuration dictionary to the OpenAI client constructor.
        """
        # Ensure API key is provided either in config or via environment variable
        config.setdefault("api_key", os.getenv("FLEXAI_API_KEY"))
        if not config["api_key"]:
            raise ValueError(
                "FlexAI API key is missing. Please provide it in the config or "
                "set the FLEXAI_API_KEY environment variable."
            )
        # Default to the global endpoint; override via config or FLEXAI_BASE_URL
        # (e.g. https://eu.api.flex.ai/v1 for the EU region).
        config.setdefault("base_url", os.getenv("FLEXAI_BASE_URL") or BASE_URL)

        # Pass the entire config to the OpenAI client constructor
        self.client = openai.OpenAI(**config)
        # Using OpenAICompliantMessageConverter since FlexAI's response format is
        # the same as OpenAI's.
        self.transformer = OpenAICompliantMessageConverter()

        super().__init__()

    def chat_completions_create(self, model, messages, **kwargs):
        # Any exception raised by OpenAI will be returned to the caller.
        try:
            transformed_messages = self.transformer.convert_request(messages)
            response = self.client.chat.completions.create(
                model=model,
                messages=transformed_messages,
                **kwargs,  # Pass any additional arguments to the FlexAI API
            )
            return self.transformer.convert_response(response.model_dump())
        except Exception as e:
            raise LLMError(f"An error occurred: {e}") from e
