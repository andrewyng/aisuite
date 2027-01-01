import os

from aisuite.providers.openai_provider import OpenaiProvider


class InfronProvider(OpenaiProvider):
    """Use Infron's OpenAI-compatible chat endpoint with a dedicated key."""

    def __init__(self, **config):
        config.setdefault("api_key", os.getenv("INFRON_API_KEY"))
        if not config["api_key"]:
            raise ValueError("Provide api_key or set INFRON_API_KEY for Infron.")
        if not config.get("base_url"):
            config["base_url"] = "https://llm.onerouter.pro/v1"
        super().__init__(**config)
        self.audio = None
