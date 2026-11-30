import os

from aisuite.providers.openai_provider import OpenaiProvider

BASE_URL = "https://inference.openrelay.inc/v1"


class OpenrelayProvider(OpenaiProvider):
    """
    OpenRelay provider that talks to OpenRelay's OpenAI-compatible API.

    Reusing the OpenAI SDK means tool calls, structured output, streaming and
    async calls flow through unchanged. The API key comes from the ``api_key``
    config key or the ``OPENRELAY_API_KEY`` environment variable.
    See https://docs.openrelay.inc/docs/inference/quickstart
    """

    def __init__(self, **config):
        config.setdefault("api_key", os.getenv("OPENRELAY_API_KEY"))
        if not config["api_key"]:
            raise ValueError(
                "OpenRelay API key is missing. Please provide it in the config or set the OPENRELAY_API_KEY environment variable. You can create an API key at https://app.openrelay.inc"
            )

        config["base_url"] = BASE_URL
        super().__init__(**config)
        # OpenRelay has no audio transcription endpoint.
        self.audio = None
