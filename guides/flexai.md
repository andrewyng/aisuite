# FlexAI

To use [FlexAI](https://flex.ai) with `aisuite`, you'll need a FlexAI account. After logging in, create an API key. Once you have your key, add it to your environment as follows:

```shell
export FLEXAI_API_KEY="your-flexai-api-key"
```

FlexAI serves open models through an OpenAI-compatible API at `https://api.flex.ai/v1`. To use the EU region, set the base URL:

```shell
export FLEXAI_BASE_URL="https://eu.api.flex.ai/v1"
```

Model ids are the bare names returned by `GET /v1/models` (e.g. `gpt-oss-120b`, `DeepSeek-V4.1-Flash-1214`).

## Create a Chat Completion

(Note: FlexAI uses an API format consistent with OpenAI, hence why we need to install `openai`.)

Install the `openai` Python client:

Example with pip:
```shell
pip install openai
```

Example with poetry:
```shell
poetry add openai
```

In your code:
```python
import aisuite as ai
client = ai.Client()

provider = "flexai"
model_id = "gpt-oss-120b"

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What's the weather like in San Francisco?"},
]

response = client.chat.completions.create(
    model=f"{provider}:{model_id}",
    messages=messages,
)

print(response.choices[0].message.content)
```

See the [FlexAI documentation](https://docs.flex.ai) for the full list of available models.

Happy coding! If you'd like to contribute, please read our [Contributing Guide](../CONTRIBUTING.md).
