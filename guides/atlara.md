# Atlara

[Atlara](https://atlara.ai) is a local-first, OpenAI-compatible AI API. The Atlara desktop app runs open models on your own computer, and the same API at `https://api.atlara.ai/v1` serves them in the cloud when you need more. To use it with `aisuite`, sign up at [cloud.atlara.ai](https://cloud.atlara.ai), create an API key, and add it to your environment:

```shell
export ATLARA_API_KEY="your-atlara-api-key"
```

## Create a Chat Completion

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

provider = "atlara"
model_id = "DeepSeek-V4.1-Flash"

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "How many times has Jurgen Klopp won the Champions League?"},
]

response = client.chat.completions.create(
    model=f"{provider}:{model_id}",
    messages=messages,
)

print(response.choices[0].message.content)
```

Use `atlara:auto` to let Atlara pick a model for each request. The full model list, with context sizes and prices, is public at `https://api.atlara.ai/v1/model-catalogue` (no key needed). See the [Atlara documentation](https://cloud.atlara.ai/docs) for more.

Happy coding! If you’d like to contribute, please read our [Contributing Guide](CONTRIBUTING.md).
