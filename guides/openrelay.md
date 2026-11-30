# OpenRelay

To use OpenRelay with `aisuite`, you need an [OpenRelay](https://openrelay.inc) account. Sign up at the [OpenRelay console](https://app.openrelay.inc) and create an API key (keys start with `or_`). Accounts are prepaid, so add a deposit before your first call. Once you have a key, add it to your environment as follows:

```shell
export OPENRELAY_API_KEY="your-openrelay-api-key"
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

provider = "openrelay"
model_id = "openrelay/glm-5.3-flash"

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

OpenRelay model ids include the `openrelay/` prefix, so the full aisuite model string is `openrelay:openrelay/<model>`. Chat models:

| Model id | Context (tokens) | Max output | Input |
|---|---|---|---|
| `openrelay/kimi-k3.1-pro` | 262,144 | 262,144 | text, image |
| `openrelay/deepseek-v4.1-flash` | 393,216 | 384,000 | text, image |
| `openrelay/glm-5.3-flash` | 262,144 | 131,072 | text, image |
| `openrelay/gemma-4-31b` | 256,000 | 32,768 | text |

All four support tool calling, `response_format` (`json_schema` and `json_object`) and `stream=True`. Reasoning text comes back in `message.reasoning_content`. `openrelay/kimi-k3.1-pro` rejects `frequency_penalty` and `presence_penalty` with a 400, so leave them out for that model.

See the [OpenRelay model list](https://docs.openrelay.inc/docs/inference/models) and [pricing](https://docs.openrelay.inc/docs/inference/pricing) for details.

Happy coding! If you’d like to contribute, please read our [Contributing Guide](../CONTRIBUTING.md).
