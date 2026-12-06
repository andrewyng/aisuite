# MartLLM

[MartLLM](https://martllm.com) is one OpenAI-compatible API key for GPT, Claude, Gemini, DeepSeek, GLM, Qwen, Kimi and other models. To use it with `aisuite`, [sign up](https://martllm.com/signup), add prepaid credit, and create an API key in the dashboard. Then add it to your environment:

```shell
export MARTLLM_API_KEY="your-martllm-api-key"
```

## Create a Chat Completion

MartLLM uses the OpenAI API format, so install the `openai` Python client:

```shell
pip install openai
```

In your code:
```python
import aisuite as ai
client = ai.Client()

provider = "martllm"
model_id = "deepseek/deepseek-v4-flash"

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What’s the weather like in San Francisco?"},
]

response = client.chat.completions.create(
    model=f"{provider}:{model_id}",
    messages=messages,
)

print(response.choices[0].message.content)
```

Model ids look like `<maker>/<model>`; see the [model list](https://martllm.com/models) or `GET https://api.martllm.com/v1/models`.

Happy coding! If you’d like to contribute, please read our [Contributing Guide](../CONTRIBUTING.md).
