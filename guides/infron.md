# Infron

Install aisuite with the existing `openai` extra. Create an [Infron API key](https://infron.ai/dashboard/apiKeys) and set `INFRON_API_KEY` in your server environment. The provider uses its own key even if you also use OpenAI.

Use `infron:` followed by the full ID from the [model catalog](https://infron.ai/models). For example, `infron:openai/gpt-5-mini` sends `openai/gpt-5-mini` to the [chat endpoint](https://infron.ai/docs/overview/quickstart/text). Running this example may incur usage charges.

```python
from aisuite import Client

response = Client().chat.completions.create(
    model="infron:openai/gpt-5-mini",
    messages=[{"role": "user", "content": "Why can a retry raise tail latency?"}],
)
print(response.choices[0].message.content)
```
