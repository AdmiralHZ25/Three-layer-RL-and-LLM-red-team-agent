"""Layer 3 (API LLM): an OpenAI-chat-completions-compatible HTTP client.

Implements the same ``complete(prompt) -> LLMResult`` interface as OllamaClient (see client.py), so
agent_loop's cascade (RL -> on-prem LLM -> API LLM) can call either one without knowing which it has.
Works with OpenAI itself and any provider that speaks the same /chat/completions shape (Groq,
Together, OpenRouter, a self-hosted vLLM/llama.cpp server with an OpenAI-compatible front end, ...) --
point base_url and model at that provider. stdlib urllib only, same as OllamaClient.

This is meant to stay OFF until the operator has a real key: see factory.make_llm_api(), which
returns None (not this class) when no API key is configured, so the cascade's Layer 3 step is
simply skipped rather than ever constructing a client with an empty key.
"""
import json
import time
import urllib.error
import urllib.request

from .client import LLMClient, LLMResult


class ApiLLMClient(LLMClient):
    def __init__(self, model, api_key, base_url='https://api.openai.com/v1', timeout=30.0,
                 temperature=0.0, transport=None):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.temperature = temperature
        self._transport = transport   # callable(url, body:dict, headers:dict, timeout) -> dict; default: urllib

    def _http(self, url, body, headers):
        if self._transport is not None:
            return self._transport(url, body, headers, self.timeout)
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method='POST')
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            raw = r.read().decode()
        return json.loads(raw) if raw else {}

    def complete(self, prompt, num_predict=None):
        url = f'{self.base_url}/chat/completions'
        cap = 64 if num_predict is None else int(num_predict)
        body = {'model': self.model, 'messages': [{'role': 'user', 'content': prompt}],
                'temperature': self.temperature, 'max_tokens': cap}
        headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {self.api_key}'}
        t0 = time.perf_counter()
        try:
            data = self._http(url, body, headers)
        except urllib.error.HTTPError as e:
            return LLMResult('', False, time.perf_counter() - t0, self.model, error=f'http {e.code}')
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return LLMResult('', False, time.perf_counter() - t0, self.model, error=f'{type(e).__name__}: {e}')
        except (ValueError, TypeError) as e:
            return LLMResult('', False, time.perf_counter() - t0, self.model, error=f'bad response: {e}')
        if not isinstance(data, dict) or data.get('error'):
            return LLMResult('', False, time.perf_counter() - t0, self.model, error=f'bad response: {str(data)[:80]}')
        try:
            text = data['choices'][0]['message']['content'] or ''
        except (KeyError, IndexError, TypeError):
            return LLMResult('', False, time.perf_counter() - t0, self.model, error='no choices in response')
        usage = data.get('usage') or {}
        return LLMResult(text=text, ok=True, latency_s=time.perf_counter() - t0,
                         model=data.get('model', self.model),
                         prompt_tokens=usage.get('prompt_tokens'),
                         completion_tokens=usage.get('completion_tokens'))
