"""On-prem LLM via Ollama's HTTP API, implementing the ``complete(prompt) -> LLMResult`` interface.

stdlib ``urllib`` only (no new dependency). POST /api/generate with ``stream=False`` and a timeout; token
counts come from Ollama's ``prompt_eval_count`` / ``eval_count`` (left as None if absent). On any timeout,
transport, HTTP or decode error it returns ``ok=False`` with a short ``error`` and NEVER raises, so the
hybrid pipeline falls through deterministically. A ``transport`` callable can be injected so tests run with
no network. The model (D5: Qwen3-14B prototype, not yet frozen) and host are configurable.
"""
import http.client
import json
import math
import time
import urllib.error
import urllib.request

from .client import LLMClient, LLMResult


def parse_ollama_logprobs(raw_logprobs):
    """Extract ((token, logprob), ...) and geometric-mean probability in [0, 1] from Ollama logprobs."""
    if not isinstance(raw_logprobs, list) or not raw_logprobs:
        return None, None
    pairs = []
    values = []
    for item in raw_logprobs:
        if not isinstance(item, dict):
            continue
        lp = item.get('logprob')
        if lp is None:
            continue
        try:
            lp_f = float(lp)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(lp_f) or lp_f > 0.0:
            continue
        tok = str(item.get('token', ''))
        pairs.append((tok, lp_f))
        values.append(lp_f)
    if not values:
        return None, None
    conf = math.exp(sum(values) / len(values))
    return tuple(pairs), min(max(float(conf), 0.0), 1.0)


def decision_token_confidence(logprobs, fallback_conf=None):
    """Confidence computed specifically from numeric choice token(s) in an ``ACTION: <N>`` reply.

    Averaging over formatting tokens ('ACTION', ':') inflates confidence because boilerplate tokens
    routinely have probability ~0.99 even when the model is torn between candidate 0 and 1. Isolating
    digit-bearing tokens gives a sharper uncertainty signal; falls back to ``fallback_conf`` when no
    digit token logprob is present.
    """
    if not logprobs:
        return fallback_conf
    digit_lps = []
    for tok, lp in logprobs:
        s = str(tok or '').strip()
        if s and any(ch.isdigit() for ch in s):
            try:
                lp_f = float(lp)
            except (TypeError, ValueError):
                continue
            if math.isfinite(lp_f) and lp_f <= 0.0:
                digit_lps.append(lp_f)
    if not digit_lps:
        return fallback_conf
    # Use the final numeric choice token(s) in case an earlier line echoed a number
    tail = digit_lps[-2:] if len(digit_lps) > 2 else digit_lps
    return min(max(float(math.exp(sum(tail) / len(tail))), 0.0), 1.0)


class OllamaClient(LLMClient):
    def __init__(self, model='qwen3', base_url='http://127.0.0.1:11434', timeout=30.0,
                 temperature=0.0, options=None, transport=None, no_think=False, num_ctx=16384,
                 logprobs=False, top_logprobs=None):
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.temperature = temperature
        self.options = dict(options or {})
        self._transport = transport          # callable(url, body:dict, timeout) -> dict; default: urllib
        self.no_think = no_think              # send think:false too (thinking models that aren't qwen3)
        self.num_ctx = int(num_ctx)
        self.logprobs = bool(logprobs)
        self.top_logprobs = int(top_logprobs) if top_logprobs is not None else None

    def _http(self, url, body):
        if self._transport is not None:
            return self._transport(url, body, self.timeout)
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            raw = r.read().decode()
        return json.loads(raw) if raw else {}

    def complete(self, prompt, num_predict=None, logprobs=None, top_logprobs=None):
        url = f'{self.base_url}/api/generate'
        # Default reply cap is 16 tokens (qwen3 thinking used the budget with no index, measured 2026-11-18). That default
        # is kept for the index-only pipeline. The Caldera agent loop passes its own cap per call, because a plan, a stop
        # reason or an evidence quote does not fit in 16 tokens (it was cut off in the 19 Nov runs).
        cap = 16 if num_predict is None else int(num_predict)
        body = {'model': self.model, 'prompt': prompt, 'stream': False,
                'options': {'temperature': self.temperature, 'num_predict': cap, 'num_ctx': self.num_ctx, **self.options}}
        want_lp = self.logprobs if logprobs is None else bool(logprobs)
        if want_lp:
            body['logprobs'] = True
            tlp = self.top_logprobs if top_logprobs is None else int(top_logprobs)
            if tlp is not None:
                body['top_logprobs'] = tlp
        # Disable thinking only for Qwen3 models: they enable chain-of-thought by default and
        # output a <think>…</think> block that breaks the integer-only acceptance gate.
        if self.no_think or 'qwen3' in self.model.lower():
            body['think'] = False
        t0 = time.perf_counter()
        try:
            data = self._http(url, body)
        except urllib.error.HTTPError as e:
            return LLMResult('', False, time.perf_counter() - t0, self.model, error=f'http {e.code}')
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as e:
            return LLMResult('', False, time.perf_counter() - t0, self.model,
                             error=f'{type(e).__name__}: {e}')
        except (ValueError, TypeError) as e:
            return LLMResult('', False, time.perf_counter() - t0, self.model,
                             error=f'bad response: {e}')
        if not isinstance(data, dict) or data.get('error'):
            return LLMResult('', False, time.perf_counter() - t0, self.model,
                             error=f'bad response: {str(data)[:80]}')
        parsed_lp, conf = parse_ollama_logprobs(data.get('logprobs'))
        return LLMResult(text=data.get('response', ''), ok=True, latency_s=time.perf_counter() - t0,
                         model=data.get('model', self.model),
                         prompt_tokens=data.get('prompt_eval_count'),
                         completion_tokens=data.get('eval_count'),
                         confidence=conf, logprobs=parsed_lp)
