"""Offline tests for the Layer 3 (API LLM) client: red/llm/api_client.py and factory.make_llm_api().
No network: a transport callable stands in for urllib, same pattern as OllamaClient's tests.
Run from the RED_AGENT folder:  python -B -m unittest tests.test_api_llm_client -v
"""
import unittest

from red.llm.api_client import ApiLLMClient
from red.llm.factory import make_llm_api


def _client(response, **kwargs):
    seen = {}

    def transport(url, body, headers, timeout):
        seen['url'] = url
        seen['body'] = body
        seen['headers'] = headers
        return response

    client = ApiLLMClient(model='m', api_key='sk-test', transport=transport, **kwargs)
    return client, seen


class ApiLLMClientTests(unittest.TestCase):
    def test_a_normal_reply_is_read_from_the_first_choice(self):
        client, seen = _client({'choices': [{'message': {'content': 'ACTION: 0'}}], 'model': 'm',
                                'usage': {'prompt_tokens': 10, 'completion_tokens': 3}})
        res = client.complete('prompt')
        self.assertTrue(res.ok)
        self.assertEqual(res.text, 'ACTION: 0')
        self.assertEqual(res.prompt_tokens, 10)
        self.assertEqual(res.completion_tokens, 3)

    def test_the_api_key_is_sent_as_a_bearer_token(self):
        client, seen = _client({'choices': [{'message': {'content': 'ok'}}]})
        client.complete('prompt')
        self.assertEqual(seen['headers']['Authorization'], 'Bearer sk-test')

    def test_the_prompt_becomes_one_user_message(self):
        client, seen = _client({'choices': [{'message': {'content': 'ok'}}]})
        client.complete('hello there')
        self.assertEqual(seen['body']['messages'], [{'role': 'user', 'content': 'hello there'}])

    def test_num_predict_becomes_max_tokens(self):
        client, seen = _client({'choices': [{'message': {'content': 'ok'}}]})
        client.complete('prompt', num_predict=256)
        self.assertEqual(seen['body']['max_tokens'], 256)

    def test_default_cap_when_none_is_given(self):
        client, seen = _client({'choices': [{'message': {'content': 'ok'}}]})
        client.complete('prompt')
        self.assertEqual(seen['body']['max_tokens'], 64)

    def test_an_error_body_is_a_clean_failure_not_a_crash(self):
        client, seen = _client({'error': {'message': 'invalid api key'}})
        res = client.complete('prompt')
        self.assertFalse(res.ok)
        self.assertIn('bad response', res.error)

    def test_an_empty_choices_list_is_a_clean_failure(self):
        client, seen = _client({'choices': []})
        res = client.complete('prompt')
        self.assertFalse(res.ok)
        self.assertEqual(res.error, 'no choices in response')

    def test_a_transport_exception_never_propagates(self):
        def boom(url, body, headers, timeout):
            raise TimeoutError('slow provider')
        client = ApiLLMClient(model='m', api_key='sk-test', transport=boom)
        res = client.complete('prompt')
        self.assertFalse(res.ok)
        self.assertIn('TimeoutError', res.error)


class MakeLlmApiTests(unittest.TestCase):
    """Arguments override the config (see make_llm()'s own convention), so these never touch the
    real environment or reload red.config -- no risk of leaking state into other tests."""

    def test_no_key_means_layer_3_stays_off(self):
        self.assertIsNone(make_llm_api(api_key='', model=''))
        self.assertIsNone(make_llm_api(api_key='sk-x', model=''))   # model required too
        self.assertIsNone(make_llm_api(api_key='', model='gpt-x'))  # key required too

    def test_a_configured_key_and_model_build_a_real_client(self):
        client = make_llm_api(api_key='sk-x', model='gpt-x', base_url='https://example.test/v1')
        self.assertIsInstance(client, ApiLLMClient)
        self.assertEqual(client.model, 'gpt-x')
        self.assertEqual(client.api_key, 'sk-x')
        self.assertEqual(client.base_url, 'https://example.test/v1')


if __name__ == '__main__':
    unittest.main()
