"""RED_LLM_NO_THINK: OllamaClient sends think:false when no_think is set (thinking models that aren't qwen3)."""
import unittest
from red.llm.ollama import OllamaClient


def _capture():
    seen = {}
    def transport(url, body, timeout):
        seen['body'] = body
        return {'response': 'ACTION: 1'}
    return seen, transport


class NoThinkTests(unittest.TestCase):
    def test_no_think_sends_think_false_for_non_qwen3(self):
        seen, tr = _capture()
        OllamaClient(model='cyberstrike-offsec-35b', no_think=True, transport=tr).complete('x')
        self.assertIs(seen['body'].get('think'), False)

    def test_default_omits_think_for_non_qwen3(self):
        seen, tr = _capture()
        OllamaClient(model='cyberstrike-offsec-35b', no_think=False, transport=tr).complete('x')
        self.assertNotIn('think', seen['body'])

    def test_qwen3_still_sends_think_false(self):
        seen, tr = _capture()
        OllamaClient(model='qwen3-red', transport=tr).complete('x')
        self.assertIs(seen['body'].get('think'), False)


if __name__ == '__main__':
    unittest.main()
