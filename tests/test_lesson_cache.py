"""Unit tests for the LessonCache (B1): reuse a previously ACCEPTED LLM action for a recurring situation.

No torch, no numpy: tiny fake candidates whose element [1] is an object named for the action class.
Run from the RED_AGENT folder:  python -B -m unittest tests.test_lesson_cache -v
"""
import os
import tempfile
import unittest

from red.llm.lesson_cache import LessonCache


class Discover:
    pass


class Exploit:
    pass


def _cand(action, target='h1'):
    return (None, action, None, target)


# Three legal options, one per action class; opts lists their candidate indices.
CANDS = [_cand(Discover()), _cand(Exploit()), _cand(Discover(), 'h2')]
OPTS = [0, 1]          # Discover at opts position 0, Exploit at opts position 1
STAGE = 'DISCOVERY'


class LessonCacheTests(unittest.TestCase):
    def test_cold_lookup_returns_none(self):
        self.assertIsNone(LessonCache().lookup(STAGE, OPTS, CANDS))

    def test_store_then_lookup_returns_opts_position(self):
        lc = LessonCache()
        lc.store(STAGE, OPTS, CANDS, 1)                 # accepted Exploit (opts position 1)
        self.assertEqual(lc.lookup(STAGE, OPTS, CANDS), 1)

    def test_lookup_none_when_stored_action_no_longer_legal(self):
        lc = LessonCache()
        lc.store(STAGE, OPTS, CANDS, 1)                 # remember Exploit for {Discover, Exploit}
        # A later situation where Exploit is no longer among the legal options (only Discover-class ones).
        opts_no_exploit = [0, 2]                        # both candidates are Discover
        self.assertIsNone(lc.lookup(STAGE, opts_no_exploit, CANDS))

    def test_json_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'lessons.json')
            lc = LessonCache(path)
            lc.store(STAGE, OPTS, CANDS, 0)             # accepted Discover (opts position 0)
            self.assertTrue(os.path.exists(path))
            reopened = LessonCache(path)
            self.assertEqual(reopened.lookup(STAGE, OPTS, CANDS), 0)

    def test_store_accepts_a_pathlib_path(self):
        # Regression: store() built the temp name with self.path + '.tmp', which raised TypeError when
        # path was a pathlib.Path (as pipeline_eval passes). It must work with a Path, not only a str.
        import pathlib
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / 'lessons.json'
            lc = LessonCache(path)
            lc.store(STAGE, OPTS, CANDS, 1)             # accepted Exploit (opts position 1)
            self.assertTrue(path.exists())
            self.assertEqual(LessonCache(path).lookup(STAGE, OPTS, CANDS), 1)


if __name__ == '__main__':
    unittest.main()
