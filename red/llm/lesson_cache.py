"""Persistent lesson cache: reuse a previously ACCEPTED LLM action for the same situation.

The advisor's rule "don't ask the LLM the same question again and again": when the chooser meets a
situation it has already resolved through the LLM, it replays the accepted action class instead of
calling the LLM a second time. A situation is keyed by the routed stage and the set of legal
action-class names (see the shortcut note on ``signature``).
"""
import json
import os


class LessonCache:
    def __init__(self, path=None):
        self.path = path
        self._cache = {}
        if path and os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                self._cache = json.load(f)

    # shortcut: situation keyed only by stage + the set of legal action-class names, not full network/knowledge state; upgrade to include a knowledge/topology hash if it over-generalizes
    def signature(self, stage, opts, candidates):
        return f"{stage}|" + ",".join(sorted(type(candidates[i][1]).__name__ for i in opts))

    def lookup(self, stage, opts, candidates):
        """Return the opts position of the stored action class, or None (cold, or action no longer legal)."""
        want = self._cache.get(self.signature(stage, opts, candidates))
        if want is None:
            return None
        for p in range(len(opts)):
            if type(candidates[opts[p]][1]).__name__ == want:
                return p
        return None

    def store(self, stage, opts, candidates, chosen_opts_index):
        """Record signature -> accepted action-class name; persist to JSON if a path was given."""
        self._cache[self.signature(stage, opts, candidates)] = type(candidates[opts[chosen_opts_index]][1]).__name__
        if self.path:
            tmp = f'{self.path}.tmp'   # str() so a pathlib.Path works too, not only a str path
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(self._cache, f)
            os.replace(tmp, self.path)
