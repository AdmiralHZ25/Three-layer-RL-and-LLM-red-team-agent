"""Persistent lesson cache: reuse a previously ACCEPTED LLM action for the same situation.

The advisor's rule "don't ask the LLM the same question again and again": when the chooser meets a
situation it has already resolved through the LLM, it replays the accepted action class instead of
calling the LLM a second time. A situation is keyed by the routed stage and the set of legal
action-class names (see the shortcut note on ``signature``).
"""
import json
import os
import threading


class LessonCache:
    def __init__(self, path=None):
        self.path = path
        self._lock = threading.Lock()
        self._cache = {}
        if path and os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                self._cache = json.load(f)

    # shortcut: situation keyed only by stage + the set of legal action-class names, not full network/knowledge state; upgrade to include a knowledge/topology hash if it over-generalizes
    def signature(self, stage, opts, candidates):
        return f"{stage}|" + ",".join(sorted(type(candidates[i][1]).__name__ for i in opts))

    def lookup(self, stage, opts, candidates):
        """Return the opts position of the stored action class, or None (cold, or action no longer legal)."""
        with self._lock:
            want = self._cache.get(self.signature(stage, opts, candidates))
        if want is None:
            return None
        for p in range(len(opts)):
            if type(candidates[opts[p]][1]).__name__ == want:
                return p
        return None

    def store(self, stage, opts, candidates, chosen_opts_index):
        """Record signature -> accepted action-class name; persist to JSON if a path was given."""
        with self._lock:
            self._cache[self.signature(stage, opts, candidates)] = type(candidates[opts[chosen_opts_index]][1]).__name__
            self._persist_locked()

    # ── Caldera ability-level fast-path cache (keyed by stage + state flags + candidate tactics) ──

    @staticmethod
    def caldera_signature(stage, *, elevated=False, av_blocked=False, foothold=False, candidates=()):
        tactics = sorted({(getattr(c, 'tactic', '') or '').strip().lower() for c in candidates if c is not None})
        return f"caldera|{stage}|e={int(bool(elevated))}|av={int(bool(av_blocked))}|f={int(bool(foothold))}|{','.join(tactics)}"

    def lookup_ability(self, sig, candidates):
        """Return the matching PotentialLink if its cached ability_id is currently eligible, else None."""
        with self._lock:
            want_id = self._cache.get(sig)
        if not want_id:
            return None
        for link in candidates:
            if getattr(link, 'ability_id', None) == want_id:
                return link
        return None

    def store_ability(self, sig, ability_id):
        """Persist a verified LLM winning ability_id under a Caldera context signature."""
        if not sig or not ability_id:
            return
        with self._lock:
            self._cache[sig] = str(ability_id)
            self._persist_locked()

    def _persist_locked(self):
        if self.path:
            tmp = f'{self.path}.tmp'   # str() so a pathlib.Path works too, not only a str path
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(self._cache, f)
            os.replace(tmp, self.path)
