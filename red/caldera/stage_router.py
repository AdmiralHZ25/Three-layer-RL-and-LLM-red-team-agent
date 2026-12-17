"""Stage router for the Caldera loop: decides which category the run is in now (recon, advance or impact).

Why this module exists: the CAGE-4 stage router (red/router/stage_router.py) reads simulator snapshots, and by design
it returns UNKNOWN for every real state, so it never routed anything. This router reads the Caldera run state instead:
  - foothold: at least one step on the agent finished with status 0 (the agent is alive and running commands);
  - learned: the run knows at least one fact (ip, host, user, port);
  - elevated: the agent runs as Elevated, or a privilege-escalation step finished with status 0.

The three categories are disjoint. Each category holds several ATT&CK tactics and has its own specialist.
The router picks the category first; the specialist of that category then chooses among that category's candidates.
The category tactics are data (CATEGORY_TACTICS), so they can be changed in one place.
"""

STAGES = ('recon', 'advance', 'impact')

CATEGORY_TACTICS = {
    'recon': frozenset({'discovery', 'collection', 'command-and-control'}),
    'advance': frozenset({'initial-access', 'execution', 'persistence', 'privilege-escalation', 'defense-evasion',
                          'stealth', 'defense-impairment', 'credential-access', 'lateral-movement'}),
    'impact': frozenset({'impact', 'exfiltration'}),
}
# 'multiple' (an ability that spans several tactics) belongs to no category on purpose: it is never routed to a specialist.

_TACTIC_CATEGORY = {tactic: name for name, tactics in CATEGORY_TACTICS.items() for tactic in tactics}
if len(_TACTIC_CATEGORY) != sum(len(t) for t in CATEGORY_TACTICS.values()):
    raise ImportError('a tactic is listed in more than one stage category')


def category_of(tactic):
    """The category (recon, advance or impact) of a Caldera link tactic, or None when it belongs to none."""
    return _TACTIC_CATEGORY.get((tactic or '').strip().lower())


def route_stage(foothold, learned, elevated):
    """(stage, reason). Recon until the agent has a foothold and has learned something; advance until it is elevated;
    impact once it is elevated. Pure function of its three inputs, so the same state always gives the same stage."""
    if not foothold:
        return 'recon', 'no foothold yet'
    if not learned:
        return 'recon', 'nothing learned yet'
    if not elevated:
        return 'advance', 'foothold, agent not elevated'
    return 'impact', 'foothold and elevated'


def stage_links(links, stage):
    """The links whose tactic belongs to ``stage``. Order is kept."""
    return [link for link in links if category_of(link.tactic) == stage]


# Order of the categories. A category is open when the run has reached it: recon is always open, advance opens once the
# run has a foothold and has learned something, impact opens once the agent is elevated (advance is done).
ORDER = {'recon': 0, 'advance': 1, 'impact': 2}


def stage_open(category, stage):
    """True when a path of ``category`` may act while the run is in ``stage``."""
    return ORDER[category] <= ORDER[stage]


class StageProgress:
    """Run progress shared by the paths of one run (thread-safe). The router reads it; the paths write it.

    foothold / learned / priv_gained are set by note_success(), note_learned() and note_success() of a
    privilege-escalation step. ``running`` counts the paths that are still running and ``waiting`` the ones held back
    by a closed category, so a waiting path can tell that no path is left that could open its category (``stalled``).
    """

    def __init__(self):
        import threading
        self._lock = threading.Lock()
        self.foothold = False
        self.learned = False
        self.priv_gained = False
        self.running = 0
        self.waiting = 0

    def start(self):
        with self._lock:
            self.running += 1

    def finish(self):
        with self._lock:
            self.running -= 1

    def set_waiting(self, waiting):
        with self._lock:
            self.waiting += 1 if waiting else -1

    def stalled(self):
        """True when every running path is waiting: nothing can change the run's progress any more."""
        with self._lock:
            return self.running > 0 and self.waiting >= self.running

    def note_success(self, tactic):
        with self._lock:
            self.foothold = True
            if (tactic or '').strip().lower() == 'privilege-escalation':
                self.priv_gained = True

    def note_learned(self, learned):
        with self._lock:
            self.learned = self.learned or bool(learned)

    def stage(self, agent_elevated=False):
        """The run's stage now: route_stage over the shared progress."""
        with self._lock:
            return route_stage(self.foothold, self.learned, elevated=agent_elevated or self.priv_gained)[0]
