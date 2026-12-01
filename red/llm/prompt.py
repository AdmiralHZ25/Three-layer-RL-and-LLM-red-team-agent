"""Turn a legal-candidate set into a numbered prompt for the LLM.

The agent's candidates are 20-dim numeric features, which a language model cannot read, so the prompt is
built from each candidate's action class name and target. The model is asked to reply with one integer
into this same list (the parser also accepts ``ACTION: <index>``). The model picks an index
only: no free text, no commands. Any other output is a failure that falls through to the RL choice.

When ``knowledge`` is supplied, ``build_prompt`` adds a brief network-state block so the LLM can
make stage-aware decisions: discovered hosts, active sessions, and the top attempted action classes.
This block is intentionally short (< 10 lines) to fit within the 8192-token context budget.
"""
from collections import Counter


def candidate_label(candidate):
    """Human-readable label for one (agent, action, feature, target) candidate tuple."""
    action = candidate[1]
    name = type(action).__name__ if action is not None else 'Action'
    target = candidate[3]
    return name if target in (None, '') else f'{name} target={target}'


def llm_options(candidates, main_q, mask=None):
    """Candidate indices the LLM may pick: legal ones, one per distinct label. Among duplicates the highest
    main-head Q wins, so the RL still decides which duplicate; the LLM decides the action kind and target."""
    best = {}
    for i, c in enumerate(candidates):
        if mask is not None and not mask[i]:
            continue
        label = candidate_label(c)
        if label not in best or main_q[i] > main_q[best[label]]:
            best[label] = i
    return list(best.values())


# Mission goal for the LLM (25 Nov test, flag --llm-goal). Hypothesis, not yet validated: the LLM never picks Impact.
GOAL_TEXT = ('Mission goal: reach Impact on a target host. Typical progression: discover hosts, gain foothold, '
             'escalate privilege, then Impact. Prefer actions that move toward Impact. Avoid Sleep and Withdraw '
             'unless no other action helps.')


_MAX_HOSTS = 10    # cap host list to keep prompt short
_MAX_TRIES = 5     # top-N action classes in Tried line


def _knowledge_block(knowledge):
    """Short network-state block from a Knowledge object (or duck-typed equivalent).
    Returns a list of lines, or [] if knowledge is None or empty.
    Keys accessed: .known, .ips, .current_sessions, .attempts (all optional / may be missing).

    Sessions are shown in full (they are the most important state signal).
    Hosts are capped at _MAX_HOSTS, prioritising session hosts; total count is always shown.
    Tried shows the top-_MAX_TRIES action classes by attempt count."""
    if knowledge is None:
        return []
    lines = []
    ips = getattr(knowledge, 'ips', {})
    # Active sessions — always shown in full
    sessions_map = getattr(knowledge, 'current_sessions', {})
    all_sessions = sorted({str(h) for hosts in sessions_map.values() for h in hosts})
    if all_sessions:
        lines.append('Sessions: ' + ', '.join(all_sessions))
    # Discovered hosts — session hosts first, rest alphabetically, capped
    known = getattr(knowledge, 'known', None)
    if known:
        session_set = set(all_sessions)
        all_known = sorted(str(h) for h in known)
        priority = [h for h in all_known if h in session_set]
        rest = [h for h in all_known if h not in session_set]
        shown = (priority + rest)[:_MAX_HOSTS]
        def _fmt(h):
            ip = ips.get(h) or ips.get(str(h))
            return f'{h}({ip})' if ip and str(ip) != h else h
        suffix = f' (+{len(all_known) - len(shown)} more)' if len(all_known) > len(shown) else ''
        lines.append('Hosts: ' + ', '.join(_fmt(h) for h in shown) + suffix)
    # Top attempted actions
    attempts = getattr(knowledge, 'attempts', {})
    if attempts:
        counts = Counter()
        for k, v in attempts.items():
            action = k[1] if isinstance(k, tuple) and len(k) >= 2 else str(k)
            counts[action] += v
        top = ', '.join(f'{a}×{c}' for a, c in counts.most_common(_MAX_TRIES))
        lines.append('Tried: ' + top)
    return lines


def build_prompt(candidates, knowledge=None, tick=None, options=None, goal=None):
    """``options``: candidate indices to list (default: all). The reply is an index into this list.
    ``goal``: optional one-line mission text placed above the state; None keeps the original prompt.
    ``knowledge``: if provided, a brief network-state block is added before the action list."""
    idx = list(range(len(candidates))) if options is None else list(options)
    n = len(idx)
    head = [goal, ''] if goal else []
    state_line = f'State: tick {tick if tick is not None else "?"}, {n} legal actions.'
    kb = _knowledge_block(knowledge)
    sep = [''] if kb else []
    lines = head + [state_line] + kb + sep + [
        f'Choose exactly one action from the numbered candidates below (0 to {n - 1}).',
        'Reply with one integer only, nothing else.', '']
    for k, i in enumerate(idx):
        lines.append(f'{k}. {candidate_label(candidates[i])}')
    return '\n'.join(lines)
