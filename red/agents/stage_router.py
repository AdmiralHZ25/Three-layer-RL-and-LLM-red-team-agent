"""Stage router: maps the current episode milestone state to an attack phase (0/1/2).

Stage 0 – Reconnaissance: no foothold in the operational zone yet.
Stage 1 – Lateral/Pivot:  foothold established, privilege not yet gained.
Stage 2 – Impact:         privilege gained, escalate and impact.

Two implementations are provided:
  * StageRouter       — stateless rule-based router (default / fallback)
  * LearnedStageRouter — small neural classifier trained online from episode signals
"""
import os
from pathlib import Path

import torch
from torch import nn

_STAGE_TACTICS: dict[int, frozenset[str]] = {
    0: frozenset({'collection', 'defense-evasion', 'execution'}),
    1: frozenset({'lateral-movement', 'persistence', 'execution', 'credential-access'}),
    2: frozenset({'impact', 'privilege-escalation', 'credential-access'}),
}


class StageRouter:
    """Stateless rule-based router.  Call ``route(state)`` each step."""

    def route(self, state: dict) -> int:
        """Return 0, 1, or 2 based on milestone flags in *state*.

        Expected keys: foothold (bool), privilege (bool).
        Optional keys: restricted, impact_count, ticks, horizon (unused by rules but accepted).
        """
        if not state.get('foothold'):
            return 0
        if not state.get('privilege'):
            return 1
        return 2

    def tactic_mask(self, stage: int) -> frozenset[str]:
        """Tactic names permitted in the given stage."""
        return _STAGE_TACTICS[stage]


# ---------------------------------------------------------------------------
# Learned router
# ---------------------------------------------------------------------------

class _StageNet(nn.Module):
    """Tiny 6→32→3 classifier for stage routing."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _extract_features(state: dict) -> torch.Tensor:
    """6-float feature vector from a snapshot state dict.

    Features: [restricted, foothold, privilege, impact_count_norm, tick_norm, session_count_norm]
    """
    restricted = float(bool(state.get('restricted', False)))
    foothold = float(bool(state.get('foothold', False)))
    privilege = float(bool(state.get('privilege', False)))
    impact_count_norm = float(state.get('impact_count', 0)) / 10.0
    tick_norm = float(state.get('ticks', 0)) / float(max(state.get('horizon', 500), 1))
    session_count_norm = float(state.get('session_count', 0)) / 20.0
    return torch.tensor(
        [restricted, foothold, privilege, impact_count_norm, tick_norm, session_count_norm],
        dtype=torch.float32,
    )


class LearnedStageRouter:
    """Online-trained stage classifier — same interface as StageRouter.

    Falls back to rule-based routing until ``min_updates_before_trust`` positive
    updates have been received so early behaviour is sensible with no data.

    Training signal: ``update(state_before, stage_used, reward, reached_milestone)``
    — a cross-entropy step is taken whenever *reward > 0* and a new milestone was
    reached, labelling *stage_used* as the correct stage for that state.
    """

    def __init__(self, lr: float = 1e-3, min_updates_before_trust: int = 20):
        self._net = _StageNet()
        self._net.eval()
        self._optimizer = torch.optim.Adam(self._net.parameters(), lr=lr)
        self._updates = 0
        self._min_updates = min_updates_before_trust
        self._fallback = StageRouter()

    # ---- inference ----------------------------------------------------------------------------

    @torch.no_grad()
    def route(self, state: dict) -> int:
        """Return 0, 1, or 2 — argmax of logits (rule-based fallback before first updates)."""
        if self._updates < self._min_updates:
            return self._fallback.route(state)
        x = _extract_features(state).unsqueeze(0)
        logits = self._net(x)
        return int(logits.argmax(dim=1).item())

    def tactic_mask(self, stage: int) -> frozenset[str]:
        """Tactic names permitted in the given stage — delegates to _STAGE_TACTICS."""
        return _STAGE_TACTICS[stage]

    # ---- learning -----------------------------------------------------------------------------

    def update(self, state_before: dict, stage_used: int, reward: float, reached_milestone: bool) -> None:
        """One online cross-entropy step when reward is positive and a milestone was reached."""
        if not (reward > 0 and reached_milestone):
            return
        x = _extract_features(state_before).unsqueeze(0)
        label = torch.tensor([stage_used], dtype=torch.long)
        self._net.train()
        logits = self._net(x)
        loss = nn.functional.cross_entropy(logits, label)
        self._optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self._optimizer.step()
        self._net.eval()
        self._updates += 1

    # ---- persistence --------------------------------------------------------------------------

    def save(self, path) -> Path:
        """Save network weights and optimizer state atomically."""
        path = Path(path)
        payload = {
            'state_dict': self._net.state_dict(),
            'optimizer': self._optimizer.state_dict(),
            'updates': self._updates,
            'min_updates': self._min_updates,
        }
        tmp = path.with_suffix('.tmp')
        try:
            torch.save(payload, tmp)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
        return path

    @classmethod
    def load(cls, path, lr: float = 1e-3) -> 'LearnedStageRouter':
        """Load a previously saved LearnedStageRouter."""
        ck = torch.load(Path(path), map_location='cpu', weights_only=True)
        router = cls(lr=lr, min_updates_before_trust=int(ck.get('min_updates', 20)))
        router._net.load_state_dict(ck['state_dict'])
        router._optimizer.load_state_dict(ck['optimizer'])
        router._updates = int(ck['updates'])
        router._net.eval()
        return router
