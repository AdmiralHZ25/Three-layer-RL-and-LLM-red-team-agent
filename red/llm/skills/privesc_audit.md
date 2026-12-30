id: privesc_audit
stages: stage2, advance
triggers: priv, elevate, admin, system, service, task, access_denied, token, uac
priority: 12
---
# Micro-Skill: Privilege & Access-Denied Recovery
- When the agent runs as non-Elevated (`elevated=False`) or after an `access_denied` error, do NOT select abilities marked `Elevated` or requiring admin rights.
- Prioritize read-only configuration/misconfiguration audit abilities first (service permissions, installer policies, scheduled tasks, token privileges) to confirm a viable path before active escalation.
- If one privilege vector fails twice, pivot to an unexplored technique class shown as `untested` in the Coverage Ledger.
- Verify that the chosen ability produces observable stdout/evidence so the state manager can confirm progress.
