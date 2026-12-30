id: recon_triage
stages: stage1, recon
triggers: recon, discover, triage, host, network, port, service, share, user
priority: 10
---
# Micro-Skill: High-Signal Windows Discovery Triage
- Prefer bundled triage or audit abilities over single-command checks (avoid spending a full step on bare `whoami` or `hostname` when a snapshot bundle is offered).
- Prioritize abilities that fill missing Asset Graph attributes: host identity, IPv4/neighbors, listening ports, user integrity level, and security posture.
- If a discovery ability already succeeded or returned zero results in the Coverage Ledger, move to an unexplored vector instead of repeating the same family.
- Prefer PowerShell (`psh`) executors over `cmd` when both are offered, as `cmd` has higher timeout rates on lab Windows VMs.
