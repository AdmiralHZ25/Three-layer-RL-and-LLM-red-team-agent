id: lab_impact_verify
stages: stage3, impact
triggers: impact, proof, verify, marker, exfil, data, objective, service
priority: 12
---
# Micro-Skill: Verifiable Lab Impact & Evidence Discipline
- Select lab-safe impact or proof abilities whose output directly demonstrates the stated mission objective with concrete, quoteable stdout text.
- Never pick abilities that disrupt agent connectivity (shutdown, reboot, logoff, network disconnect) or violate fail-closed safety rules.
- If a candidate runs silently (empty stdout), prefer an alternative that prints explicit verification output so the anti-hallucination verifier can bind real evidence.
- Align the final step directly with any required objective keywords and the highest privilege/access already established in the Asset Graph.
