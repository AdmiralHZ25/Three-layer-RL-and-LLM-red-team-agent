id: error_recovery
stages: stage1, stage2, stage3, recon, advance, impact
triggers: av_blocked, blocked_by_av, timeout, failed, error, not recognized
priority: 15
---
# Micro-Skill: Environment-Shift & Error Recovery
- If `av_blocked=True`, immediately abandon noisy script/download families and select low-risk native inspection or alternative ATT&CK techniques not yet blocked.
- If a prior step hit `timeout` (status 124), avoid broad recursive scans across the entire drive and pick bounded, scoped alternatives.
- Check the `hist=Xok/Yfail` hint on each candidate: strongly prefer untested or historically reliable abilities over candidates with repeated failures.
- Never repeat an ability already listed in the failed attempts block for this step.
