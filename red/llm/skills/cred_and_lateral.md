id: cred_and_lateral
stages: stage2, advance
triggers: cred, password, hash, key, ssh, registry, lateral, smb, host, share
priority: 11
---
# Micro-Skill: Credential & Lateral Path Prioritization
- Match credential checks to current privilege: as a standard user, prefer user-scoped stores (Credential Manager, profile configs, SSH keys) over SYSTEM-only stores.
- Only select lateral/remote abilities when the Asset Graph contains an authorized target host inside `lab_hosts`; never pick an out-of-scope host.
- When `HexStrike` or an earlier step already produced verified credentials or hashes, pivot immediately toward validating access or advancing to Stage 3 rather than re-running discovery.
- Avoid repeating abilities whose family already returned zero credentials.
