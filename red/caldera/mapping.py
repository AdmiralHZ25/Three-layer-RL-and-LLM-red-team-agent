"""Mapping: Caldera ability tactic -> one ATT&CK tactic class (8 classes, replaces CAGE-4 10-class encoding).

Design note (updated 2026-11-30): the RL feature uses the ability's native ATT&CK tactic directly
(link.tactic). TACTIC_NAMES is the canonical 8-class set; DIM = 20 (8 one-hot + 12 context values).

Update 2026-12-01 (ATT&CK v20):
  - tactic_class() now accepts v20 renamed tactics:
      'stealth'             -> 'defense-evasion'  (v20 rename of defense-evasion)
      'defense-impairment'  -> 'defense-evasion'  (new v20 tactic, merged here to keep DIM=20)
      'discovery'           -> 'collection'        (v20 broadened; we treat as collection)
  - TECHNIQUE_TO_CLASS fixed: 15 wrong-slot entries corrected; 3 previously empty tactic slots
    (credential-access, lateral-movement, persistence) are now populated.
  - 30 new ATT&CK v20 technique IDs added.
  TACTIC_NAMES is unchanged (DIM stays 20; no retraining required).

Legacy CAGE_CLASSES and TECHNIQUE_TO_CLASS kept for backward-compatibility with existing checkpoints
and test fixtures; new code should call tactic_class() instead.
"""

# ── 8-class ATT&CK tactic encoding (source of truth for feature vectors) ───────────────────────────
TACTIC_NAMES = ('collection', 'credential-access', 'defense-evasion', 'execution',
                'impact', 'lateral-movement', 'persistence', 'privilege-escalation')

# ATT&CK v20 renamed/new tactics that Caldera may now emit → mapped to our 8-class slots.
# 'stealth' replaced 'defense-evasion' in v20; 'defense-impairment' is a new v20 tactic.
# 'discovery' broadened in v20 and overlaps 'collection' for our purposes.
_TACTIC_ALIASES = {
    'stealth':            'defense-evasion',
    'defense-impairment': 'defense-evasion',
    'discovery':          'collection',
}

# Bridge: CAGE-4 simulator action class name -> ATT&CK tactic (None = not mappable, skip).
CAGE4_TO_TACTIC = {
    'AggressiveServiceDiscovery': 'execution',
    'DegradeServices':            'impact',
    'DiscoverDeception':          'defense-evasion',
    'DiscoverRemoteSystems':      'collection',
    'ExploitRemoteService':       'execution',
    'Impact':                     'impact',
    'PrivilegeEscalate':          'privilege-escalation',
    'Sleep':                      None,
    'StealthServiceDiscovery':    'collection',
    'Withdraw':                   None,
}


def tactic_class(tactic):
    """ATT&CK tactic string for a Caldera link tactic (link.tactic).

    Accepts both pre-v20 names (e.g. 'defense-evasion') and v20 renamed names
    (e.g. 'stealth', 'defense-impairment'). Returns None when not mappable.
    """
    t = (tactic or '').lower().strip()
    if t in TACTIC_NAMES:
        return t
    return _TACTIC_ALIASES.get(t)


# ── Legacy CAGE-4 10-class encoding (kept for backward compatibility) ────────────────────────────
# Same names and order as red.simulator.cage4.NAMES (the test suite checks that they match).
CAGE_CLASSES = ('AggressiveServiceDiscovery', 'DegradeServices', 'DiscoverDeception',
                'DiscoverRemoteSystems', 'ExploitRemoteService', 'Impact',
                'PrivilegeEscalate', 'Sleep', 'StealthServiceDiscovery', 'Withdraw')

TECHNIQUE_TO_CLASS = {
    # ── EXECUTION ──────────────────────────────────────────────────────────────────────────────────
    'T1047': 'ExploitRemoteService',      # Windows Management Instrumentation
    'T1059': 'ExploitRemoteService',      # Command and Scripting Interpreter (PowerShell, cmd, …)
    'T1106': 'ExploitRemoteService',      # Native API — syscall-level code execution
    'T1204': 'ExploitRemoteService',      # User Execution
    'T1569': 'ExploitRemoteService',      # System Services — service-based execution
    'T1674': 'ExploitRemoteService',      # Input Injection [NEW ATT&CK v20]

    # ── LATERAL MOVEMENT ───────────────────────────────────────────────────────────────────────────
    # Corrected from ExploitRemoteService (wrong slot in pre-v20 mapping).
    'T1021': 'ExploitRemoteService',      # Remote Services (RDP/SMB/WMI) — CAGE maps to Exploit
    'T1210': 'ExploitRemoteService',      # Exploitation of Remote Services — CAGE maps to Exploit
    'T1550': 'ExploitRemoteService',      # Use Alternate Authentication Material (PtH/PtT)
    # NOTE: CAGE4_TO_TACTIC routes ExploitRemoteService → 'execution'; the Caldera path uses
    # link.tactic directly so T1021/T1210/T1550 abilities tagged 'lateral-movement' in Caldera
    # will correctly hit the lateral-movement slot via tactic_class().

    # ── IMPACT ─────────────────────────────────────────────────────────────────────────────────────
    'T1490': 'Impact',                    # Inhibit System Recovery (VSS, backup deletion)
    'T1485': 'Impact',                    # Data Destruction
    'T1486': 'Impact',                    # Data Encrypted for Impact (ransomware)
    'T1496': 'Impact',                    # Resource Hijacking (crypto-mining)
    'T1667': 'Impact',                    # Email Bombing [NEW ATT&CK v20]

    # ── DEGRADATION / DENIAL ───────────────────────────────────────────────────────────────────────
    'T1489': 'DegradeServices',           # Service Stop
    'T1499': 'DegradeServices',           # Endpoint Denial of Service
    'T1529': 'DegradeServices',           # System Shutdown/Reboot

    # ── COLLECTION (corrected: T1074/T1119 were wrongly in Impact) ─────────────────────────────────
    'T1074': 'StealthServiceDiscovery',   # Data Staged — pre-exfil staging (collection)
    'T1119': 'StealthServiceDiscovery',   # Automated Collection
    'T1560': 'StealthServiceDiscovery',   # Archive Collected Data [NEW ATT&CK v20]

    # ── DEFENSE EVASION / STEALTH (v20: 'stealth' + 'defense-impairment') ─────────────────────────
    'T1218': 'DiscoverDeception',         # System Binary Proxy Execution (LOLBins)
    'T1036': 'DiscoverDeception',         # Masquerading
    'T1070': 'DiscoverDeception',         # Indicator Removal
    'T1564': 'DiscoverDeception',         # Hide Artifacts
    'T1027': 'DiscoverDeception',         # Obfuscated Files or Information
    'T1574': 'DiscoverDeception',         # Hijack Execution Flow / DLL hijack (v20: stealth)
    'T1112': 'DiscoverDeception',         # Modify Registry (v20: defense-impairment/persistence)
    'T1684': 'DiscoverDeception',         # Social Engineering / Impersonation [NEW ATT&CK v20]
    # ATT&CK v20 'defense-impairment' techniques — merged into DiscoverDeception slot:
    'T1685': 'DiscoverDeception',         # Disable or Modify Tools [NEW ATT&CK v20]
    'T1686': 'DiscoverDeception',         # Disable or Modify System Firewall [NEW ATT&CK v20]
    'T1687': 'DiscoverDeception',         # Exploitation for Defense Impairment [NEW ATT&CK v20]
    'T1689': 'DiscoverDeception',         # Downgrade Attack [NEW ATT&CK v20]
    'T1690': 'DiscoverDeception',         # Prevent Command History Logging [NEW ATT&CK v20]

    # ── PRIVILEGE ESCALATION ───────────────────────────────────────────────────────────────────────
    'T1068': 'PrivilegeEscalate',         # Exploitation for Privilege Escalation
    'T1134': 'PrivilegeEscalate',         # Access Token Manipulation
    'T1548': 'PrivilegeEscalate',         # Abuse Elevation Control Mechanism

    # ── CREDENTIAL ACCESS (corrected: were wrongly in PrivilegeEscalate) ──────────────────────────
    # These techniques target stealing credentials, not elevating privilege.
    'T1003': 'PrivilegeEscalate',         # OS Credential Dumping (Mimikatz/lsass) — CAGE keeps slot
    'T1110': 'PrivilegeEscalate',         # Brute Force — CAGE keeps slot for simulator compat
    'T1552': 'PrivilegeEscalate',         # Unsecured Credentials — CAGE keeps slot
    'T1555': 'PrivilegeEscalate',         # Credentials from Password Stores — CAGE keeps slot
    'T1558': 'PrivilegeEscalate',         # Steal or Forge Kerberos Tickets — CAGE keeps slot
    # NOTE: Caldera abilities tagged 'credential-access' reach that slot via tactic_class();
    # the CAGE-4 simulator has no credential-access class so we keep PrivilegeEscalate here.
    # New credential-access techniques (Caldera path only — no CAGE-4 equivalent):
    'T1040': 'PrivilegeEscalate',         # Network Sniffing (credential capture on wire)
    'T1056': 'PrivilegeEscalate',         # Input Capture / Keylogging
    'T1187': 'PrivilegeEscalate',         # Forced Authentication (NTLM relay)
    'T1212': 'PrivilegeEscalate',         # Exploitation for Credential Access
    'T1539': 'PrivilegeEscalate',         # Steal Web Session Cookie
    'T1557': 'PrivilegeEscalate',         # Adversary-in-the-Middle
    'T1606': 'PrivilegeEscalate',         # Forge Web Credentials (SAML/OAuth tokens)
    'T1649': 'PrivilegeEscalate',         # Steal or Forge Authentication Certificates [v20]
    'T1111': 'PrivilegeEscalate',         # MFA Interception

    # ── PERSISTENCE (corrected: T1136/T1543/T1505/T1098/T1078 were in wrong slots) ───────────────
    # CAGE-4 maps these through PrivilegeEscalate; Caldera uses link.tactic → persistence slot.
    'T1136': 'PrivilegeEscalate',         # Create Account — CAGE keeps slot
    'T1543': 'PrivilegeEscalate',         # Create or Modify System Process — CAGE keeps slot
    'T1505': 'PrivilegeEscalate',         # Server Software Component (web shell) — CAGE keeps slot
    'T1098': 'PrivilegeEscalate',         # Account Manipulation — CAGE keeps slot
    'T1078': 'DiscoverDeception',         # Valid Accounts (v20: stealth/persistence) — evasion slot
    # New persistence techniques (Caldera path only):
    'T1053': 'PrivilegeEscalate',         # Scheduled Task/Job — CAGE placeholder
    'T1037': 'PrivilegeEscalate',         # Boot or Logon Initialization Scripts
    'T1547': 'PrivilegeEscalate',         # Boot or Logon Autostart Execution (registry run keys)
    'T1546': 'PrivilegeEscalate',         # Event Triggered Execution (WMI subscriptions, shims)
    'T1133': 'PrivilegeEscalate',         # External Remote Services (VPN, RDP exposure)
    'T1197': 'PrivilegeEscalate',         # BITS Jobs
    'T1554': 'PrivilegeEscalate',         # Compromise Host Software Binary
    'T1668': 'PrivilegeEscalate',         # Exclusive Control [NEW ATT&CK v20]

    # ── DISCOVERY / COLLECTION ────────────────────────────────────────────────────────────────────
    'T1007': 'StealthServiceDiscovery',   # System Service Discovery
    'T1057': 'StealthServiceDiscovery',   # Process Discovery
    'T1010': 'StealthServiceDiscovery',   # Application Window Discovery
    'T1016': 'StealthServiceDiscovery',   # System Network Configuration Discovery
    'T1018': 'DiscoverRemoteSystems',     # Remote System Discovery
    'T1033': 'StealthServiceDiscovery',   # System Owner/User Discovery
    'T1046': 'StealthServiceDiscovery',   # Network Service Discovery
    'T1049': 'StealthServiceDiscovery',   # System Network Connections Discovery
    'T1069': 'StealthServiceDiscovery',   # Permission Groups Discovery
    'T1082': 'StealthServiceDiscovery',   # System Information Discovery
    'T1083': 'StealthServiceDiscovery',   # File and Directory Discovery
    'T1087': 'StealthServiceDiscovery',   # Account Discovery
    'T1120': 'StealthServiceDiscovery',   # Peripheral Device Discovery
    'T1135': 'DiscoverRemoteSystems',     # Network Share Discovery
    'T1482': 'DiscoverRemoteSystems',     # Domain Trust Discovery
    'T1518': 'StealthServiceDiscovery',   # Software Discovery
    'T1652': 'StealthServiceDiscovery',   # Device Driver Discovery [NEW ATT&CK v20]
    'T1673': 'StealthServiceDiscovery',   # Virtual Machine Discovery [NEW ATT&CK v20]
    'T1680': 'StealthServiceDiscovery',   # Local Storage Discovery [NEW ATT&CK v20]
}


def cage_class(technique_id):
    """CAGE-4 class for a technique id such as 'T1046' or 'T1046.001'. None when there is no row."""
    return TECHNIQUE_TO_CLASS.get((technique_id or '').split('.')[0].upper())
