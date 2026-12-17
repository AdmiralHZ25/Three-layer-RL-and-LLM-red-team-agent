"""Hashcat (NTLM mode 1000) and NetExec SMB wrappers.

Both tools run as subprocesses on the Kali attacker machine.
Calls are synchronous; wrap in a thread from integration.py for async use.
"""
import gzip
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

# ── wordlist ──────────────────────────────────────────────────────────────────

_ROCKYOU_GZ   = Path('/usr/share/wordlists/rockyou.txt.gz')
_ROCKYOU_CACHE = Path.home() / '.cache' / 'red_agent' / 'rockyou.txt'


def _ensure_wordlist() -> Optional[Path]:
    """Return path to rockyou.txt, decompressing from .gz on first use."""
    if _ROCKYOU_CACHE.exists():
        return _ROCKYOU_CACHE
    if not _ROCKYOU_GZ.exists():
        return None
    _ROCKYOU_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(_ROCKYOU_GZ, 'rb') as f_in, open(_ROCKYOU_CACHE, 'wb') as f_out:
        shutil.copyfileobj(f_in, f_out)
    return _ROCKYOU_CACHE


# ── Hashcat ───────────────────────────────────────────────────────────────────

class HashcatCracker:
    """Crack NTLM (NT) hashes with hashcat mode 1000.

    Usage:
        result = HashcatCracker.crack_ntlm('31d6cfe0d16ae931b73c59d7e0c089c0')
        # returns 'password' or None
    """

    # Hashcat potfile persisted between calls so already-cracked hashes are instant.
    _POTFILE = Path.home() / '.cache' / 'red_agent' / 'hashcat.potfile'

    @classmethod
    def crack_ntlm(cls, nt_hash: str, wordlist: Optional[Path] = None,
                   timeout: int = 300) -> Optional[str]:
        """Crack one NTLM NT hash. Returns plaintext password or None."""
        nt_hash = nt_hash.strip().lower()
        if not re.fullmatch(r'[0-9a-f]{32}', nt_hash):
            return None

        # Check potfile first (instant if previously cracked).
        cls._POTFILE.parent.mkdir(parents=True, exist_ok=True)
        cached = cls._check_potfile(nt_hash)
        if cached is not None:
            return cached

        wl = wordlist or _ensure_wordlist()
        if wl is None:
            return None

        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as hf:
            hf.write(nt_hash + '\n')
            hash_file = Path(hf.name)

        try:
            cmd = [
                'hashcat', '-m', '1000', '-a', '0',
                '--quiet', '--status-timer', '10',
                '--potfile-path', str(cls._POTFILE),
                str(hash_file), str(wl),
            ]
            subprocess.run(cmd, capture_output=True, timeout=timeout)
            return cls._check_potfile(nt_hash)
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return None
        finally:
            hash_file.unlink(missing_ok=True)

    @classmethod
    def _check_potfile(cls, nt_hash: str) -> Optional[str]:
        """Return plaintext if the hash is already in hashcat's potfile."""
        if not cls._POTFILE.exists():
            return None
        prefix = nt_hash.lower() + ':'
        for line in cls._POTFILE.read_text(errors='ignore').splitlines():
            if line.lower().startswith(prefix):
                return line[len(prefix):]
        return None


# ── NetExec ───────────────────────────────────────────────────────────────────

class NetExecVerifier:
    """Verify credentials against SMB using netexec.

    Usage:
        ok = NetExecVerifier.verify_smb('10.0.0.5', 'Administrator', password='Password1')
        ok = NetExecVerifier.verify_smb('10.0.0.5', 'Administrator', nt_hash='aad3...')
    """

    @staticmethod
    def verify_smb(host: str, username: str, password: Optional[str] = None,
                   nt_hash: Optional[str] = None, timeout: int = 30) -> bool:
        """Return True when the credential authenticates via SMB."""
        if not password and not nt_hash:
            return False
        cmd = ['netexec', 'smb', host, '-u', username]
        if nt_hash:
            cmd += ['-H', nt_hash]
        else:
            cmd += ['-p', password]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            combined = r.stdout + r.stderr
            # netexec marks success with [+] and failure with [-] or (Pwn3d!)
            return '[+]' in combined or 'Pwn3d!' in combined
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False

    @staticmethod
    def enum_shares(host: str, username: str, password: Optional[str] = None,
                    nt_hash: Optional[str] = None, timeout: int = 30) -> list[str]:
        """Return list of share names accessible with this credential."""
        cmd = ['netexec', 'smb', host, '-u', username, '--shares']
        if nt_hash:
            cmd += ['-H', nt_hash]
        elif password:
            cmd += ['-p', password]
        else:
            return []
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            # NetExec --shares prints "<ShareName>  <READ|WRITE|READ,WRITE>  <Remark>".
            shares = re.findall(r'(\S+)\s+(?:READ|WRITE)(?:,(?:READ|WRITE))?\b', r.stdout)
            return shares
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return []
