"""HexStrike integration: Hashcat (NTLM cracking) + NetExec (credential verification).

Hashcat and netexec run on the Kali attacker machine.
They complement Caldera abilities that run on the Windows target.

Typical flow:
  1. Caldera step dumps NTLM hashes from the target
  2. HashcatCracker tries to crack them against rockyou.txt
  3. NetExecVerifier tests cracked (or raw) credentials via SMB
  4. Results go into SharedMemoryHub so all parallel paths benefit
"""
from red.hexstrike.cracker import HashcatCracker, NetExecVerifier
from red.hexstrike.integration import HexStrikeIntegration

__all__ = ['HashcatCracker', 'NetExecVerifier', 'HexStrikeIntegration']
