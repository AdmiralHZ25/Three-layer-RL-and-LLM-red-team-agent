"""MCP (Model Context Protocol) hub for multi-agent coordination.

MCP is Anthropic's open standard so LLMs can call tools natively via JSON-RPC
instead of parsing text.  Each tool is decorated with @mcp.tool(); the LLM calls
them directly by name without manual prompt→text→regex parsing.

Two layers:
  1. SharedMemoryHub — always available, in-process, thread-safe.  All parallel
     path agents share one hub instance so they can pool discovered facts (hosts,
     credentials, services) instead of discovering the same thing twice.

  2. FastMCP server (optional, requires: pip install fastmcp) — exposes the hub as
     a proper MCP HTTP server on localhost:8765 so an external LLM or Caldera plugin
     can call the tools natively.  When fastmcp is absent the hub still works
     in-process; only the HTTP endpoint is unavailable.

Usage — in-process (no HTTP, works always):
    hub = SharedMemoryHub()
    hub.write('credential', 'admin:secret', path_id=0)
    hub.write('host', '10.0.0.5', path_id=1)
    facts = hub.read_all()          # [{'kind': 'credential', 'value': '...', 'path_id': 0}, ...]
    hub.set_stop(winner_path_id=0)
    if hub.is_stopped(): ...

Usage — MCP HTTP server (requires fastmcp):
    from red.caldera.mcp_server import SharedMemoryHub, serve_mcp
    hub = SharedMemoryHub()
    serve_mcp(hub)                  # starts background thread on port 8765
    # LLM can now call tools via MCP JSON-RPC at http://127.0.0.1:8765
"""
import threading

try:
    from fastmcp import FastMCP as _FastMCP
    _HAS_FASTMCP = True
except ImportError:
    _HAS_FASTMCP = False


# ── Tactic-domain partition for 3-path parallel runs ────────────────────────
# Match the _STAGE_TACTICS in red/agents/stage_router.py so path domains line up
# with the RL specialists that are trained on the same stage.
TACTIC_DOMAINS: dict[str, frozenset[str]] = {
    'recon':  frozenset({'collection', 'defense-evasion', 'execution', 'command-and-control', 'initial-access'}),
    'pivot':  frozenset({'lateral-movement', 'persistence', 'execution', 'credential-access'}),
    'impact': frozenset({'impact', 'privilege-escalation', 'credential-access', 'exfiltration'}),
}

# Default 3-path assignment (Recon / Pivot / Impact):
DEFAULT_ASSIGNMENTS: list[frozenset[str]] = [
    TACTIC_DOMAINS['recon'],
    TACTIC_DOMAINS['pivot'],
    TACTIC_DOMAINS['impact'],
]


class SharedMemoryHub:
    """Thread-safe shared facts pool for parallel path agents.

    When a path discovers a fact (hostname, credential, open service) it calls write().
    Every other path calls read_all() so they can build on each other's discoveries
    instead of duplicating enumeration work.  This is the in-process equivalent of
    the shared SQLite memory in the MCP C2 paper (arxiv 2511.15998).

    The stop signal mirrors the stop_file used by run_multi_agentic: when any path
    reaches the objective it calls set_stop(); others check is_stopped() at each step.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._facts: list[dict] = []
        self._stop = False
        self._winner: int | None = None

    # ── fact pool ────────────────────────────────────────────────────────────

    def write(self, kind: str, value: str, path_id: int = -1) -> dict:
        """Record a fact found by path_id.  Silently deduplicates by (kind, value)."""
        with self._lock:
            if not any(f['kind'] == kind and f['value'] == value for f in self._facts):
                self._facts.append({'kind': kind, 'value': value, 'path_id': path_id})
                return {'added': True, 'total': len(self._facts)}
            return {'added': False, 'total': len(self._facts)}

    def read_all(self) -> list[dict]:
        """Snapshot of every fact discovered by all paths."""
        with self._lock:
            return list(self._facts)

    # ── stop signal ──────────────────────────────────────────────────────────

    def set_stop(self, winner_path_id: int) -> dict:
        """Signal that winner_path_id reached the objective.  Idempotent."""
        with self._lock:
            if not self._stop:
                self._stop = True
                self._winner = winner_path_id
            return {'stop': self._stop, 'winner': self._winner}

    def is_stopped(self) -> bool:
        with self._lock:
            return self._stop

    def status(self) -> dict:
        with self._lock:
            return {'stop': self._stop, 'winner': self._winner,
                    'facts_count': len(self._facts)}


# ── FastMCP server (optional) ────────────────────────────────────────────────

def _build_mcp_server(hub: SharedMemoryHub):
    """Wrap the hub as a FastMCP server.

    The LLM calls these tools natively via the MCP JSON-RPC protocol.
    Requires: pip install fastmcp
    """
    if not _HAS_FASTMCP:
        raise ImportError('fastmcp is required: pip install fastmcp')

    mcp = _FastMCP('RED_AGENT Hub')

    @mcp.tool()
    def shared_memory_write(kind: str, value: str, path_id: int = -1) -> dict:
        """Record a fact (hostname, credential, service) discovered during the attack.
        Call after every successful step to share intelligence with parallel paths."""
        return hub.write(kind, value, path_id)

    @mcp.tool()
    def shared_memory_read() -> list[dict]:
        """Read all facts discovered by all parallel paths.
        Returns list of {kind, value, path_id} dicts."""
        return hub.read_all()

    @mcp.tool()
    def set_stop_signal(winner_path_id: int) -> dict:
        """Signal that this path has reached the objective.  Other paths will stop."""
        return hub.set_stop(winner_path_id)

    @mcp.tool()
    def get_stop_signal() -> dict:
        """Check whether the run is done (another path reached the objective)."""
        return hub.status()

    @mcp.tool()
    def list_tactic_domains() -> dict:
        """Return the tactic-domain partition used by the 3-path parallel mode.
        Path 0 = Recon, Path 1 = Pivot, Path 2 = Impact."""
        return {name: sorted(tactics) for name, tactics in TACTIC_DOMAINS.items()}

    return mcp


def _free_port(port: int) -> None:
    """Kill any process listening on port so a new server can bind it."""
    import subprocess
    try:
        subprocess.run(['fuser', '-k', f'{port}/tcp'], capture_output=True, timeout=3)
    except Exception:
        pass


def serve_mcp(hub: SharedMemoryHub, host: str = '127.0.0.1', port: int = 8765) -> threading.Thread:
    """Start the FastMCP server in a background daemon thread.

    The LLM can call hub tools at http://host:port using the MCP JSON-RPC protocol.
    Returns immediately; the thread stops when the main process exits.

    Requires: pip install fastmcp
    """
    import asyncio
    import time

    _free_port(port)
    time.sleep(0.3)  # let the kernel reclaim the port before binding

    mcp = _build_mcp_server(hub)

    def _run():
        try:
            asyncio.run(mcp.run_http_async(host=host, port=port, show_banner=False))
        except OSError as exc:
            import sys
            print(f'[mcp-hub] WARNING: could not bind port {port}: {exc}', file=sys.stderr)

    t = threading.Thread(target=_run, daemon=True, name='mcp-hub-server')
    t.start()
    return t
