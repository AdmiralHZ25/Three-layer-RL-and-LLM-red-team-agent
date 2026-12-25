"""Lightweight zero-dependency Web Studio UI for RED_AGENT (Orchestration + Trace views)."""
from .studio import create_studio_server, discover_runs, load_run_detail

__all__ = ['create_studio_server', 'discover_runs', 'load_run_detail']
