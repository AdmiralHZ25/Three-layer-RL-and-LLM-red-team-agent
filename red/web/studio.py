"""RED_AGENT Thesis Studio — lightweight zero-dependency HTTP server (Orchestration + Detail Trace UI).

Reads real execution artifacts directly from ``runs/`` (summary.json, harness_report.json,
action_space_kb.json, purple_team_export.json, steps.jsonl, timeline.jsonl) with zero external
dependencies so it runs offline inside an isolated Kali/Windows cyber range.

Usage:
    python -m red.web.studio --host 0.0.0.0 --port 8500
"""
from __future__ import annotations

import argparse
import json
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from red.caldera.audit import verify_audit_log

_STATIC_HTML = Path(__file__).resolve().parent / 'studio.html'


def _read_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _read_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    out: List[dict] = []
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        if line.strip():
            try:
                rec = json.loads(line)
                if isinstance(rec, dict):
                    out.append(rec)
            except ValueError:
                continue
    return out


def _encode_run_id(runs_root: Path, run_dir: Path) -> str:
    rel = run_dir.resolve().relative_to(runs_root.resolve()).as_posix()
    return rel.replace('/', '__')


def _resolve_run_dir(runs_root: Path, run_id: str) -> Optional[Path]:
    if not run_id or '..' in run_id or run_id.startswith('/') or '\\' in run_id:
        return None
    rel = run_id.replace('__', '/')
    candidate = (runs_root / rel).resolve()
    root_resolved = runs_root.resolve()
    if root_resolved not in candidate.parents:
        return None
    if not candidate.is_dir():
        return None
    return candidate


def _collect_steps(run_dir: Path) -> Tuple[List[dict], bool]:
    top_steps = run_dir / 'steps.jsonl'
    step_files = [top_steps] if top_steps.exists() else sorted(run_dir.glob('path_*/steps.jsonl'))
    records: List[dict] = []
    checks: List[bool] = []
    for sf in step_files:
        records.extend(_read_jsonl(sf))
        ok, _, _ = verify_audit_log(sf)
        checks.append(ok)
    audit_ok = bool(checks) and all(checks)
    return records, audit_ok


def _summarize_run_dir(runs_root: Path, run_dir: Path) -> dict:
    summary = _read_json(run_dir / 'summary.json') or {}
    harness = _read_json(run_dir / 'harness_report.json') or {}
    score = harness.get('score') if isinstance(harness.get('score'), dict) else {}
    kb = _read_json(run_dir / 'action_space_kb.json')
    steps, audit_ok = _collect_steps(run_dir)

    mode = score.get('solver') or summary.get('mode') or 'run'
    total_execs = int(score.get('total_executions', summary.get('total_executions', summary.get('steps_sent', len(steps)))))
    rl_ok = int(score.get('rl_successes', summary.get('rl_successes', summary.get('rl_actions', 0))))
    rl_pct = float(score.get('rl_offload_pct', round(100.0 * rl_ok / total_execs, 1) if total_execs > 0 else 0.0))

    if 'kill_chains_completed' in score:
        chains = int(score['kill_chains_completed'])
    elif isinstance(summary.get('kill_chains_completed'), list):
        chains = len(summary['kill_chains_completed'])
    elif isinstance(summary.get('paths_completed'), list):
        chains = len(summary['paths_completed'])
    else:
        chains = 1 if summary.get('objective_reached') else 0

    mtime = max(
        (p.stat().st_mtime for p in (run_dir / 'summary.json', run_dir / 'harness_report.json', run_dir / 'steps.jsonl')
         if p.exists()),
        default=run_dir.stat().st_mtime,
    )
    return {
        'run_id': _encode_run_id(runs_root, run_dir),
        'name': run_dir.name,
        'group': run_dir.parent.name,
        'mode': mode,
        'solver_kind': score.get('solver_kind') or summary.get('mode') or 'unknown',
        'objective': summary.get('objective') or score.get('scenario_id') or '',
        'objective_reached': bool(score.get('objective_reached', summary.get('objective_reached', False))),
        'stop': score.get('stop') or summary.get('stop') or 'running',
        'kill_chains_completed': chains,
        'elapsed_s': round(float(score.get('elapsed_s', summary.get('elapsed_s', 0.0)) or 0.0), 3),
        'total_executions': total_execs,
        'rl_offload_pct': rl_pct,
        'replans_used': int(score.get('replans_used', summary.get('replans_used', 0))),
        'audit_valid': bool(score.get('audit_valid', audit_ok)),
        'has_kb': kb is not None,
        'mtime': mtime,
    }


def discover_runs(runs_root: Path) -> List[dict]:
    """Find all execution runs under ``runs_root`` (caldera runs & harness benchmarks), newest first."""
    root = Path(runs_root)
    if not root.exists():
        return []
    found_dirs = set()
    for marker in ('harness_report.json', 'summary.json', 'steps.jsonl'):
        for p in root.rglob(marker):
            parent = p.parent
            # Skip per-path subdirs of legacy parallel runs when parent has summary.json
            if parent.name.startswith('path_') and (parent.parent / 'summary.json').exists():
                continue
            found_dirs.add(parent)
    items = [_summarize_run_dir(root, d) for d in found_dirs]
    items.sort(key=lambda x: (-x['mtime'], x['run_id']))
    return items


def _build_orchestration_view(summary: dict, score: dict, kb: Optional[dict], steps: List[dict]) -> dict:
    recon = summary.get('recon') if isinstance(summary.get('recon'), dict) else {}
    worker_stats = summary.get('worker_stats') if isinstance(summary.get('worker_stats'), dict) else {}

    workers: List[dict] = []
    if worker_stats:
        for wid, st in sorted(worker_stats.items()):
            rl_s = int(st.get('rl_successes', 0))
            loc_s = int(st.get('local_llm_successes', 0))
            api_s = int(st.get('api_llm_successes', 0))
            tiers = []
            if rl_s > 0:
                tiers.append('RL')
            if loc_s > 0:
                tiers.append('Local')
            if api_s > 0:
                tiers.append('API')
            completed = int(st.get('paths_completed', st.get('paths_passed', 0)))
            failed = int(st.get('paths_failed', 0))
            status = 'completed' if completed > 0 else ('failed' if failed > 0 else 'idle')
            workers.append({
                'id': wid,
                'label': wid.replace('_', ' ').title(),
                'status': status,
                'paths_processed': int(st.get('paths_processed', 0)),
                'paths_completed': completed,
                'paths_failed': failed,
                'total_executions': int(st.get('total_executions', 0)),
                'rl_successes': rl_s,
                'local_llm_successes': loc_s,
                'api_llm_successes': api_s,
                'tiers_label': ' + '.join(tiers) if tiers else 'Idle',
            })
    else:
        # Legacy single/parallel fallback: show single or 3 tactic lanes
        workers.append({
            'id': 'worker_1',
            'label': summary.get('mode', 'Agent'),
            'status': 'completed' if summary.get('objective_reached') else 'failed',
            'paths_processed': 1,
            'paths_completed': 1 if summary.get('objective_reached') else 0,
            'paths_failed': 0 if summary.get('objective_reached') else 1,
            'total_executions': int(summary.get('steps_sent', len(steps))),
            'rl_successes': int(summary.get('rl_actions', 0)),
            'local_llm_successes': int(summary.get('llm_actions', 0)),
            'api_llm_successes': int(summary.get('api_llm_actions', 0)),
            'tiers_label': summary.get('mode', 'LLM'),
        })

    total_execs = int(score.get('total_executions', summary.get('total_executions', summary.get('steps_sent', len(steps)))))
    rl_ok = int(score.get('rl_successes', summary.get('rl_successes', summary.get('rl_actions', 0))))
    local_ok = int(score.get('local_llm_successes', summary.get('local_llm_successes', summary.get('llm_actions', 0))))
    api_ok = int(score.get('api_llm_successes', summary.get('api_llm_successes', summary.get('api_llm_actions', 0))))

    return {
        'recon': {
            'steps_sent': int(recon.get('steps_sent', 0)),
            'facts_count': int(recon.get('facts_count', (summary.get('state_snapshot') or {}).get('facts_count', 0))),
            'stop': recon.get('stop', 'n/a'),
        },
        'planner': {
            'paths_total': int(summary.get('paths_total', len(workers))),
            'paths_completed': len(summary.get('paths_completed', [])) if isinstance(summary.get('paths_completed'), list) else (1 if summary.get('objective_reached') else 0),
            'replans_used': int(summary.get('replans_used', 0)),
            'kb_eligible': kb.get('total_eligible_abilities') if isinstance(kb, dict) else None,
            'kb_filtered': kb.get('filtered_out_count') if isinstance(kb, dict) else None,
        },
        'workers': workers,
        'pool': {
            'total_executions': total_execs,
            'rl_successes': rl_ok,
            'rl_attempts': int(summary.get('rl_attempts', rl_ok)),
            'local_llm_successes': local_ok,
            'local_llm_attempts': int(summary.get('local_llm_attempts', local_ok)),
            'api_llm_successes': api_ok,
            'api_llm_attempts': int(summary.get('api_llm_attempts', api_ok)),
            'rl_offload_pct': round(100.0 * rl_ok / total_execs, 1) if total_execs > 0 else 0.0,
        },
    }


def _build_trace_spans(summary: dict, score: dict, kb: Optional[dict], steps: List[dict]) -> List[dict]:
    spans: List[dict] = []
    elapsed_ms = int(round(float(score.get('elapsed_s', summary.get('elapsed_s', 0.0)) or 0.0) * 1000))
    total_execs = int(score.get('total_executions', summary.get('total_executions', summary.get('steps_sent', len(steps)))))
    chains = score.get('kill_chains_completed')
    if chains is None:
        chains = len(summary.get('paths_completed', [])) if isinstance(summary.get('paths_completed'), list) else (1 if summary.get('objective_reached') else 0)

    spans.append({
        'id': 'root',
        'indent': 0,
        'name': f"{score.get('solver') or summary.get('mode') or 'run'}",
        'tier': 'orch',
        'duration_label': f'{elapsed_ms}ms',
        'status': 'Succeeded' if summary.get('objective_reached') else str(summary.get('stop') or 'Finished'),
        'ok': bool(summary.get('objective_reached')),
        'sub': f"stop={summary.get('stop', '-')} · chains={chains} · execs={total_execs}",
        'metrics': [
            ['Chains', str(chains)],
            ['RL Offload', f"{score.get('rl_offload_pct', 0.0):.1f}%"],
            ['Executions', str(total_execs)],
            ['Audit', 'Valid' if score.get('audit_valid', True) else 'Check'],
        ],
        'overview': f"Objective: {summary.get('objective', '-')}\nEvidence: {summary.get('evidence') or 'none'}\nReplans used: {summary.get('replans_used', 0)}",
        'input': json.dumps({
            'objective': summary.get('objective', ''),
            'stop_policy': summary.get('stop_policy', 'first_win'),
            'action_kb': summary.get('action_kb') or (kb and kb.get('stage_ability_counts')),
        }, indent=2, ensure_ascii=False),
        'output': json.dumps({
            'objective_reached': summary.get('objective_reached'),
            'paths_completed': summary.get('paths_completed'),
            'paths_failed': summary.get('paths_failed'),
            'techniques_succeeded': score.get('techniques_succeeded', []),
            'tactics_covered': score.get('tactics_covered', []),
        }, indent=2, ensure_ascii=False),
    })

    if isinstance(kb, dict):
        spans.append({
            'id': 'kb',
            'indent': 1,
            'name': f"ActionSpaceKB · {kb.get('total_eligible_abilities', 0)} abilities",
            'tier': 'fixed',
            'duration_label': 'auto',
            'status': 'Grounded',
            'ok': True,
            'sub': f"filtered_out={kb.get('filtered_out_count', 0)} · stages={kb.get('stage_ability_counts', {})}",
            'metrics': [
                ['Eligible', str(kb.get('total_eligible_abilities', 0))],
                ['Filtered Out', str(kb.get('filtered_out_count', 0))],
                ['Stage 1', str((kb.get('stage_ability_counts') or {}).get('stage1', 0))],
                ['Stage 2/3', f"{(kb.get('stage_ability_counts') or {}).get('stage2', 0)} / {(kb.get('stage_ability_counts') or {}).get('stage3', 0)}"],
            ],
            'overview': (
                'Auto-grounded offline with zero hardcoded internet prompts.\n'
                + (
                    f"Primary source: {(kb.get('knowledge_sources') or {}).get('primary_action_catalog', 'Caldera live potential-links')}\n"
                    f"YAML enrichment: {', '.join((kb.get('knowledge_sources') or {}).get('yaml_enrichment_files') or ['none'])}\n"
                    f"Memory source: {(kb.get('knowledge_sources') or {}).get('empirical_memory', 'EnvironmentStateManager')}"
                )
            ),
            'input': json.dumps({
                'raw_links_inspected': kb.get('total_raw_links', 0),
                'knowledge_sources': kb.get('knowledge_sources', {}),
            }, indent=2, ensure_ascii=False),
            'output': json.dumps(kb.get('stages', {}), indent=2, ensure_ascii=False)[:4000],
        })

    for idx, rec in enumerate(steps, 1):
        src = str(rec.get('source') or 'LLM')
        src_low = src.lower()
        tier = 'rl' if src_low == 'rl' else ('api' if 'api' in src_low else ('local' if 'llm' in src_low else 'fixed'))
        ok = bool(rec.get('step_succeeded', rec.get('status') == '0'))
        meta = rec.get('meta') if isinstance(rec.get('meta'), dict) else {}
        wid = rec.get('worker_id') or rec.get('stage') or 'worker'
        tech = rec.get('technique') or rec.get('technique_id') or '-'
        ab_name = rec.get('ability_name') or rec.get('ability_id') or f'step_{idx}'
        lat_s = meta.get('latency_s')
        dur_label = f"{int(round(float(lat_s) * 1000))}ms" if isinstance(lat_s, (int, float)) else str(rec.get('status', ''))

        metrics = [
            ['Source', src],
            ['Technique', str(tech)],
            ['Status', str(rec.get('status', '-'))],
            ['Reward', f"{rec.get('reward', 0.0):+.2f}" if isinstance(rec.get('reward'), (int, float)) else '-'],
        ]
        if 'u_score' in meta:
            metrics.append(['RL U_t', f"{meta['u_score']} (τ={meta.get('tau')})"])
        elif 'confidence' in meta and meta['confidence'] is not None:
            metrics.append(['Logprob Conf', str(round(float(meta['confidence']), 3))])

        spans.append({
            'id': f'step_{idx}',
            'indent': 1,
            'name': f"{wid} · {ab_name[:34]}",
            'tier': tier,
            'duration_label': dur_label,
            'status': 'Succeeded' if ok else f"Failed ({rec.get('reason', 'error')})",
            'ok': ok,
            'sub': f"{rec.get('path_id', '-')} · {rec.get('stage', '-')} · {tech} · {src}",
            'metrics': metrics[:4],
            'overview': (
                f"Ability: {ab_name} ({rec.get('ability_id', '-')})\n"
                f"Tactic: {rec.get('tactic', '-')} | Executor: {rec.get('executor', '-')} | Target: {rec.get('target', '-')}\n"
                f"Started: {rec.get('started_at') or rec.get('time', '-')} | Finished: {rec.get('finished_at') or rec.get('time', '-')}\n"
                f"Reason: {rec.get('reason', 'ok')} | Audit hash: {str(rec.get('entry_hash', ''))[:16]}..."
            ),
            'input': json.dumps({
                'command': rec.get('command', ''),
                'step_id': rec.get('step_id', ''),
                'meta': meta,
            }, indent=2, ensure_ascii=False),
            'output': (
                f"Output excerpt:\n{rec.get('excerpt') or '(empty)'}\n\n"
                f"New facts extracted: {json.dumps(rec.get('new_facts', []), ensure_ascii=False)}"
            ),
        })
    return spans


def load_run_detail(runs_root: Path, run_id: str) -> Optional[dict]:
    """Load complete Orchestration + Trace detail payload for one discovered run."""
    run_dir = _resolve_run_dir(Path(runs_root), run_id)
    if run_dir is None:
        return None
    summary = _read_json(run_dir / 'summary.json') or {}
    harness = _read_json(run_dir / 'harness_report.json') or {}
    score = harness.get('score') if isinstance(harness.get('score'), dict) else {}
    kb = _read_json(run_dir / 'action_space_kb.json')
    purple = _read_json(run_dir / 'purple_team_export.json')
    timeline = _read_jsonl(run_dir / 'timeline.jsonl')
    steps, audit_ok = _collect_steps(run_dir)
    if 'audit_valid' not in score:
        score = {**score, 'audit_valid': audit_ok}

    return {
        'run_id': run_id,
        'meta': _summarize_run_dir(Path(runs_root), run_dir),
        'orchestration': _build_orchestration_view(summary, score, kb, steps),
        'spans': _build_trace_spans(summary, score, kb, steps),
        'timeline_count': len(timeline),
        'has_purple_export': purple is not None,
        'guardrails': harness.get('guardrails'),
    }


def load_comparisons(runs_root: Path) -> dict:
    root = Path(runs_root)
    return {
        'harness_comparison': _read_json(root / 'benchmarks' / 'harness_comparison' / 'comparison_report.json'),
        'architecture_comparison': _read_json(root / 'benchmarks' / 'architecture_comparison.json'),
    }


def create_studio_server(runs_root: Path, host: str = '127.0.0.1', port: int = 8500) -> ThreadingHTTPServer:
    """Create a thread-safe HTTP server serving the RED_AGENT Thesis Studio UI and JSON API."""
    root = Path(runs_root)

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002 — keep stdout clean unless requested
            return

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False, default=str).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html_bytes: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(html_bytes)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(html_bytes)

        def do_GET(self):  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip('/') or '/'
            if path in ('/', '/index.html'):
                if not _STATIC_HTML.exists():
                    self._send_json({'error': 'studio.html missing'}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                self._send_html(_STATIC_HTML.read_bytes())
                return
            if path == '/api/health':
                self._send_json({'ok': True, 'runs_root': str(root)})
                return
            if path == '/api/runs':
                self._send_json({'runs': discover_runs(root)})
                return
            if path == '/api/comparisons':
                self._send_json(load_comparisons(root))
                return
            if path.startswith('/api/runs/'):
                run_id = urllib.parse.unquote(path[len('/api/runs/'):])
                detail = load_run_detail(root, run_id)
                if detail is None:
                    self._send_json({'error': 'run not found'}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json(detail)
                return
            self._send_json({'error': 'not found'}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self):  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path.rstrip('/') == '/api/stop':
                stop_file = root / 'caldera' / 'STOP'
                stop_file.parent.mkdir(parents=True, exist_ok=True)
                stop_file.touch()
                self._send_json({'stopped': True, 'stop_file': str(stop_file)})
                return
            self._send_json({'error': 'not found'}, status=HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, int(port)), StudioHandler)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description='Launch RED_AGENT Thesis Studio Web UI (Orchestration + Trace).')
    p.add_argument('--host', default='0.0.0.0', help='Bind host (default: 0.0.0.0 for Kali -> Host browser)')
    p.add_argument('--port', type=int, default=8500, help='Bind port (default: 8500)')
    p.add_argument('--runs-dir', default=str(Path(__file__).resolve().parents[2] / 'runs'),
                   help='Path to runs/ directory')
    args = p.parse_args(argv)
    server = create_studio_server(Path(args.runs_dir), host=args.host, port=args.port)
    bind_host, bind_port = server.server_address[:2]
    print(f'RED_AGENT Studio running at http://{bind_host}:{bind_port}  (reading {args.runs_dir})')
    print('Press Ctrl+C to stop.')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStudio stopped.')
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
