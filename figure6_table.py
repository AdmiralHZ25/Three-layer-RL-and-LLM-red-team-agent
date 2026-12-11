"""Scrape all caldera run summaries into a comparison table for Figure 6.

Usage:
  python figure6_table.py               # all runs/caldera/*/summary.json
  python figure6_table.py --csv         # also write figure6_data.csv

Prints columns:
  run_dir | mode | steps_sent | rl_actions | llm_actions | llm_rejected | stop | objective_reached
"""
import csv
import json
import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent
RUNS = ROOT / 'runs' / 'caldera'

COLS = ['run', 'mode', 'steps_sent', 'batches', 'rl_actions', 'llm_actions',
        'llm_rejected', 'objective_reached', 'stop', 'started', 'finished']


def load_summaries():
    rows = []
    for f in sorted(RUNS.glob('*/summary.json')):
        s = json.loads(f.read_text(encoding='utf-8'))
        row = {
            'run':               f.parent.name,
            'mode':              s.get('mode', ''),
            'steps_sent':        s.get('steps_sent', 0),
            'batches':           s.get('batches', 0),
            'rl_actions':        s.get('rl_actions', 0),
            'llm_actions':       s.get('llm_actions', 0),
            'llm_rejected':      s.get('llm_rejected', 0),
            'objective_reached': s.get('objective_reached', False),
            'stop':              s.get('stop', ''),
            'started':           s.get('started', ''),
            'finished':          s.get('finished', ''),
        }
        rows.append(row)
    return rows


def print_table(rows):
    if not rows:
        print('No summary.json files found in runs/caldera/.')
        return
    # header
    print(f"\n{'run':<26} {'mode':<10} {'sent':>5} {'rl':>4} {'llm':>4} {'rej':>4} {'obj':>4}  stop")
    print('-' * 90)
    for r in rows:
        obj = 'YES' if r['objective_reached'] else 'no'
        stop = r['stop'][:42] if r['stop'] else ''
        print(f"{r['run']:<26} {r['mode']:<10} {r['steps_sent']:>5} "
              f"{r['rl_actions']:>4} {r['llm_actions']:>4} {r['llm_rejected']:>4} "
              f"{obj:>4}  {stop}")


def write_csv(rows, out_path):
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f'\nCSV written: {out_path}')


def main():
    do_csv = '--csv' in sys.argv
    rows = load_summaries()
    print_table(rows)
    if do_csv:
        write_csv(rows, ROOT / 'figure6_data.csv')
    # summary stats
    if rows:
        success = [r for r in rows if r['objective_reached']]
        rejection_stops = [r for r in rows if 'rejected by Acceptance Gate' in (r['stop'] or '')]
        print(f'\nTotal runs: {len(rows)}  |  objective reached: {len(success)}'
              f'  |  stopped by rejection loop: {len(rejection_stops)}')


if __name__ == '__main__':
    main()
