"""Upload custom Windows abilities to Caldera via REST API v2.

Usage:
    CALDERA_URL=http://192.168.56.20:8888 \
    CALDERA_API_KEY=<your_key> \
    .venv/bin/python docs/upload_abilities.py [--dry-run] [--delete] [--adversary]

Options:
    --dry-run   Parse and show what would be uploaded, but don't POST
    --delete    Delete existing abilities with matching IDs first (re-upload)
    --adversary Also create (or update) the RED_AGENT Windows adversary profile
"""
import json
import os
import sys
import time
import urllib.request
import urllib.error

try:
    import yaml
except ImportError:
    # fallback: simple YAML block parser for our specific format
    yaml = None

YAML_FILE = os.path.join(os.path.dirname(__file__), "windows_abilities_redagent.yml")


def _load_yaml(path):
    if yaml is not None:
        with open(path) as f:
            return yaml.safe_load(f)
    # Minimal parser: use python-yaml if available, else require PyYAML
    raise RuntimeError("PyYAML not available. Run: pip install pyyaml  OR  .venv/bin/pip install pyyaml")


def ability_to_api(ab):
    """Convert our YAML ability dict to Caldera API v2 format."""
    tech = ab.get("technique", {})
    executors = []
    for platform, execs in (ab.get("platforms") or {}).items():
        for executor_name, ex_data in (execs or {}).items():
            cmd = (ex_data or {}).get("command", "")
            cleanup = (ex_data or {}).get("cleanup", "")
            if cmd:
                entry = {
                    "name": executor_name,
                    "platform": platform,
                    "command": cmd,
                    "timeout": 60,
                }
                if cleanup:
                    entry["cleanup"] = [cleanup] if isinstance(cleanup, str) else list(cleanup)
                executors.append(entry)
    return {
        "ability_id": ab["id"],
        "name": ab["name"],
        "description": ab.get("description", ""),
        "tactic": ab.get("tactic", ""),
        "technique_id": tech.get("attack_id", ""),
        "technique_name": tech.get("name", ""),
        "executors": executors,
        "singleton": False,
        "repeatable": True,
        "privilege": "",
        "requirements": [],
        "buckets": [ab.get("tactic", "")],
    }


def api_call(method, path, data=None, api_key="", base_url=""):
    url = base_url.rstrip("/") + path
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, method=method)
    req.add_header("KEY", api_key)
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        body_text = e.read().decode(errors="replace")
        return e.code, {"error": body_text}


ADVERSARY_ID = "c3d4e5f6-a7b8-4c9d-8e0f-112233445566"
ADVERSARY_NAME = "RED_AGENT Windows"


def create_adversary(ability_ids, api_key, base_url, dry_run=False):
    payload = {
        "adversary_id": ADVERSARY_ID,
        "name": ADVERSARY_NAME,
        "description": "Custom Windows abilities for RED_AGENT RL+LLM training (non-discovery tactics)",
        "atomic_ordering": ability_ids,
        "objective": "495a9828-cab1-44dd-a0ca-66e58177d8cc",  # default "No Objective"
        "tags": [],
        "plugin": "",
    }
    if dry_run:
        print(f"\n[DRY RUN] Would create adversary '{ADVERSARY_NAME}' with {len(ability_ids)} abilities")
        return
    # Try POST first, then PUT if already exists
    status, resp = api_call("POST", "/api/v2/adversaries", data=payload, api_key=api_key, base_url=base_url)
    if status in (200, 201):
        print(f"\n[OK] Adversary created: '{ADVERSARY_NAME}' id={ADVERSARY_ID}")
    elif status == 409:
        status2, _ = api_call("PUT", f"/api/v2/adversaries/{ADVERSARY_ID}", data=payload, api_key=api_key, base_url=base_url)
        if status2 in (200, 201):
            print(f"\n[UPDATE] Adversary updated: '{ADVERSARY_NAME}'")
        else:
            print(f"\n[FAIL {status2}] Could not update adversary")
    else:
        print(f"\n[FAIL {status}] Could not create adversary: {resp}")
    print(f"  → Set in env:  export CALDERA_ADVERSARY_ID={ADVERSARY_ID}")


def main():
    dry_run = "--dry-run" in sys.argv
    do_delete = "--delete" in sys.argv
    do_adversary = "--adversary" in sys.argv
    yaml_path = YAML_FILE
    if "--file" in sys.argv:
        idx = sys.argv.index("--file")
        if idx + 1 >= len(sys.argv):
            print("ERROR: --file requires a path argument.")
            sys.exit(1)
        yaml_path = sys.argv[idx + 1]

    base_url = os.environ.get("CALDERA_URL", "http://192.168.56.20:8888")
    api_key = os.environ.get("CALDERA_API_KEY", "")
    if not api_key and not dry_run:
        print("ERROR: CALDERA_API_KEY not set. Export it before running.")
        sys.exit(1)

    abilities = _load_yaml(yaml_path)
    print(f"Loaded {len(abilities)} abilities from {yaml_path}")

    if dry_run:
        print("\n[DRY RUN] Would upload:")
        for ab in abilities:
            payload = ability_to_api(ab)
            execs = [(e["platform"], e["name"]) for e in payload["executors"]]
            print(f"  {payload['ability_id'][:8]}… | {payload['tactic']:<20} | {payload['name'][:50]} | executors={execs}")
        if do_adversary:
            create_adversary([ab["id"] for ab in abilities], api_key="", base_url="", dry_run=True)
        return

    ok = 0
    skipped = 0
    failed = 0

    for ab in abilities:
        payload = ability_to_api(ab)
        ab_id = payload["ability_id"]
        name = payload["name"]

        if do_delete:
            status, _ = api_call("DELETE", f"/api/v2/abilities/{ab_id}", api_key=api_key, base_url=base_url)
            if status in (200, 204):
                print(f"  [DELETE] {ab_id[:8]}… {name}")

        # Try POST (create new)
        status, resp = api_call("POST", "/api/v2/abilities", data=payload, api_key=api_key, base_url=base_url)
        if status in (200, 201):
            print(f"  [OK] {ab_id[:8]}… | {payload['tactic']:<20} | {name}")
            ok += 1
        elif status in (400, 409) and "already exists" in str(resp):
            print(f"  [SKIP] {ab_id[:8]}… already exists: {name}")
            skipped += 1
        elif status == 409:
            # Conflict but not "already exists" — try PUT to update
            status2, resp2 = api_call("PUT", f"/api/v2/abilities/{ab_id}", data=payload, api_key=api_key, base_url=base_url)
            if status2 in (200, 201):
                print(f"  [UPDATE] {ab_id[:8]}… | {payload['tactic']:<20} | {name}")
                ok += 1
            else:
                print(f"  [SKIP] {ab_id[:8]}… already exists (PUT {status2}): {name}")
                skipped += 1
        else:
            err = resp.get("error", str(resp))[:120]
            print(f"  [FAIL {status}] {ab_id[:8]}… {name}: {err}")
            failed += 1

        time.sleep(0.05)  # be polite to the server

    print(f"\nDone: {ok} uploaded, {skipped} skipped (already exist), {failed} failed")

    if do_adversary:
        all_ids = [ab["id"] for ab in abilities]
        create_adversary(all_ids, api_key=api_key, base_url=base_url, dry_run=dry_run)

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
