"""Settings for the red package. Environment variables override the defaults.

LLM settings (on-prem Ollama by default) and Caldera settings (Phase 2, lab only).
Secrets such as the Caldera API key come only from environment variables. They are never written to a file.
"""
import os


def _csv(name):
    return tuple(s.strip() for s in os.environ.get(name, '').split(',') if s.strip())


# LLM (on-prem Ollama by default)
LLM_BACKEND = os.environ.get('RED_LLM_BACKEND', 'auto')        # auto | ollama | endpoint | stub
LLM_ENDPOINT = os.environ.get('RED_LLM_ENDPOINT', '')
LLM_MODEL = os.environ.get('RED_LLM_MODEL', 'cyberstrike-offsec-35b:latest')  # Ollama model name
LLM_TIMEOUT = float(os.environ.get('RED_LLM_TIMEOUT', '180'))
LLM_NUM_CTX = int(os.environ.get('RED_LLM_NUM_CTX', '16384'))
LLM_NO_THINK = os.environ.get('RED_LLM_NO_THINK', '').strip().lower() not in ('', '0', 'false', 'no')  # send think:false for non-qwen3 thinking models

# Layer 3 (API LLM, optional cascade fallback when on-prem's picks are all rejected by the Acceptance
# Gate -- see agent_loop.run_agentic). Secret: only from the environment, never written to a file.
# No key set = Layer 3 stays off (factory.make_llm_api() returns None); set all three to turn it on.
LLM_API_KEY = os.environ.get('RED_LLM_API_KEY', '')
LLM_API_MODEL = os.environ.get('RED_LLM_API_MODEL', '')
LLM_API_BASE_URL = os.environ.get('RED_LLM_API_BASE_URL', 'https://api.openai.com/v1')
LLM_API_TIMEOUT = float(os.environ.get('RED_LLM_API_TIMEOUT', '30'))

# Caldera (Phase 2, lab only). Empty allow-lists mean nothing may run on any target.
CALDERA_URL = os.environ.get('CALDERA_URL', '').rstrip('/')
CALDERA_API_KEY = os.environ.get('CALDERA_API_KEY', '')
CALDERA_PAW = os.environ.get('CALDERA_PAW', '').strip()
# Set to 1 only when the lab is an Active Directory domain. Otherwise AD and PowerView abilities are not offered.
CALDERA_LAB_IS_DOMAIN = os.environ.get('CALDERA_LAB_IS_DOMAIN', '').strip().lower() not in ('', '0', 'false', 'no')
# Executors skipped whenever alternatives (e.g. psh) exist. Measured on Windows lab VM (2026-12-17):
# cmd timed out 108/138 times (78.3%) vs psh 10/183 (5.5%). Set CALDERA_BLOCKED_EXECUTORS="" to re-enable cmd.
CALDERA_BLOCKED_EXECUTORS = (
    _csv('CALDERA_BLOCKED_EXECUTORS') if 'CALDERA_BLOCKED_EXECUTORS' in os.environ else ('cmd',)
)
CALDERA_LAB_HOSTS = _csv('CALDERA_LAB_HOSTS')
CALDERA_ALLOWED_ABILITY_IDS = _csv('CALDERA_ALLOWED_ABILITY_IDS')
CALDERA_ADVERSARY_ID = os.environ.get('CALDERA_ADVERSARY_ID', '')   # empty = ad-hoc, the planner adds no actions
CALDERA_PLANNER_ID = os.environ.get('CALDERA_PLANNER_ID', '')
CALDERA_SOURCE_ID = os.environ.get('CALDERA_SOURCE_ID', '')
CALDERA_HTTP_TIMEOUT = float(os.environ.get('CALDERA_HTTP_TIMEOUT', '30'))
CALDERA_POLL_INTERVAL = float(os.environ.get('CALDERA_POLL_INTERVAL', '1.0'))
CALDERA_LINK_TIMEOUT = float(os.environ.get('CALDERA_LINK_TIMEOUT', '240'))   # was 120: too many real abilities
                                                                              # (network/credential scans) were hitting
                                                                              # this and getting killed before they
                                                                              # finished, logged as status 124/timeout

# Run limits for menu g (agentic run, the LLM plans). Set once here or in the environment, not for each run. The
# objective is written in words for each run; these are only the ceiling and the safety stops. See red/caldera/run_plan.py.
CALDERA_RUN_MAX_STEPS = int(os.environ.get('CALDERA_RUN_MAX_STEPS', '10'))           # ceiling: 1 to 20
CALDERA_RUN_MAX_SECONDS = float(os.environ.get('CALDERA_RUN_MAX_SECONDS', '1800'))   # ceiling for the whole run
CALDERA_MAX_CONSECUTIVE_FAILURES = int(os.environ.get('CALDERA_MAX_CONSECUTIVE_FAILURES', '3'))

# Stage-Pipelined / Path-Parallel Multi-Agent settings
LLM_LOCAL_MIN_CONFIDENCE = float(os.environ.get('RED_LLM_LOCAL_MIN_CONFIDENCE', '0.60'))
# Explicit opt-in to execute a valid in-scope Local LLM choice below LLM_LOCAL_MIN_CONFIDENCE
# when no Tier 3 API LLM is configured. Even when True, logs still record confident=False and
# low_conf_override=True. Default False strictly enforces the confidence threshold.
LLM_ALLOW_LOW_CONF_NO_TIER3 = (
    os.environ.get('RED_LLM_ALLOW_LOW_CONF_NO_TIER3', '').strip().lower() in ('1', 'true', 'yes')
)
PIPELINE_API_MAX_RETRY = int(os.environ.get('RED_PIPELINE_API_MAX_RETRY', '3'))
PIPELINE_MAX_REPLANS = int(os.environ.get('RED_PIPELINE_MAX_REPLANS', '2'))
PIPELINE_MAX_REACTIVE_DISPATCHES = int(os.environ.get('RED_PIPELINE_MAX_REACTIVE', '0'))
PIPELINE_STOP_POLICY = os.environ.get('RED_PIPELINE_STOP_POLICY', 'first_win').strip().lower()  # first_win | full_coverage

# Dynamic Command Synthesis (opt-in, fail-closed: disabled by default; requires explicit RED_ENABLE_COMMAND_SYNTH=1).
ENABLE_COMMAND_SYNTH = (
    os.environ.get('RED_ENABLE_COMMAND_SYNTH', '').strip().lower() in ('1', 'true', 'yes')
)
COMMAND_SYNTH_MAX_PER_RUN = int(os.environ.get('RED_COMMAND_SYNTH_MAX_PER_RUN', '3'))
