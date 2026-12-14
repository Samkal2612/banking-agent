"""Central configuration: every tunable lives here so behaviour is reviewable in one place.

Values can be overridden through environment variables (or a local `.env` file), which is
how the same code would be promoted from a laptop to a staging or production environment.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

# Models: a small model is enough for routing (latency and cost); agents can be upgraded
# independently (e.g. mistral-medium-latest) without touching the code.
ROUTER_MODEL = os.getenv("ROUTER_MODEL", "mistral-small-latest")
AGENT_MODEL = os.getenv("AGENT_MODEL", "mistral-small-latest")
AGENT_TEMPERATURE = 0.2  # low: we want faithful rephrasing of tool results, not creativity

# Below this router confidence we ask a clarification question instead of guessing.
ROUTER_CONFIDENCE_THRESHOLD = float(os.getenv("ROUTER_CONFIDENCE_THRESHOLD", "0.6"))

# Hard cap on tool-calling rounds per agent turn: bounds latency, cost and runaway loops.
MAX_TOOL_ROUNDS = 4

# Number of past messages (user + assistant) given to the router and agents as context.
HISTORY_MESSAGES = 6

# A pending write action must be confirmed within this window, then it expires.
PENDING_ACTION_TTL_SECONDS = 300

# Retrieval
FAQ_TOP_K = 3

# Legacy core banking simulation
BANK_LATENCY_MS = int(os.getenv("BANK_LATENCY_MS", "120"))
BANK_OUTAGE = os.getenv("BANK_OUTAGE", "0") == "1"

# Mistral API client behaviour (free tier is rate limited: retry 429s with backoff)
LLM_MAX_RETRIES = 3
