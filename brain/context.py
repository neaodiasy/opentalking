"""Brain runtime state container.

Replaces the ad-hoc module-level globals (``_MEMORY``, ``_CONV_ROLE``,
``_LAST_ACK_TS`` etc.) that used to live in ``brain/app.py`` with a single
:class:`BrainAppContext` instance, in the spirit of the upstream
Open-LLM-VTuber ``service_context.py`` pattern.

Existing call sites in ``brain/app.py`` are kept working via module-level
aliases (``_MEMORY = brain_context.memory`` etc.). The aliases share the same
underlying dict/set objects with the context, so mutating either reaches the
other — no behaviour change, only a named container the rest of the codebase
can refer to (e.g. tests, future per-route dependencies).

Tuning constants that used to live as ``_LONG_CAP = 8`` magic numbers are
collected into :class:`BrainMemoryLimits`, which can later be promoted to
``Settings`` fields (`brain_memory_*`) without touching call sites.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants extracted from `brain/app.py` module-level scope
# ---------------------------------------------------------------------------

_LONG_CATS_TUPLE = ("customer", "needs", "ours", "decisions")


@dataclass(frozen=True)
class BrainMemoryLimits:
    """Tuning knobs for the per-meeting engineered memory store.

    Promoted from the ad-hoc ``_LONG_CAP = 8`` style module constants that
    used to live at the top of ``brain/app.py``. Frozen so it's safe to share
    across requests.
    """

    long_cap: int = 8       # facts per long-term category before consolidation
    instant_cap: int = 4    # verbatim utterances kept in the immediate buffer
    short_every: int = 3    # rebuild the short-term summary every N turns
    short_max: int = 400    # char cap on the rolling summary
    max_cached_convs: int = 800
    hydrate_limit: int = 80
    reasoning_headroom: int = 320
    ack_suppress_window: float = 8.0
    long_categories: tuple[str, ...] = _LONG_CATS_TUPLE


def _new_meeting_mem(limits: BrainMemoryLimits) -> dict:
    """Build a fresh per-conv meeting memory triple (instant / short / long)."""
    return {
        "instant": deque(maxlen=limits.instant_cap),
        "short": "",
        "long": {c: [] for c in limits.long_categories},
        "_turns": 0,
    }


# ---------------------------------------------------------------------------
# Auth secret (HMAC token signing) — process-wide singleton
# ---------------------------------------------------------------------------

def _load_auth_secret() -> str:
    """Load (or mint) the HMAC secret used to sign anon uid tokens.

    Precedence: env ``BRAIN_AUTH_SECRET`` > on-disk ``brain/data/auth_secret``
    > a freshly generated 32-byte hex (also persisted to disk).
    """
    env = os.environ.get("BRAIN_AUTH_SECRET", "").strip()
    if env:
        return env
    p = Path(__file__).parent / "data" / "auth_secret"
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    sec = secrets.token_hex(32)
    p.write_text(sec, encoding="utf-8")
    return sec


# ---------------------------------------------------------------------------
# BrainAppContext — the actual container
# ---------------------------------------------------------------------------

@dataclass
class BrainAppContext:
    """All process-wide mutable state the brain accumulates while serving.

    Each field used to be a ``_XXX`` module global in ``brain/app.py``.
    """

    limits: BrainMemoryLimits = field(default_factory=BrainMemoryLimits)
    auth_secret: str = field(default_factory=_load_auth_secret)

    # conv_id → list of {"role": "user"|"assistant", "content": str, "theme_id"?}
    memory: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))

    # conv_id → active role on the server side (persists across session re-creates)
    conv_role: dict[str, str] = field(default_factory=dict)

    # conv_id → owning user id (data is scoped per-account)
    conv_uid: dict[str, str] = field(default_factory=dict)

    # conv_id → monotonic time of the last backchannel ack we voiced
    last_ack_ts: dict[str, float] = field(default_factory=dict)

    # conv_id → True iff the assistant's last turn was an engage-gate clarify
    last_clarify: dict[str, bool] = field(default_factory=dict)

    # set of (conv_id, role) for whom the specialist self-intro has already played
    conv_introduced: set[tuple[str, str]] = field(default_factory=set)

    # conv_id → list of {"theme_id","label","kind","keywords","msg_count"}
    conv_themes: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))

    # conv_id → per-meeting engineered memory triple (instant/short/long)
    meeting_mem: dict[str, dict] = field(default_factory=dict)

    # conv_ids hydrated in `memory`, in LRU order — eviction key
    mem_lru: "OrderedDict[str, None]" = field(default_factory=OrderedDict)

    # conv_ids whose title has already been auto-generated in the background
    titled: set[str] = field(default_factory=set)

    # --- helpers
    def sign_uid(self, uid: str) -> str:
        sig = hmac.new(self.auth_secret.encode(), uid.encode(), hashlib.sha256).hexdigest()[:32]
        return f"{uid}.{sig}"

    def verify_token(self, token: str | None) -> str | None:
        if not token or "." not in token:
            return None
        uid, _, sig = token.rpartition(".")
        if not uid or not sig:
            return None
        expected = hmac.new(self.auth_secret.encode(), uid.encode(), hashlib.sha256).hexdigest()[:32]
        return uid if hmac.compare_digest(sig, expected) else None

    def meeting_mem_for(self, conv_id: str) -> dict:
        """Lazily allocate the per-meeting memory triple for ``conv_id``.

        Replaces the previous ``defaultdict(_new_meeting_mem)`` so the factory
        has access to the limits config.
        """
        mem = self.meeting_mem.get(conv_id)
        if mem is None:
            mem = _new_meeting_mem(self.limits)
            self.meeting_mem[conv_id] = mem
        return mem


# Module-level singleton — there's only one brain process, so a process-wide
# context fits the deployment model. Routes can also grab it via
# ``request.app.state.brain`` once that wiring lands.
brain_context = BrainAppContext()


# Backwards-compat aliases. The aliases share the SAME mutable objects with
# `brain_context`, so existing call sites that do `_MEMORY[conv].append(...)`
# continue to work while the named container is now also addressable.
_MEMORY: dict[str, list[dict]] = brain_context.memory
_CONV_ROLE: dict[str, str] = brain_context.conv_role
_CONV_UID: dict[str, str] = brain_context.conv_uid
_LAST_ACK_TS: dict[str, float] = brain_context.last_ack_ts
_LAST_CLARIFY: dict[str, bool] = brain_context.last_clarify
_CONV_INTRODUCED: set[tuple[str, str]] = brain_context.conv_introduced
_CONV_THEMES: dict[str, list[dict]] = brain_context.conv_themes
_MEM_LRU: "OrderedDict[str, None]" = brain_context.mem_lru
_TITLED: set[str] = brain_context.titled
_AUTH_SECRET: str = brain_context.auth_secret

# Numeric/tuple constants that used to be module-level globals — promote
# them to module-level re-exports of the limits dataclass so legacy callers
# don't break, while new code can read `brain_context.limits.xxx`.
_LONG_CATS = brain_context.limits.long_categories
_LONG_CAP = brain_context.limits.long_cap
_INSTANT_CAP = brain_context.limits.instant_cap
_SHORT_EVERY = brain_context.limits.short_every
_SHORT_MAX = brain_context.limits.short_max
_MAX_CACHED_CONVS = brain_context.limits.max_cached_convs
_HYDRATE_LIMIT = brain_context.limits.hydrate_limit
_REASONING_HEADROOM = brain_context.limits.reasoning_headroom
_ACK_SUPPRESS_WINDOW = brain_context.limits.ack_suppress_window


def _new_meeting_mem_legacy() -> dict[str, Any]:  # noqa: D401 — backward compat
    """Backward-compat factory used by `brain.app._MEETING_MEM = defaultdict(...)`."""
    return _new_meeting_mem(brain_context.limits)


# Keep the meeting_mem accessor as a defaultdict so legacy `_MEETING_MEM[conv]`
# auto-creates the triple. We can't use `brain_context.meeting_mem` directly
# because it's a plain dict; expose a parallel defaultdict that delegates writes.
_MEETING_MEM: dict[str, dict] = defaultdict(_new_meeting_mem_legacy)
# Bridge: keep brain_context.meeting_mem in sync. Replace the field with the
# defaultdict so reads/writes from either name hit the same store.
brain_context.meeting_mem = _MEETING_MEM
