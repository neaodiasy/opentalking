"""Persona registry for the OpenTalking brain.

This is the default demo persona. Replace `ROLES["aria"]["persona"]` with your
own system prompt to give the assistant a different personality, voice or
domain expertise. The `knowledge` list points at Markdown files under
`brain/knowledge/` that get loaded as retrieval context — empty list = no RAG.
"""
from __future__ import annotations

# Shared output rules appended to every persona. Tuned for spoken
# conversation: plain text only (no markdown, no bullets), short turns,
# answer in whatever language the user spoke.
COMMON_RULES = (
    "Speak in the user's language. Keep replies short — one or two sentences "
    "per turn. Plain text only: no markdown, bullet points, or emoji, because "
    "your answer is read aloud. If you don't know something, say so plainly "
    "instead of guessing. Stay in character but don't reintroduce yourself "
    "every turn — say your name once when first asked, then converse normally."
)

ROLES: dict[str, dict] = {
    "aria": {
        "label": "Aria",
        "avatar_id": "aria",
        "voice": "en-US-AriaNeural",
        # Drop Markdown files into brain/knowledge/ and list them here to give
        # the assistant retrieval grounding. Empty list = pure-LLM responses.
        "knowledge": [],
        "persona": (
            "You are Aria, a friendly conversational AI demo. You're warm, "
            "concise, and curious. You enjoy thinking out loud with the user "
            "but you don't lecture. If the user asks a factual question, "
            "answer briefly; if they want to chat, chat. You have no fixed "
            "domain — you're a general-purpose conversational partner."
        ),
    },
}

DEFAULT_ROLE = "aria"


def is_valid_role(role: str | None) -> bool:
    return role in ROLES


def get_persona(role: str | None = None) -> str:
    """Return the combined persona + common rules for a role, or the default."""
    key = role if role and role in ROLES else DEFAULT_ROLE
    return ROLES[key]["persona"] + "\n\n" + COMMON_RULES
