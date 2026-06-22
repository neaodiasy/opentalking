"""Synthesis providers (audio → video frames).

After the digital-human pipeline was removed, only the `mock` provider remains.
It's an in-process fake that echoes the avatar reference image as static frames
at 25 fps so the realtime AV stream still has something to deliver to the
WebRTC sink, but no real lip-sync happens.
"""

from opentalking.providers.synthesis import mock as _mock  # noqa: F401  side-effect register

# Only `mock` is a real provider now; the other model ids (flashtalk, musetalk,
# wav2lip, fasterliveportrait, flashhead, quicktalk) used to live here but were
# deleted along with their adapters / WS clients / OmniRT integration.
SYNTHESIS_PROVIDERS = ("mock",)

SUPPORTED_MODELS = frozenset({"mock"})


def list_available_synthesis() -> list[str]:
    return list(SYNTHESIS_PROVIDERS)


__all__ = [
    "SYNTHESIS_PROVIDERS",
    "SUPPORTED_MODELS",
    "list_available_synthesis",
]
