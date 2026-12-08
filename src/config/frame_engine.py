"""The one limit of the frame engine the API names to a person: the largest file it reads.

The engine (``engine/crates/frame_engine``) reads ``OP_FRAME_ENGINE_MAX_MESSAGE_MIB`` (default 256) and answers
``too_large`` for a file above it. ``.env`` reaches the engine and the API alike (both services load it),
so the API reads the same variable to say the number in a refusal; the default is the engine's own
(``Settings::default`` in ``engine/crates/frame_engine/src/settings.rs``), and a test keeps the two equal.
"""

from __future__ import annotations

from typing import Final

from src.config.env import env_int


MAX_MESSAGE_MIB_VAR: Final = 'OP_FRAME_ENGINE_MAX_MESSAGE_MIB'
MAX_MESSAGE_MIB_DEFAULT: Final = 256
MAX_MESSAGE_MIB_LIMITS: Final = (1, 2047)
"""The range the engine accepts for the variable (its own check refuses the start outside it)."""


def max_message_mib() -> int:
    """The largest file, in MiB, the frame engine reads."""
    low, high = MAX_MESSAGE_MIB_LIMITS
    return env_int(MAX_MESSAGE_MIB_VAR, MAX_MESSAGE_MIB_DEFAULT, minimum=low, maximum=high)
