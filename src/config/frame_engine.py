"""The frame engine as the API addresses it: its gRPC address, and the one limit it names to a person (the largest file the engine reads).

The address lives here, not in ``src.clients.frame_engine``, so a caller that carries no web stack (the trainer
image, the bake-off, the model resolver) can reach it.

The engine (``engine/crates/frame_engine``) reads ``OP_FRAME_ENGINE_MAX_MESSAGE_MIB`` (default 256) and answers
``too_large`` for a file above it. ``.env`` reaches the engine and the API alike (both services load it),
so the API reads the same variable to say the number in a refusal; the default is the engine's own
(``Settings::default`` in ``engine/crates/frame_engine/src/settings.rs``), and a test keeps the two equal.
"""

from __future__ import annotations

from typing import Final

from src.config.env import env_int, env_str


URL_VAR: Final = 'OP_FRAME_ENGINE_URL'
URL_DEFAULT: Final = 'frame-engine:8001'


def frame_engine_url() -> str:
    """The engine's gRPC address (``host:port``); read at call time."""
    return env_str(URL_VAR, URL_DEFAULT)


MAX_MESSAGE_MIB_VAR: Final = 'OP_FRAME_ENGINE_MAX_MESSAGE_MIB'
MAX_MESSAGE_MIB_DEFAULT: Final = 256
MAX_MESSAGE_MIB_LIMITS: Final = (1, 2047)
"""The range the engine accepts for the variable (its own check refuses the start outside it)."""


def max_message_mib() -> int:
    """The largest file, in MiB, the frame engine reads."""
    low, high = MAX_MESSAGE_MIB_LIMITS
    return env_int(MAX_MESSAGE_MIB_VAR, MAX_MESSAGE_MIB_DEFAULT, minimum=low, maximum=high)
