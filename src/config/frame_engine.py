"""The frame engine as the API addresses it: its gRPC address, the time a connection attempt of the API's gRPC channels gets, and the one limit it names to a person (the largest file the engine reads).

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


CONNECT_TIMEOUT_MS: Final = 10_000
"""How long one connection attempt gets, on every gRPC channel of the API to the frame engine, a model
server and the video engine. It goes in as ``grpc.min_reconnect_backoff_ms``, which despite its name is
NOT a delay between attempts: it is gRPC's ``MIN_CONNECT_TIMEOUT``, the time one attempt is given to
complete (https://github.com/grpc/grpc/blob/master/doc/connection-backoff.md, default 20 s). Do not lower
it to make reconnects faster; the delay between attempts is the initial and maximum reconnect backoff.
At 250 a healthy server that was slower than that to accept answered ``UNAVAILABLE`` to a call whatever
the call's deadline. A call still ends at its own deadline. It equals the Rust client's dial timeout,
``CONNECT_TIMEOUT`` in ``engine/crates/op_engine_client/src/settings.rs``, and a test keeps the two equal."""

ENGINE_CARD_VAR: Final = 'FRAME_ENGINE_GPU_ID'


def card_position(variable: str = ENGINE_CARD_VAR) -> int:
    """The first host card number a ``*_GPU_ID`` variable names (``0``, the compose default, when unset).

    Compare it only with another host number: a container numbers its own cards from 0, so it never finds a
    ``gpu_devices`` row. The engine names its own card (``src.services.models.server_status.EngineCard``)."""
    first = env_str(variable, '0').split(',')[0].strip()
    return int(first) if first.isdigit() else 0


MAX_MESSAGE_MIB_VAR: Final = 'OP_FRAME_ENGINE_MAX_MESSAGE_MIB'
MAX_MESSAGE_MIB_DEFAULT: Final = 256
MAX_MESSAGE_MIB_LIMITS: Final = (1, 2047)
"""The range the engine accepts for the variable (its own check refuses the start outside it)."""


def max_message_mib() -> int:
    """The largest file, in MiB, the frame engine reads."""
    low, high = MAX_MESSAGE_MIB_LIMITS
    return env_int(MAX_MESSAGE_MIB_VAR, MAX_MESSAGE_MIB_DEFAULT, minimum=low, maximum=high)


METRICS_PORT_VAR: Final = 'OP_FRAME_ENGINE_METRICS_PORT'
METRICS_PORT_DEFAULT: Final = 8002
"""The engine's metrics port (``Settings::default`` in ``settings.rs``; a test keeps the two equal)."""
ENGINES_NEEDED_PATH: Final = '/engines/needed'
"""Where the engine's metrics port answers the engines a model needs (``needed::NEEDED_PATH``)."""


def engines_needed_url() -> str:
    """The URL of the running engine's ``engines needed`` answer: the host of :func:`frame_engine_url` and the
    engine's metrics port (``.env`` reaches both services, so both read the same variable)."""
    host = frame_engine_url().rsplit(':', 1)[0]
    port = env_int(METRICS_PORT_VAR, METRICS_PORT_DEFAULT, minimum=1, maximum=65_535)
    return f'http://{host}:{port}{ENGINES_NEEDED_PATH}'
