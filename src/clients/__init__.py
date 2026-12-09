"""
Client modules for external services.

Provides the unified interface for Triton Inference Server.

Triton Clients:
- ModelClient: Unified client for all inference pipelines
- ModelClientManager: Connection pool manager (from model_client_manager)

The names below load on first access (PEP 562), so a light submodule such as
``src.clients.task_queue`` can be imported without pulling in the Triton
clients (and torch with them) that the job runtime's worker children must not carry.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from src.clients.model_client import ModelClient
    from src.clients.model_client_manager import ModelClientManager

_LAZY = {
    'ModelClient': 'src.clients.model_client',
    'ModelClientManager': 'src.clients.model_client_manager',
}


def __getattr__(name: str) -> Any:
    try:
        module = _LAZY[name]
    except KeyError:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}') from None
    return getattr(importlib.import_module(module), name)


__all__ = [
    # Unified Triton client (NEW)
    'ModelClient',
    'ModelClientManager',
]
