"""What a 503 of the ingest routes says about the model it could not load, for the command-line clients."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    import httpx


def _load_failed(response: httpx.Response) -> dict[str, Any] | None:
    if response.status_code != 503:
        return None
    try:
        body = response.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) and isinstance(body.get('load_failed'), dict) else None


def model_is_broken(response: httpx.Response) -> bool:
    """Whether the server tried to load a model and it does not load: waiting does not bring it. A card without
    room is not this, the model loads once something else leaves the card."""
    body = _load_failed(response)
    return body is not None and not body['load_failed'].get('card_full')


def load_failure_words(response: httpx.Response) -> str:
    """The server's sentence about the model that did not load; empty when the answer is about anything else."""
    body = _load_failed(response)
    return '' if body is None else str(body.get('detail') or '')
