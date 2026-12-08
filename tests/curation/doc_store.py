"""Plain item documents per index name, for the worlds that keep what a loop wrote (no search service)."""

from __future__ import annotations

from typing import Any


class DocStore:
    """``store[index][doc_id]`` is a document dict; ``docs(index)`` is that index's dict, created on first use."""

    def __init__(self, indexes: dict[str, dict[str, dict[str, Any]]] | None = None) -> None:
        self.store: dict[str, dict[str, dict[str, Any]]] = {
            name: dict(docs) for name, docs in (indexes or {}).items()
        }

    def docs(self, index: str) -> dict[str, dict[str, Any]]:
        return self.store.setdefault(index, {})
