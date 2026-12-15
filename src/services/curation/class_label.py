"""The class a loop run carries to the members of a node: the registry's id and spelling, and the writer tag."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ItemLabel:
    """The class an auto-label loop run propagates, and the ``writer`` its opinions are stamped with."""

    class_id: int
    class_name: str
    writer: str


__all__ = ['ItemLabel']
