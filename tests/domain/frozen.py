"""Assigning an attribute by name, for tests that prove a frozen type refuses the write."""

from __future__ import annotations


def assign(obj: object, name: str, value: object) -> None:
    setattr(obj, name, value)
