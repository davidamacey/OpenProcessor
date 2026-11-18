"""One served text for a detector: `<name>@<version>`, or the bare name when there is no version."""

from __future__ import annotations


def detector_id(name: str, version: str | None) -> str:
    """The served id of a detector; a name or version never contains `@`."""
    return f'{name}@{version}' if version else name


def parse_detector_id(text: str) -> tuple[str, str | None]:
    """`(name, version)` of a served id, split at the last `@`; no `@` gives `(text, None)`."""
    name, sep, version = text.rpartition('@')
    return (name, version) if sep and name and version else (text, None)


__all__ = ['detector_id', 'parse_detector_id']
