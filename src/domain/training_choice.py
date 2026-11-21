"""Which detectors' objects are part of a project's training set: the choice and its stored form.

A detector is a name and a version (two versions of one model are two detectors, two switches).
The choice stores the detectors that are switched OFF; a project that never chose has none off, so
every detector is in. The version is ``''`` for a detector with no version, the spelling
``analysers.version`` uses, so a comparison in SQL needs no ``coalesce``.

Fail closed: a stored document that does not parse is :class:`TrainingChoiceInvalidError`, never
read as "every detector in" (that would export objects the person switched off).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.domain.detector_ids import detector_id, parse_detector_id


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

EXCLUDED_KEY = 'excluded_detectors'


class TrainingChoiceInvalidError(ValueError):
    """The stored training-set choice is not a document this code wrote."""


@dataclass(frozen=True)
class DetectorRef:
    """One detector: its served ``id``, its ``name`` and its ``version`` (``''`` for none)."""

    id: str
    name: str
    version: str


@dataclass(frozen=True)
class TrainingChoice:
    """The saved choice: the settings ``revision`` it was read at and the detectors switched off."""

    revision: int
    excluded: tuple[DetectorRef, ...]


def detector_ref(text: str) -> DetectorRef:
    """The detector a served id names (``name@version``, or the bare name for none)."""
    name, version = parse_detector_id(text)
    version = version or ''
    return DetectorRef(detector_id(name, version), name, version)


def choice_document(excluded: Sequence[DetectorRef]) -> dict[str, Any]:
    """The stored form of the switched-off detectors: sorted by id, each id once."""
    unique = {ref.id: ref for ref in excluded}
    return {
        EXCLUDED_KEY: [
            {'id': ref.id, 'name': ref.name, 'version': ref.version}
            for ref in sorted(unique.values(), key=lambda ref: ref.id)
        ]
    }


def _ref_from_entry(entry: object) -> DetectorRef:
    if not isinstance(entry, dict):
        msg = f'a detector entry is not an object: {entry!r}'
        raise TrainingChoiceInvalidError(msg)
    id_, name, version = entry.get('id'), entry.get('name'), entry.get('version')
    if not (isinstance(id_, str) and isinstance(name, str) and isinstance(version, str)):
        msg = f'a detector entry needs text id, name and version: {entry!r}'
        raise TrainingChoiceInvalidError(msg)
    if not name or id_ != detector_id(name, version):
        msg = f"a detector entry's id does not match its name and version: {entry!r}"
        raise TrainingChoiceInvalidError(msg)
    return DetectorRef(id_, name, version)


def choice_from_document(document: Mapping[str, Any] | None, revision: int) -> TrainingChoice:
    """The choice a stored ``document`` holds at ``revision``; ``None`` or a document without the
    key is every detector in. Anything else that does not parse raises."""
    if document is None:
        return TrainingChoice(revision, ())
    if not isinstance(document, dict):
        msg = f'the training-set choice is not an object: {document!r}'
        raise TrainingChoiceInvalidError(msg)
    if EXCLUDED_KEY not in document:
        return TrainingChoice(revision, ())
    entries = document[EXCLUDED_KEY]
    if not isinstance(entries, list):
        msg = f'{EXCLUDED_KEY} is not a list: {entries!r}'
        raise TrainingChoiceInvalidError(msg)
    return TrainingChoice(revision, tuple(_ref_from_entry(entry) for entry in entries))


__all__ = [
    'DetectorRef',
    'TrainingChoice',
    'TrainingChoiceInvalidError',
    'choice_document',
    'choice_from_document',
    'detector_ref',
]
