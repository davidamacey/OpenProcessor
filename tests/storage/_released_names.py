"""The names the plate text feature had when the released revisions ran (renamed by 0076, and by 0082 to the privacy row).

A released revision renders the names it created: ``0020`` the table ``identity_text_policies``, ``0036`` its
trigger, ``0019`` the erasure subject kind. The plans of the tests that check those revisions are written for the
database as it is at the head, so each such test maps a plan back to the names of its revision with
:func:`as_released`. This module and the tests of revisions ``0058`` and ``0059`` are the only test files that spell
the old names (the final scan of the rename lists them).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


RELEASED = {
    'privacy_policies': 'identity_text_policies',
    'privacy_policies_updated_by': 'identity_text_policies_updated_by',
    'pk_privacy_policies': 'pk_identity_text_policies',
    'ck_privacy_policies_plate_mode': 'ck_identity_text_policies_mode',
    'ck_privacy_policies_raw_retention_days': 'ck_identity_text_policies_raw_retention_days',
    'p_privacy_policies_project': 'p_identity_text_policies_project',
    'plate_text': 'identity_text',
}

# the two analyser kinds of the plate reading as v0.7.0 shipped them (0076 renamed them to ``plate_boxes``, ``plate_read``);
# kept apart from RELEASED because the head's plans of other tests hold the new names in lists it must not map
RELEASED_PLATE_ANALYSERS = ('identity_text_boxes', 'identity_text_read')


def as_released(value: Any) -> Any:
    """``value`` with every name of the plan that 0076 renamed put back to the released one (strings that are
    exactly a name, in lists, tuples, sets and dicts, keys and values alike)."""
    if isinstance(value, str):
        return RELEASED.get(value, value)
    if isinstance(value, dict):
        return {as_released(k): as_released(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return type(value)(as_released(v) for v in value)
    return value


def as_head(value: str) -> str:
    """The head's name for a released one (the inverse of :func:`as_released` on a single name)."""
    return {old: new for new, old in RELEASED.items()}.get(value, value)


VERSIONS = Path(__file__).resolve().parents[2] / 'src' / 'db' / 'migrations' / 'versions'


def revision_named(number: str) -> str:
    """The id of the one revision whose file starts with ``number`` (``0059``), so a test of the revision after it
    need not spell an id that carries a name 0076 retired."""
    found = sorted(path.stem for path in VERSIONS.glob(f'{number}_*.py'))
    assert len(found) == 1, (number, found)
    return found[0]
