"""The write paths that add a photo to a project, pinned (INTERFACE section 7, the M7 ruling).

Every path that adds a photo to a LIBRARY writes the photo's ``face_detector`` and ``face_grouping``
ledger rows in the same transaction: ``store_new_photos`` does so for a bound library, so the
hidden set of a person rule finds every photo not yet checked for faces through the open rows of
the ledger and never reads the library for a row that is not there. A new caller of
``insert_photos`` (the catalogue insert) or of ``store_new_photos`` fails here until it is listed
with the reason it keeps that invariant, and a DB case of
``tests/db/test_library_face_work_invariant.py`` covers it.
"""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

#: The callers of the catalogue insert, and why each keeps the invariant.
INSERT_PHOTOS_CALLERS = {
    # the shared insert of ingest and combine: writes both face rows pending for a library
    ('src/services/curation/ingest_index.py', 'store_new_photos'),
    # the live harness seeds a labelling workspace, never a library (docker/test/README.md)
    ('scripts/curation/seed_live_harness.py', '_store_photos'),
}

#: The callers of the shared insert: library ingest, combine (whose target is never a library:
#: ``require_existing_target`` refuses one 422 ``target_is_library``) and the registration of videos
#: (``media_kind = 'video'``), which writes the ``video_analysis`` row ``pending`` beside the two face rows.
STORE_NEW_PHOTOS_CALLERS = {
    ('src/services/curation/ingest_index.py', '_insert_new'),
    ('src/services/library/video/register.py', 'register_videos'),
    ('src/services/projects/combine/record_copy.py', '_store_photos'),
}


def _callers(name: str) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for top in ('src', 'scripts'):
        for path in sorted((ROOT / top).rglob('*.py')):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for fn in ast.walk(tree):
                if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
                    continue
                for node in ast.walk(fn):
                    if isinstance(node, ast.Call) and _named(node.func) == name:
                        found.add((path.relative_to(ROOT).as_posix(), fn.name))
    return found


def _named(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def test_the_callers_of_the_catalogue_insert_are_the_listed_ones() -> None:
    assert _callers('insert_photos') == INSERT_PHOTOS_CALLERS


def test_the_callers_of_the_shared_photo_insert_are_the_listed_ones() -> None:
    assert _callers('store_new_photos') == STORE_NEW_PHOTOS_CALLERS
