"""The write paths that add a photo to a project, pinned (INTERFACE section 7, the M7 ruling).

Every path that adds a photo to a LIBRARY writes the photo's ``face_detector`` ledger row, and a still its
``face_grouping`` row too (a video's comes when its analysis finishes), in the same transaction:
``store_new_photos`` does so for a bound library, so the
hidden set of a person rule finds every photo not yet checked for faces through the open rows of
the ledger and never reads the library for a row that is not there. A new caller of
``insert_photos`` (the catalogue insert) or of ``store_new_photos`` fails here until it is listed
with the reason it keeps that invariant, and a DB case of
``tests/db/test_library_face_work_invariant.py`` covers it.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
from _scan import parsed, spelling

from src.services.curation import ingest_library
from tests._fake_args import fake_session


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


#: The one writer of a stored photo's content columns: a folder file edited in place rewrites its photo here, under the
#: folder-key lock and the photo lock, and clears what the old pixels made first
#: (``docs/design/changed_file_same_photo_plan.md`` section 6).
UPDATE_PHOTO_CONTENTS_CALLERS = {('src/services/curation/ingest_refresh.py', 'refresh_rows')}


def _callers(name: str) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    # a call names the function, so only the files that spell it can hold one
    for path in spelling(name, ROOT / 'src', ROOT / 'scripts'):
        for fn in ast.walk(parsed(path)):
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


def test_the_content_of_a_stored_photo_has_one_writer() -> None:
    assert _callers('update_photo_contents') == UPDATE_PHOTO_CONTENTS_CALLERS


@pytest.mark.asyncio
async def test_a_video_gets_its_detector_row_only_and_a_still_gets_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def detector(_session: Any, _spec: Any) -> int:
        return 11

    async def grouping(_session: Any) -> int:
        return 22

    monkeypatch.setattr(ingest_library, 'face_detector_analyser', detector)
    monkeypatch.setattr(ingest_library, 'face_grouping_analyser', grouping)
    entries = await ingest_library.pending_face_work(fake_session(), {7: 'photo', 9: 'video'})
    assert [(e.photo_key, e.kind, e.analyser_id, e.state) for e in entries] == [
        (7, 'face_detector', 11, 'pending'),
        (7, 'face_grouping', 22, 'pending'),
        (9, 'face_detector', 11, 'pending'),
    ]
    assert await ingest_library.pending_face_work(fake_session(), {}) == []
