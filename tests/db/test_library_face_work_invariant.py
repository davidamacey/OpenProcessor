"""Every path that adds a photo to a library writes its face ledger rows in the same transaction
(INTERFACE section 7, the M7 ruling as amended for videos): a still gets ``face_detector`` and
``face_grouping``, a video gets ``face_detector`` and its ``face_grouping`` row when its analysis
finishes, so the hidden set of a person rule names every photo not yet checked for faces through the
open rows of the ledger and never reads the library for a missing one. The paths are pinned offline by
``tests/library/test_library_photo_writers.py``:

- library ingest (``commit_group`` -> ``store_new_photos``), with and without the engine's library
  answer;
- the shared insert itself, as combine's page step calls it (``store_new_photos``);
- combine and send to project into a library are refused (``require_existing_target``).

Pending the wave run: ``.venv/bin/python -m pytest -m db tests/db/test_library_face_work_invariant.py
-q --no-cov``.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from curation.ingest_fakes import bound_recipe
from sqlalchemy import text

from src.config import DetectionProfile
from src.config.project_context import bind_project
from src.core.exceptions import RequestRejectedError
from src.db.repos.embedding_spaces import list_spaces
from src.db.repos.photos import NewPhoto
from src.db.session import async_session_factory, deployment_tx, project_tx
from src.domain.content_ref import ContentRef
from src.domain.embedding_spaces import Role, Target
from src.domain.embedding_state import EMBEDDED
from src.domain.fold_state import FoldSettings
from src.domain.results import DEFAULT_PRECEDENCE
from src.services.curation import ingest_index
from src.services.curation.ingest_index import (
    ImageContext,
    PreparedImage,
    commit_group,
    store_new_photos,
)
from src.services.curation.ingest_library import LibraryAnswer
from src.services.curation.ingest_policy import EmbeddingPolicy, IngestPolicy
from src.services.curation.item_doc import DetectedItem
from src.services.near_duplicates.content_key import content_image_id
from src.services.projects.combine.target import require_existing_target
from src.services.projects.registry import ProjectRegistry, set_project_registry
from src.services.record.apply import FoldContext
from tests.projects.conftest import aseed_project


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry')]

DETECTOR = ('det-a', '1')
CONTEXT = FoldContext(FoldSettings(DETECTOR[0], DEFAULT_PRECEDENCE), lambda _readings: None)

# The stills of the library missing either face row (the primary key of analysis_ledger per photo); a video
# has only its detector row until its analysis finishes.
_MISSING = text(
    "SELECT count(*) FROM photos p WHERE p.project_id = :p AND p.media_kind = 'photo' "
    'AND (SELECT count(*) FROM analysis_ledger l '
    "WHERE l.photo_key = p.photo_key AND l.kind IN ('face_detector', 'face_grouping')) < 2"
)
_ROWS = text(
    'SELECT l.kind, l.state, count(*) FROM analysis_ledger l JOIN photos p USING (photo_key) '
    "WHERE p.project_id = :p AND l.kind IN ('face_detector', 'face_grouping') GROUP BY 1, 2"
)


def _service() -> Any:
    async def location_policy() -> str:
        return 'drop'

    return SimpleNamespace(
        profile=DetectionProfile(
            name='primary',
            detector_model=DETECTOR[0],
            detector_version=DETECTOR[1],
            assigns_class=True,
            input_size=640,
            confidence_floor=0.25,
        ),
        later_profiles=(),
        suppression={},
        policy=IngestPolicy(embedding=EmbeddingPolicy(mode='all')),
        location_policy=location_policy,
        recipe=bound_recipe(),
    )


def _prepared(seed: str, dims: dict[Target, int], library: LibraryAnswer | None) -> PreparedImage:
    """One decoded library photo with one detected car; ``library`` is the engine's face and text
    answer (``None``: the frame carried none)."""
    content = ContentRef.of_bytes(f'face-work-{seed}'.encode())
    item = DetectedItem(
        bbox_pixel=(10.0, 10.0, 50.0, 60.0),
        score=0.9,
        class_id=1,
        class_name='car',
        box_detector=DETECTOR[0],
        box_detector_version=DETECTOR[1],
    )
    item.pe_embedding = np.full(dims[Target.ITEM], 0.5, np.float32)
    item.embedding_state = EMBEDDED
    ctx = ImageContext(
        image_id=content_image_id(content.imohash),
        image_path=f'/p/{seed}.jpg',
        created=True,
        width=400,
        height=300,
        imohash=content.imohash,
        content=content,
        source='upload',
        gpu_frame=cast(
            'Any',
            SimpleNamespace(
                frame=1,
                storage_key=f'up/{seed}.jpg',
                photo_size=(400, 300),
                grid_key='grid.jpg',
                thumbhash=b'th',
                library=library,
            ),
        ),
        decode_route='gpu',
    )
    return PreparedImage(
        ctx,
        [item],
        [uuid.uuid4().hex],
        [[0.1, 0.1, 0.2, 0.2]],
        100.0,
        [50.0],
        np.ones(dims[Target.FRAME], np.float32),
        [],
    )


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A library made as a real one is (its spaces and vector tables), bound."""

    async def _context(_session: Any, _project: Any) -> FoldContext:
        return CONTEXT

    monkeypatch.setattr(ingest_index, 'fold_context', _context)

    async def _make() -> Any:
        record = await aseed_project(
            f'facework{uuid.uuid4().hex[:8]}', vector_tables=True, kind='library'
        )
        async with async_session_factory()() as session, deployment_tx(session, 'dims'):
            spaces = await list_spaces(session, record.id, live_only=True)
        return record, {s.target: s.dim for s in spaces if s.role is Role.PRIMARY}

    record, dims = asyncio.run(_make())
    registry = ProjectRegistry()
    set_project_registry(registry)
    asyncio.run(registry.ensure_fresh())
    with bind_project(record):
        yield SimpleNamespace(record=record, dims=dims)


async def _read(statement: Any, project: uuid.UUID) -> list[Any]:
    async with async_session_factory()() as session, project_tx(session, project):
        return list((await session.execute(statement, {'p': project})).all())


async def _shared_insert(record: Any) -> None:
    photo = NewPhoto(uuid.uuid4().hex, os.urandom(16), os.urandom(32), 'p/shared.jpg', 10, 4, 3, 1, 'gpu', 'upload')  # fmt: skip
    async with async_session_factory()() as session, project_tx(session, record.id):
        answer = await store_new_photos(session, record.id, record.lock_key or 0, [photo])
    assert answer.stored


def test_a_library_ingest_leaves_both_face_rows_for_every_new_photo(library: Any) -> None:
    skipped = LibraryAnswer(None, None, 'skipped', None)
    outcomes = asyncio.run(
        commit_group(
            _service(),
            [_prepared('answered', library.dims, skipped), _prepared('bare', library.dims, None)],
        )
    )
    assert [o.result.status for o in outcomes] == ['success', 'success']
    rows = asyncio.run(_read(_ROWS, library.record.id))
    assert sorted((k, s, n) for k, s, n in rows) == [
        ('face_detector', 'pending', 1),
        ('face_detector', 'skipped', 1),
        # a photo whose faces were switched off has nothing for the people service to place: its row is closed
        # (``skipped``, ``stage_off``), so a library with faces off is idle
        ('face_grouping', 'pending', 1),
        ('face_grouping', 'skipped', 1),
    ]


def test_no_write_path_leaves_a_library_photo_without_its_face_rows(library: Any) -> None:
    asyncio.run(commit_group(_service(), [_prepared('one', library.dims, None)]))
    asyncio.run(_shared_insert(library.record))
    with pytest.raises(RequestRejectedError) as refused:
        asyncio.run(require_existing_target(library.record.slug))
    assert refused.value.detail['error'] == 'target_is_library'
    [(photos,)] = asyncio.run(_read(text('SELECT count(*) FROM photos WHERE project_id = :p'), library.record.id))  # fmt: skip
    [(missing,)] = asyncio.run(_read(_MISSING, library.record.id))
    assert (photos, missing) == (2, 0)


def test_a_registered_video_leaves_its_detector_and_analysis_rows_pending_and_no_grouping_row(
    library: Any,
) -> None:
    """The registration of a video goes through the same insert: the video is a library photo of kind
    ``video`` with a state of that kind, its facts, its capture row, and ``face_detector`` and ``video_analysis``
    ledger rows ``pending``; its ``face_grouping`` row comes when its analysis finishes (D-F2-2)."""
    from datetime import UTC, datetime

    from src.db.repos.library_videos import NewVideo
    from src.domain.capture_metadata import CaptureMetadata
    from src.services.library.video.register import VideoToRegister, register_videos

    content = ContentRef.of_bytes(b'face-work-clip')
    row = NewVideo(
        content_key='source/media/clip.mp4', path='source/media/clip.mp4', size_bytes=content.size,
        duration_s=12.5, codec='avc1', width=1920, height=1080, capture=None, has_track=False,
        start_utc=datetime(2023, 10, 10, tzinfo=UTC), end_utc=None, container='mov',
        codec_string='avc1.640028', audio_codec=None, bit_depth=8, transfer=None,
        frame_rate=30.0, rotation_deg=0, start_offset_s=None, tracks_reader='t',
    )  # fmt: skip

    async def _register() -> list[Any]:
        async with async_session_factory()() as session, project_tx(session, library.record.id):
            return await register_videos(
                session,
                library.record.id,
                library.record.lock_key or 0,
                [
                    VideoToRegister(
                        row.path, '/m/clip.mp4', row, CaptureMetadata(exif_status='ok'), content
                    )
                ],
                source='test',
                policy='store',
            )

    [answer] = asyncio.run(_register())
    assert answer.outcome == 'registered'
    states = asyncio.run(
        _read(
            text(
                'SELECT l.kind, l.state FROM analysis_ledger l JOIN photos p USING (photo_key) '
                'WHERE p.project_id = :p ORDER BY l.kind'
            ),
            library.record.id,
        )
    )
    assert [(k, s) for k, s in states if k != 'capture_parser'] == [
        ('face_detector', 'pending'),
        ('video_analysis', 'pending'),
    ]
    [(kind, state_kind, facts)] = asyncio.run(
        _read(
            text(
                'SELECT p.media_kind, s.media_kind, (SELECT count(*) FROM library_videos v '
                'WHERE v.photo_key = p.photo_key) FROM photos p JOIN photo_state s USING (photo_key) '
                'WHERE p.project_id = :p'
            ),
            library.record.id,
        )
    )
    assert (kind, state_kind, facts) == ('video', 'video', 1)


def test_an_unanalysed_video_is_still_refused_by_a_person_rule_and_is_no_missing_still(
    library: Any,
) -> None:
    """The fail-closed half of the video rule: with no grouping row, the video's open ``face_detector`` row
    keeps the fail-closed test (``unprocessed()``) true, and ``_MISSING`` is about stills only."""
    from datetime import UTC, datetime

    from src.db.queries.item_filter.scope import Binder
    from src.db.queries.library_filter.exclusions import ExclusionSql
    from src.db.queries.library_filter.objects import LibraryScope
    from src.db.repos.library_videos import NewVideo
    from src.domain.capture_metadata import CaptureMetadata
    from src.services.library.video.register import VideoToRegister, register_videos

    content = ContentRef.of_bytes(b'face-work-clip-closed')
    row = NewVideo(
        content_key='source/media/closed.mp4', path='source/media/closed.mp4', size_bytes=content.size,
        duration_s=5.0, codec='avc1', width=1280, height=720, capture=None, has_track=False,
        start_utc=datetime(2023, 10, 10, tzinfo=UTC), end_utc=None, container='mov',
        codec_string='avc1.640028', audio_codec=None, bit_depth=8, transfer=None,
        frame_rate=30.0, rotation_deg=0, start_offset_s=None, tracks_reader='t',
    )  # fmt: skip

    async def _register() -> None:
        async with async_session_factory()() as session, project_tx(session, library.record.id):
            await register_videos(
                session,
                library.record.id,
                library.record.lock_key or 0,
                [
                    VideoToRegister(
                        row.path, '/m/closed.mp4', row, CaptureMetadata(exif_status='ok'), content
                    )
                ],
                source='test',
                policy='store',
            )

    asyncio.run(_register())
    unprocessed = ExclusionSql(LibraryScope(project_id=library.record.id), Binder()).unprocessed()
    refused_sql = text(
        'SELECT count(*) FROM photo_state s WHERE s.project_id = :p AND ' + unprocessed
    )  # nosec B608  constant fragment
    [(refused,)] = asyncio.run(_read(refused_sql, library.record.id))
    assert refused == 1
    [(missing,)] = asyncio.run(_read(_MISSING, library.record.id))
    assert missing == 0


def test_forgetting_a_ledger_kind_deletes_that_kind_of_those_photos_only(library: Any) -> None:
    """The statement of a re-analysis (``forget_ledger``): the named kind of the named photos goes, every
    other row stays."""
    from src.db.repos.analysers import forget_ledger

    asyncio.run(
        commit_group(
            _service(),
            [_prepared('forget-a', library.dims, None), _prepared('forget-b', library.dims, None)],
        )
    )
    keys = [r[0] for r in asyncio.run(_read(text('SELECT photo_key FROM photos WHERE project_id = :p ORDER BY 1'), library.record.id))]  # fmt: skip

    async def forget() -> int:
        async with async_session_factory()() as session, project_tx(session, library.record.id):
            return await forget_ledger(session, library.record.id, keys[:1], 'face_grouping')

    assert asyncio.run(forget()) == 1
    rows = asyncio.run(_read(_ROWS, library.record.id))
    assert sorted((k, s, n) for k, s, n in rows) == [
        ('face_detector', 'pending', 2),
        ('face_grouping', 'pending', 1),
    ]
