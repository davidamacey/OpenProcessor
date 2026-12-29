"""``attach`` on a real database (15c S1a-ii, 15a section 3.4; pending the wave run).

Pending the wave run (needs PostgreSQL 18 with the 0012 schema and the ``op_vector`` role):
``.venv/bin/python -m pytest -m db tests/db/test_attach.py -q --no-cov``; every test passes.

An object found on a photo becomes an item with its detection row; a photo folded with no object
deletes the item that lost its last detection together with its item vector and, by its boxes, its
box-space vectors (the vectors have no foreign key, so attach deletes them in the same transaction).
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from src.db import vector_ddl
from src.db.repos import classes
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.embedding_spaces import list_spaces
from src.db.repos.photos import NewPhoto, insert_photos
from src.db.repos.vectors import VectorRow, box_keys_of_items, insert_vectors
from src.db.session import async_session_factory, project_tx
from src.domain import claim_builders
from src.domain.claim_builders import ItemView
from src.domain.embedding_spaces import Role, Target
from src.domain.fold_state import FoldSettings
from src.domain.results import DEFAULT_PRECEDENCE
from src.services.record.apply import FoldContext, apply
from src.services.record.attach import FoundObject, attach
from tests.projects.conftest import aseed_project


if TYPE_CHECKING:
    from src.domain.claims import ClaimDraft


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry')]

CONTEXT = FoldContext(FoldSettings('det', DEFAULT_PRECEDENCE), lambda _readings: None)
BOX = (0.1, 0.1, 0.4, 0.4)


def _detection(analyser: int) -> dict[str, Any]:
    return {
        'analyser_id': analyser,
        'bbox': list(BOX),
        'class_name': 'car',
        'class_id': None,
        'confidence': 0.9,
        'proposal_name': None,
        'blur_lap_var': None,
        'blur_lap_ratio': None,
        'blur_full_var': None,
        'prompt': None,
        'mask_polygon': None,
        'keypoints': None,
    }


def _photo() -> NewPhoto:
    return NewPhoto(
        image_id=uuid.uuid4().hex,
        imohash=uuid.uuid4().bytes,
        content_sha256=uuid.uuid4().bytes * 2,
        storage_key='up/a.jpg',
        size_bytes=10,
        width=400,
        height=300,
        frame=1,
        decode_route='gpu',
        source='test',
    )


async def _scalar(session: Any, sql: str, **params: Any) -> Any:
    return (await session.execute(text(sql), params)).scalar_one()


def test_an_object_found_on_a_photo_is_an_item_with_its_detection_and_a_second_run_adds_none() -> (
    None
):
    async def _run() -> Any:
        record = await aseed_project(f'att{uuid.uuid4().hex[:8]}', vector_tables=True)
        async with async_session_factory()() as session, project_tx(session, record.id):
            analyser = await get_or_create_analyser(
                session, kind='detector', name='det', version='1', params={}
            )
            [photo_key] = (await insert_photos(session, record.id, [_photo()])).values()
            crop = uuid.uuid4().hex
            found = {photo_key: [FoundObject(crop, BOX, _detection(analyser))]}
            first = await attach(
                session, record.id, [photo_key], found, CONTEXT, lock_key=record.lock_key
            )
            second = await attach(
                session, record.id, [photo_key], found, CONTEXT, lock_key=record.lock_key
            )
            rows = await _scalar(
                session, 'SELECT count(*) FROM items WHERE photo_key = :p', p=photo_key
            )
            detections = await _scalar(
                session, 'SELECT count(*) FROM detections WHERE photo_key = :p', p=photo_key
            )
            return first, second, crop, rows, detections

    first, second, crop, rows, detections = asyncio.run(_run())
    assert first.item_ids == {crop: crop}
    assert len(first.created) == 1
    assert second.created == ()
    assert (rows, detections) == (1, 1)


def test_an_item_that_lost_its_last_detection_goes_with_its_item_and_box_vectors() -> None:
    async def _run() -> Any:
        record = await aseed_project(f'att{uuid.uuid4().hex[:8]}', vector_tables=True)
        lock_key = record.lock_key
        async with async_session_factory()() as session, project_tx(session, record.id):
            spaces = await list_spaces(session, record.id, live_only=True)
            primary = {s.target: s for s in spaces if s.role is Role.PRIMARY}
            analyser = await get_or_create_analyser(
                session, kind='detector', name='det', version='1', params={}
            )
            region = await get_or_create_analyser(
                session, kind='region_stage', name='rs', version='1', params={}
            )
            [photo_key] = (await insert_photos(session, record.id, [_photo()])).values()
            crop = uuid.uuid4().hex
            box_row = {
                'box_id': 'b1',
                'analyser_id': region,
                'region_seq': 1,
                'bbox': [0.2, 0.2, 0.3, 0.3],
                'state': 'accepted',
                'score': 0.9,
                'detector': 'det',
                'detector_version': '1',
                'source': 'detector',
            }
            found = {
                photo_key: [
                    FoundObject(crop, BOX, _detection(analyser), {'region_boxes': [box_row]})
                ]
            }
            made = await attach(session, record.id, [photo_key], found, CONTEXT, lock_key=lock_key)
            [item_key] = made.created
            [box_key] = (await box_keys_of_items(session, [item_key])).values()
            item_dim, box_dim = primary[Target.ITEM].dim, primary[Target.BOX].dim
            await insert_vectors(
                session, record.id, lock_key, primary[Target.ITEM],
                [VectorRow(item_key, [0.5] * item_dim)],
            )  # fmt: skip
            await insert_vectors(
                session, record.id, lock_key, primary[Target.BOX],
                [VectorRow(box_key, [0.5] * box_dim)],
            )  # fmt: skip
            item_table = vector_ddl.qualified_of(lock_key, primary[Target.ITEM])
            box_table = vector_ddl.qualified_of(lock_key, primary[Target.BOX])
            before = (
                await _scalar(session, f'SELECT count(*) FROM {item_table}'),
                await _scalar(session, f'SELECT count(*) FROM {box_table}'),
            )
            # a re-detect removes the rows it replaces before attach (attach.py, module docstring)
            await session.execute(
                text('DELETE FROM detections WHERE photo_key = :p'), {'p': photo_key}
            )
            gone = await attach(session, record.id, [photo_key], {}, CONTEXT, lock_key=lock_key)
            after = (
                await _scalar(session, f'SELECT count(*) FROM {item_table}'),
                await _scalar(session, f'SELECT count(*) FROM {box_table}'),
                await _scalar(
                    session, 'SELECT count(*) FROM items WHERE item_key = :k', k=item_key
                ),
                await _scalar(
                    session, 'SELECT count(*) FROM region_boxes WHERE item_key = :k', k=item_key
                ),
            )
            return SimpleNamespace(item_key=item_key, before=before, gone=gone, after=after)

    out = asyncio.run(_run())
    assert out.before == (1, 1)
    assert out.gone.deleted == (out.item_key,)
    assert out.after == (0, 0, 0, 0)


def test_the_corner_column_reads_back_the_eight_values_attach_writes_and_refuses_seven() -> None:
    corners = [0.5, 0.75, 1.02, 0.5, 0.5, 0.25, 0.25, 0.5]

    async def _run() -> Any:
        record = await aseed_project(f'att{uuid.uuid4().hex[:8]}', vector_tables=True)

        async def store(values: list[float]) -> Any:
            async with async_session_factory()() as session, project_tx(session, record.id):
                analyser = await get_or_create_analyser(
                    session, kind='detector', name='obb', version='', params={}
                )
                [photo_key] = (await insert_photos(session, record.id, [_photo()])).values()
                row = {**_detection(analyser), 'obb': values}
                found = {photo_key: [FoundObject(uuid.uuid4().hex, BOX, row)]}
                await attach(
                    session, record.id, [photo_key], found, CONTEXT, lock_key=record.lock_key
                )
                return await _scalar(
                    session, 'SELECT obb FROM detections WHERE photo_key = :p', p=photo_key
                )

        stored = await store(corners)
        with pytest.raises(IntegrityError, match='ck_detections_obb'):
            await store(corners[:7])
        return stored

    assert asyncio.run(_run()) == pytest.approx(corners)


def test_a_held_out_item_keeps_its_stored_answer_and_takes_a_first_one_dated_after_the_freeze() -> (
    None
):
    """With the freeze and the second answer in one history, the fold of a person's later move reads only the
    answer that was there before the freeze; with the freeze withdrawn it reads the first ``vlm`` answer."""

    async def _run() -> Any:
        record = await aseed_project(f'att{uuid.uuid4().hex[:8]}', vector_tables=True)
        async with async_session_factory()() as session, project_tx(session, record.id):
            for name in ('car', 'truck'):
                await classes.ensure_class(session, record.id, name)
            analyser = await get_or_create_analyser(
                session, kind='detector', name='det', version='1', params={}
            )
            [photo_key] = (await insert_photos(session, record.id, [_photo()])).values()
        crop = uuid.uuid4().hex
        operation = uuid.uuid4()

        async def answer(*opinions: tuple[str, str]) -> Any:
            rows = [
                {
                    'analyser_id': analyser,
                    'source': source,
                    'class_name': name,
                    'outcome': 'matched',
                    # the table's check asks every ``adopted_detector`` row for an operation's id
                    'op_id': operation,
                }
                for source, name in opinions
            ]
            found = {
                photo_key: [FoundObject(crop, BOX, _detection(analyser), {'class_opinions': rows})]
            }
            async with async_session_factory()() as session, project_tx(session, record.id):
                return await attach(
                    session, record.id, [photo_key], found, CONTEXT, lock_key=record.lock_key
                )

        first = await answer(('adopted_detector', 'car'))
        item_key, item_id = first.item_keys[crop], first.item_ids[crop]
        view = ItemView(crop_id=item_id, photo_key=photo_key, frame=1, bbox=BOX)

        async def decide(claims: list[ClaimDraft]) -> str | None:
            """Fold ``claims`` into the item and return the name of its class afterwards."""
            async with async_session_factory()() as session, project_tx(session, record.id):
                await apply(
                    session, record.id, claims=claims, item_keys=[item_key], context=CONTEXT
                )
                return await _scalar(
                    session,
                    'SELECT c.name FROM item_state s LEFT JOIN project_classes c '
                    'ON c.project_id = s.project_id AND c.class_id = s.class_id '
                    'WHERE s.item_key = :k',
                    k=item_key,
                )

        await decide(
            claim_builders.holdout_freeze(
                view, freeze_id='f1', machine_class=None, op_id=str(uuid.uuid4())
            )
        )
        await answer(('adopted_detector', 'truck'), ('vlm', 'truck'))
        async with async_session_factory()() as session, project_tx(session, record.id):
            rows = await session.execute(
                text(
                    'SELECT o.source, o.class_name, o.created_at > c.at AS later FROM class_opinions o '
                    "JOIN claims c ON c.kind = 'holdout_frozen' AND c.project_id = o.project_id "
                    'WHERE o.item_key = :k ORDER BY o.source'
                ),
                {'k': item_key},
            )
            stored = [tuple(r) for r in rows]
            freeze_id = await _scalar(
                session,
                "SELECT claim_id FROM claims WHERE project_id = :p AND kind = 'holdout_frozen'",
                p=record.id,
            )

        moved = await decide(
            claim_builders.move_to_cluster(
                view,
                partition_id=str(uuid.uuid4()),
                cluster_uid=str(uuid.uuid4()),
                op_id=str(uuid.uuid4()),
            )
        )
        unfrozen = await decide([claim_builders.withdraw(freeze_id, view, op_id=str(uuid.uuid4()))])
        return stored, moved, unfrozen

    stored, moved, unfrozen = asyncio.run(_run())
    assert stored == [
        ('adopted_detector', 'car', False),
        ('vlm', 'truck', True),
    ]
    assert moved == 'car'  # the class of before the freeze, not the later run's ``truck``
    assert unfrozen == 'truck'  # the ``vlm`` answer, once no freeze bounds the fold
