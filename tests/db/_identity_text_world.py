"""Shared setup of the database tests of text on an object: a project whose active region profile marks
its regions as such text, a policy writer and a one-item photo. Synthetic data only."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg
import pytest
from _storage_seed import analyser, detection, item, photo

from src.db.repos import config as config_repo
from src.db.repos.identity_text_policies import put_policy
from src.db.session import async_session_factory, project_tx


@pytest.fixture
def marked_profile(world: uuid.UUID) -> None:
    async def activate() -> None:
        async with async_session_factory()() as session, project_tx(session, world):
            doc = await config_repo.save_config(
                session,
                project_id=world,
                kind='region_profile',
                name='marked',
                body={
                    'identity_text': True,
                    'text_reader': 'ocr',
                    'text_uppercase': True,
                    'text_charset': '[A-Z0-9]',
                    'text_len_min': 2,
                    'text_len_max': 10,
                },
                expected_revision=None,
            )
            await config_repo.activate(
                session,
                project_id=world,
                axis='detection_profile',
                config_id=doc.id,
                revision=doc.revision,
                expected_active=None,
            )

    asyncio.run(activate())


def seed_item(pg_env: Any, world: uuid.UUID) -> tuple[uuid.UUID, int, int, int, int]:
    """``(project, item_key, detector, reader, photo_key)`` of one photo with one detected item."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        det = analyser(conn, name='primary')
        reader = analyser(conn, kind='text_reader', name='ocr')
        photo_key = photo(conn, world, 'p0')
        item_key = item(conn, world, photo_key, 'i0')
        detection(conn, world, photo_key, item_key, det)
    return world, item_key, det, reader, photo_key


async def set_mode(project: uuid.UUID, mode: str) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        await put_policy(
            session, project, mode=mode, raw_retention_days=None, expected_revision=0, by='test'
        )
