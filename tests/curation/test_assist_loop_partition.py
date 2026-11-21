"""The loop's root snapshot behind the storage seam: a root round-trips through its blob, and a
missing or malformed blob is an error, never an empty root. (What the reader reads from the record is
tested against PostgreSQL in tests/db/test_assist_member_reads.py.)"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import pytest

from src.clients.storage.roots import RootedStore
from src.services.curation.assist.scope import membership_digest
from src.services.curation.assist_loop.partition import MemberState, PartitionReader, RootRef
from src.services.curation.assist_loop.snapshots import SnapshotStore


if TYPE_CHECKING:
    from pathlib import Path

SLUG = 'loop-test'

pytestmark = pytest.mark.asyncio


def _root() -> RootRef:
    members = [
        MemberState('a-car-0000', 'eligible', None, False),
        MemberState('a-human', 'locked', 'widget', True),
        MemberState('a-valid', 'locked', 'widget', False),
        MemberState('a-frozen', 'holdout', None, False),
        MemberState('a-shelved', 'excluded', None, False),
    ]
    return RootRef(
        display_no=10001,
        cluster_uid=str(uuid.uuid4()),
        version=membership_digest([m.crop_id for m in members]),
        members=members,
    )


async def test_a_root_snapshot_round_trips_through_the_blob_store(tmp_path: Path) -> None:
    root = _root()
    store = SnapshotStore(SLUG, uuid.uuid4(), store=RootedStore({'projects': tmp_path}))

    key = await store.write_root(root)

    assert await store.read_root(key) == root
    with pytest.raises(ValueError, match='missing or unreadable'):
        await store.read_root(key.replace('r10001', 'r1'))


async def test_a_malformed_root_blob_is_an_error_never_an_empty_root(tmp_path: Path) -> None:
    store = SnapshotStore(SLUG, uuid.uuid4(), store=RootedStore({'projects': tmp_path}))
    key = await store.write_ids('nodes', 'r1', ['a'])

    with pytest.raises(ValueError, match='malformed'):
        await store.read_root(key)


def test_a_resumed_run_binds_to_the_partition_its_first_slice_pinned() -> None:
    partition = uuid.uuid4()
    pinned = {'partition': {'kind': 'serving_partition', 'partition_id': str(partition)}}

    resumed = PartitionReader.for_run(lambda: None, project=uuid.uuid4(), pinned=pinned)  # type: ignore[arg-type,return-value]
    first = PartitionReader.for_run(lambda: None, project=uuid.uuid4(), pinned={})  # type: ignore[arg-type,return-value]

    assert resumed.partition_id == partition
    assert first.partition_id is None


async def test_a_reader_with_no_pinned_partition_reads_nothing() -> None:
    first = PartitionReader.for_run(lambda: None, project=uuid.uuid4(), pinned={})  # type: ignore[arg-type,return-value]

    with pytest.raises(RuntimeError, match='no pinned partition'):
        await first.root_of(['a-car-0000'])
