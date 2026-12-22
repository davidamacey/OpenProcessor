"""Live: ``scripts.storage.move`` copies a folder into the harness's S3 server and verifies it by content.

The Python half of ``./openprocessor storage move`` (steps 2 to 4; the switch of an install is proven by the
two-host run) over the throwaway MinIO of ``docker/test/compose.s3.yml``. The folder holds files of several
sizes, one above boto3's multipart threshold (8 MiB), so a multipart object's metadata and bytes are read
back from a real server. Everything lands under a key prefix of its own and is removed at the end. The module
is marked ``live_s3`` (``_classes.NEEDS_S3_OVERLAY``) and run by tier ``py-live-s3``; tier ``py-live``
deselects it.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from scripts.storage.move import (
    MARKER_KEY,
    SHA256_METADATA,
    MoveRefusedError,
    VerifyError,
    inventory,
    move_store,
)
from src.clients.storage.s3 import S3Store

from ._s3_support import bucket_client


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.live

INSTALL_ID = 'b2d1a6c0-5d0e-4f43-8f55-0c1c3a8d9e21'
OTHER_INSTALL_ID = '9a4e3c71-2b8d-4d6a-b0f2-7e5c1d3a8f44'

MULTIPART_THRESHOLD = 8 * 1024 * 1024
SIZES = {
    'projects/1/originals/ab/small': 1,
    'projects/1/derived/crops/a.jpg': 100 * 1024,
    'projects/1/originals/cd/large': MULTIPART_THRESHOLD + 1024 * 1024,
}


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    root = tmp_path / 'store'
    for key, size in SIZES.items():
        path = root.joinpath(*key.split('/'))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(os.urandom(size))
    return root


@pytest.fixture
def bucket_store(tmp_path: Path) -> Iterator[tuple[S3Store, Any, str, str]]:
    client, bucket = bucket_client()
    prefix = f'storage-move-{uuid.uuid4().hex[:8]}'
    store = S3Store(client, bucket, tmp_path / 'scratch', prefix)
    try:
        yield store, client, bucket, prefix
    finally:
        store.delete_prefix('projects')
        store.delete_prefix('.openprocessor')


def test_a_folder_of_several_sizes_moves_whole_and_a_rerun_copies_nothing(
    folder: Path, bucket_store: tuple[S3Store, Any, str, str]
) -> None:
    store, client, bucket, prefix = bucket_store
    switched: list[bool] = []

    first = move_store(
        folder, store, install_id=INSTALL_ID, dry_run=False, switch=lambda: switched.append(True)
    )

    assert (first.files, first.copied, first.verified, first.switched) == (3, 3, 3, True)
    for item in inventory(folder).files:
        head = client.head_object(Bucket=bucket, Key=f'{prefix}/{item.key}')
        assert head['ContentLength'] == item.size
        digest = hashlib.sha256(item.path.read_bytes()).hexdigest()
        assert head['Metadata'][SHA256_METADATA] == digest

    again = move_store(
        folder, store, install_id=INSTALL_ID, dry_run=False, switch=lambda: switched.append(True)
    )

    assert (again.copied, again.already_there, again.verified) == (0, 3, 3)
    assert switched == [True, True]


def test_a_moved_folder_with_a_readable_tree_keeps_one_object_per_original(
    folder: Path, bucket_store: tuple[S3Store, Any, str, str]
) -> None:
    store, _, _, _ = bucket_store
    key = 'projects/1/originals/ab/small'
    link = folder / 'readable' / 'cars' / '2024' / 'a.jpg'
    link.parent.mkdir(parents=True)
    link.hardlink_to(folder / key)

    moved = move_store(folder, store, install_id=INSTALL_ID, dry_run=False, switch=lambda: None)

    assert (moved.copied, moved.skipped) == (3, 1)
    assert not [found for found in store.list_keys() if found.startswith('readable/')]
    # what an erasure removes of the original: its own key, after which no object holds the photo
    store.delete_keys([key])
    assert sorted(found for found in store.list_keys() if found != MARKER_KEY) == sorted(
        k for k in SIZES if k != key
    )


def test_a_changed_object_in_the_bucket_fails_the_verify(
    folder: Path, bucket_store: tuple[S3Store, Any, str, str]
) -> None:
    store, client, bucket, prefix = bucket_store
    move_store(folder, store, install_id=INSTALL_ID, dry_run=False, switch=lambda: None)
    key = 'projects/1/derived/crops/a.jpg'
    # Bit rot under the recorded hash: same size and metadata, so the copy step takes the object as
    # already there and only the read-back verify can catch it (a missing hash is a copy conflict).
    digest = hashlib.sha256((folder / key).read_bytes()).hexdigest()
    client.put_object(
        Bucket=bucket,
        Key=f'{prefix}/{key}',
        Body=os.urandom(SIZES[key]),
        Metadata={SHA256_METADATA: digest},
    )

    switched: list[bool] = []
    with pytest.raises(VerifyError):
        move_store(
            folder,
            store,
            install_id=INSTALL_ID,
            dry_run=False,
            switch=lambda: switched.append(True),
        )

    assert switched == []


def test_a_bucket_of_another_install_is_refused_and_the_same_install_resumes(
    folder: Path, bucket_store: tuple[S3Store, Any, str, str]
) -> None:
    store, client, bucket, prefix = bucket_store
    client.put_object(
        Bucket=bucket, Key=f'{prefix}/projects/9/originals/zz/other', Body=b'not ours'
    )

    with pytest.raises(MoveRefusedError, match='not this install'):
        move_store(folder, store, install_id=INSTALL_ID, dry_run=False, switch=lambda: None)
    assert not store.exists(MARKER_KEY)

    store.delete_prefix('projects')
    move_store(folder, store, install_id=INSTALL_ID, dry_run=False, switch=lambda: None)
    assert store.exists(MARKER_KEY)

    with pytest.raises(MoveRefusedError, match='another install'):
        move_store(folder, store, install_id=OTHER_INSTALL_ID, dry_run=False, switch=lambda: None)
    resumed = move_store(folder, store, install_id=INSTALL_ID, dry_run=False, switch=lambda: None)
    assert resumed.already_there == 3
