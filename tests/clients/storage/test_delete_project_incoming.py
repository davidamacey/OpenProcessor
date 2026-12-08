"""``RootedStore.delete_project_incoming``: a project delete removes the project's unfinished direct
uploads (``incoming/<slug>/``) and nothing else; a folder store has no ``incoming`` root, so there
is nothing to remove.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from botocore.stub import Stubber

from src.clients.s3_client import make_s3_client
from src.clients.storage import s3 as s3_module
from src.clients.storage.roots import RootedStore
from src.config.storage import S3StoreSettings


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

BUCKET = 'photos'


@pytest.fixture
def stubber(monkeypatch: pytest.MonkeyPatch) -> Iterator[Stubber]:
    client = make_s3_client(
        endpoint_url='http://127.0.0.1:9000',
        region='us-east-1',
        path_style=True,
        pool=2,
        access_key_id='id',
        secret_access_key='secret',
    )
    monkeypatch.setattr(s3_module, 's3_client_for', lambda _settings: client)
    with Stubber(client) as active:
        yield active


@pytest.fixture
def bucket_store(tmp_path: Path, stubber: Stubber) -> RootedStore:
    settings = S3StoreSettings(
        bucket=BUCKET,
        endpoint_url='http://127.0.0.1:9000',
        region='us-east-1',
        access_key_id='id',
        secret_access_key='secret',
        scratch_root=tmp_path / 'scratch',
    )
    return RootedStore({'projects': tmp_path / 'projects'}, s3=settings)


def _expect_folder_listing(stubber: Stubber, slug: str, keys: list[str]) -> None:
    stubber.add_response(
        'list_objects_v2',
        {'Contents': [{'Key': k, 'Size': 1} for k in keys], 'KeyCount': len(keys)},
        {'Bucket': BUCKET, 'Prefix': f'incoming/{slug}/'},
    )


def _expect_not_an_object(stubber: Stubber, slug: str) -> None:
    """``S3Store.delete_prefix`` ends by asking whether the prefix itself is an object."""
    stubber.add_client_error(
        'head_object',
        'NoSuchKey',
        http_status_code=404,
        expected_params={'Bucket': BUCKET, 'Key': f'incoming/{slug}'},
    )


def test_the_own_slug_goes_and_nothing_else_is_listed_or_deleted(
    bucket_store: RootedStore, stubber: Stubber
) -> None:
    keys = ['incoming/cats/0123/0.jpg', 'incoming/cats/4567/1.png']
    _expect_folder_listing(stubber, 'cats', keys)
    stubber.add_response(
        'delete_objects',
        {},
        {'Bucket': BUCKET, 'Delete': {'Objects': [{'Key': k} for k in keys], 'Quiet': True}},
    )
    _expect_not_an_object(stubber, 'cats')
    assert bucket_store.delete_project_incoming('cats') == 2
    stubber.assert_no_pending_responses()


def test_a_slug_that_is_a_prefix_of_another_lists_only_its_own_folder(
    bucket_store: RootedStore, stubber: Stubber
) -> None:
    """``incoming/car/`` never matches ``incoming/cars/...``: the listing prefix ends with ``/``."""
    _expect_folder_listing(stubber, 'car', [])
    _expect_not_an_object(stubber, 'car')
    assert bucket_store.delete_project_incoming('car') == 0
    stubber.assert_no_pending_responses()


@pytest.mark.parametrize('slug', ['..', 'a/b', '../other', '', '.', 'a\\b'])
def test_a_slug_that_could_leave_its_folder_is_refused(
    bucket_store: RootedStore, stubber: Stubber, slug: str
) -> None:
    with pytest.raises(ValueError, match='unsafe storage key part'):
        bucket_store.delete_project_incoming(slug)
    stubber.assert_no_pending_responses()


def test_a_second_delete_finds_nothing(bucket_store: RootedStore, stubber: Stubber) -> None:
    for _ in range(2):
        _expect_folder_listing(stubber, 'cats', [])
        _expect_not_an_object(stubber, 'cats')
        assert bucket_store.delete_project_incoming('cats') == 0
    stubber.assert_no_pending_responses()


def test_a_folder_store_has_no_incoming_root_and_returns_zero(tmp_path: Path) -> None:
    store = RootedStore({'projects': tmp_path / 'projects', 'store': tmp_path / 'store'})
    assert store.delete_project_incoming('cats') == 0


def test_a_folder_store_still_refuses_an_unsafe_slug(tmp_path: Path) -> None:
    store = RootedStore({'projects': tmp_path / 'projects'})
    with pytest.raises(ValueError, match='unsafe storage key part'):
        store.delete_project_incoming('..')
