"""The pure rules of a combine's source read: which photos an include setting keeps, a photo's split
and negative flag from its provenance rows, and the refusals (no database)."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.config.projects import ProjectRecord
from src.db.repos.combine_reads import SourceItemKeys
from src.db.repos.photo_provenance import provenance_of_photos_statement
from src.services.projects.combine import source
from src.services.projects.combine.source import (
    CombineSourceError,
    SourceItem,
    SourcePhoto,
    included,
    kept_items,
    split_and_negatives,
)
from tests._fake_args import fake_as, fake_session


def _item(n: int, *, validated: bool) -> SourceItem:
    keys = SourceItemKeys(n, f'{n:032x}', 1, 0, 0, 0)
    return SourceItem(keys, SimpleNamespace(class_validated=validated), None, (), {})


def _photo(*items: SourceItem, negative: bool = False) -> SourcePhoto:
    return SourcePhoto(
        photo_key=1,
        image_id='a' * 32,
        imohash=b'h',
        content_sha256=b's',
        storage_key='k',
        size_bytes=1,
        width=1,
        height=1,
        frame=1,
        decode_route='gpu',
        source='test',
        source_identifier=None,
        source_state='present',
        client_metadata=None,
        split=None,
        negative=negative,
        negative_for=(),
        items=items,
    )


def _prov(split: str | None, state: str | None = None, negative_for: Any = ()) -> Any:
    return SimpleNamespace(dataset_split=split, label_state=state, negative_for=negative_for)


def test_every_photo_is_kept_under_all() -> None:
    assert included(_photo(), 'all')
    assert included(_photo(_item(1, validated=False)), 'all')


def test_validated_only_keeps_a_photo_with_a_validated_item_or_a_negative_row() -> None:
    assert included(_photo(_item(1, validated=True)), 'validated_only')
    assert included(_photo(negative=True), 'validated_only')
    assert not included(_photo(_item(1, validated=False)), 'validated_only')
    assert not included(_photo(), 'validated_only')


def test_validated_only_keeps_only_the_validated_items() -> None:
    items = (_item(1, validated=True), _item(2, validated=False))
    assert [i.keys.item_key for i in kept_items(items, 'validated_only')] == [1]
    assert [i.keys.item_key for i in kept_items(items, 'all')] == [1, 2]


def test_the_split_is_the_first_non_null_one_in_provenance_order() -> None:
    split, negative, names = split_and_negatives([_prov(None), _prov('val'), _prov('train')])
    assert (split, negative, names) == ('val', False, ())


def test_a_negative_row_makes_the_photo_negative_and_the_class_names_are_a_union() -> None:
    rows = [_prov('train', 'negative', ['car', 'bus']), _prov(None, 'negative', ['bus', 'van'])]
    assert split_and_negatives(rows) == ('train', True, ('car', 'bus', 'van'))


def test_no_provenance_means_no_split_and_not_negative() -> None:
    assert split_and_negatives([]) == (None, False, ())


def test_a_bare_string_for_kinds_is_a_type_error_not_a_list_of_letters() -> None:
    with pytest.raises(TypeError):
        provenance_of_photos_statement(
            fake_as(uuid.UUID, None), [1], kinds=fake_as(tuple, 'combine')
        )


@pytest.mark.asyncio
async def test_a_photo_without_a_content_hash_refuses_the_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [SimpleNamespace(photo_key=3, image_id=uuid.uuid4(), content_sha256=None)]

    async def fake_rows(*_a: object, **_k: object) -> list[Any]:
        return rows

    monkeypatch.setattr(source.combine_reads, 'source_photo_rows', fake_rows)
    with pytest.raises(CombineSourceError) as caught:
        await source._read(fake_session(), uuid.uuid4(), 'alpha', (0, 10), 'all', False, None)
    assert caught.value.code == 'combine_source_photo_unhashed'


@pytest.mark.asyncio
async def test_a_record_without_a_database_identity_refuses() -> None:
    record = SimpleNamespace(id=None, slug='alpha')
    with pytest.raises(CombineSourceError) as caught:
        await source.read_page(
            fake_as(ProjectRecord, record), after=0, limit=10, include='all', with_vectors=False
        )
    assert caught.value.code == 'combine_source_unbound'
