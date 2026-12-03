"""The capture, location and objects families: their null-free conditions and the policy rule."""

from __future__ import annotations

import uuid

import pytest

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import FAMILIES, PENDING
from src.db.queries.library_filter.objects import LibraryScope
from src.domain.library_filter import LibraryFilterSpec


PROJECT = uuid.uuid4()


def _clauses(family: str, f: LibraryFilterSpec, scope: LibraryScope) -> tuple[list[str], Binder]:
    b = Binder()
    return FAMILIES[family].clauses(f, scope, b), b


def test_the_three_families_are_registered_and_no_longer_pending() -> None:
    assert {'capture', 'location', 'objects'} <= set(FAMILIES)
    assert not {'capture', 'location', 'objects'} & set(PENDING)


def test_camera_and_lens_are_any_of_the_names() -> None:
    f = LibraryFilterSpec(camera_model=('X100V', 'X100V'), lens_model=('23mm',))
    out, b = _clauses('capture', f, LibraryScope(project_id=PROJECT))
    assert len(out) == 2
    assert all(c.startswith('EXISTS (SELECT 1 FROM photo_capture c') for c in out)
    assert b.params == {'flt0': ['X100V'], 'flt1': ['23mm']}
    held = FAMILIES['capture'].condition('camera_model', 'not_in', ['X'], LibraryScope(), Binder())
    assert held.startswith('NOT EXISTS')


@pytest.mark.parametrize(
    ('policy', 'has', 'expected'),
    [
        ('store', True, 's.lat IS NOT NULL'),
        ('store', False, 's.lat IS NULL'),
        ('drop', True, 'FALSE'),
        ('drop', False, 'TRUE'),
    ],
)
def test_has_location_follows_the_policy(policy: str, has: bool, expected: str) -> None:
    out, _ = _clauses(
        'location', LibraryFilterSpec(has_location=has), LibraryScope(location_policy=policy)
    )
    assert out == [expected]


def test_a_box_uses_the_gist_expression_and_nothing_under_drop() -> None:
    f = LibraryFilterSpec(geo_bbox=(-10.0, 38.0, -9.0, 39.0))
    (box,), _ = _clauses('location', f, LibraryScope(location_policy='store'))
    assert box.startswith(
        's.lat IS NOT NULL AND s.photo_key IN (SELECT public.op_state_photos_in_box(box('
    )
    (none,), _ = _clauses('location', f, LibraryScope(location_policy='drop'))
    assert none == 'FALSE'


def test_class_names_need_every_name_and_resolve_by_family() -> None:
    scope = LibraryScope(
        project_id=PROJECT,
        class_families={'car': (3, 7), 'unicorn': ()},
        class_family_names={'car': ('car', 'van'), 'unicorn': ()},
    )
    (both,), b = _clauses('objects', LibraryFilterSpec(class_name=('car', 'unicorn')), scope)
    assert ' AND ' in both
    assert 'FALSE' in both
    assert b.params == {'flt0': [3, 7], 'flt1': ['car', 'van']}
    none = FAMILIES['objects'].condition('class_name', 'contains_none', ['car'], scope, Binder())
    assert none.startswith('NOT ((EXISTS')


def test_a_class_matches_a_video_by_the_names_of_its_family() -> None:
    scope = LibraryScope(
        project_id=PROJECT,
        class_families={'car': (3, 7)},
        class_family_names={'car': ('car', 'van')},
    )
    (held,), b = _clauses('objects', LibraryFilterSpec(class_name=('car',)), scope)
    assert 'FROM video_object_tracks v WHERE v.photo_key = s.photo_key' in held
    assert 'v.project_id = s.project_id' in held
    assert 'v.class_name = ANY(CAST(:flt1 AS text[]))' in held
    assert b.params['flt1'] == ['car', 'van']


def test_a_family_whose_names_were_not_resolved_is_refused_not_matched_on_photos_alone() -> None:
    scope = LibraryScope(project_id=PROJECT, class_families={'car': (3, 7)})
    with pytest.raises(ValueError, match='names of'):
        _clauses('objects', LibraryFilterSpec(class_name=('car',)), scope)


def test_an_unresolved_class_name_is_refused() -> None:
    with pytest.raises(ValueError, match='not resolved'):
        _clauses('objects', LibraryFilterSpec(class_name=('car',)), LibraryScope())
