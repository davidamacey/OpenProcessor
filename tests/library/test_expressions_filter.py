"""The smiling library filter (plan 17 CQ9; the eyes filter was cut: its gate missed, section 3.3): the statements, the refusal with faces off or covered, and
the read of what expressions a library serves. The statements are proved by ``tests/db/test_expressions_filter_plans.py``
(pending the wave run)."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from src.core.exceptions import RequestRejectedError
from src.db.queries.library_filter import FAMILIES, expressions, known_fields
from src.db.queries.library_filter.objects import LibraryScope
from src.domain import people_words as words
from src.domain.library_filter import FILTER_FIELDS, LibraryFilterSpec
from src.schemas.curation.library_organise import LibraryFilter
from src.services.library import expressions_access, query, settings


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import FilterScope


PROJECT = uuid.UUID(int=9)
SERVED = LibraryScope(project_id=PROJECT, expressions_served=True)
NO_SESSION: Any = None


def _where(scope: FilterScope, **f: Any) -> tuple[str, ...]:
    return query.build(scope, query.ListSpec(LibraryFilterSpec(**f))).where


def test_the_family_serves_smiling_alone() -> None:
    assert FAMILIES['expressions'].fields == frozenset({'smiling'})
    assert 'smiling' in known_fields()
    assert 'eyes' not in known_fields()
    assert 'eyes' not in FILTER_FIELDS
    assert expressions.RULE_FIELDS == ()


@pytest.mark.parametrize(
    ('filter_', 'test'),
    [
        ({'smiling': True}, 't.smiling_faces > 0'),
    ],
)
def test_the_smiling_term_is_one_exists_over_the_photo_face_traits_of_the_project(
    filter_: dict[str, Any], test: str
) -> None:
    sql = _where(SERVED, **filter_)[-1]
    assert sql.startswith(
        'EXISTS (SELECT 1 FROM photo_face_traits t WHERE t.photo_key = s.photo_key'
    )
    assert 't.project_id = s.project_id' in sql
    assert test in sql


def test_not_smiling_is_every_other_photo() -> None:
    sql = _where(SERVED, smiling=False)[-1]
    assert sql.startswith('NOT EXISTS (SELECT 1 FROM photo_face_traits t')
    assert 't.smiling_faces > 0' in sql


def test_a_scope_that_did_not_resolve_the_served_state_is_refused_not_read() -> None:
    with pytest.raises(ValueError, match='not resolved as served'):
        _where(LibraryScope(project_id=PROJECT), smiling=True)


def test_an_operator_the_family_does_not_serve_is_refused() -> None:
    with pytest.raises(ValueError, match='not served'):
        expressions.condition('smiling', 'is', 'sleepy', SERVED, query.Binder())


def test_the_wire_filter_takes_smiling_and_turns_it_into_the_spec() -> None:
    f = LibraryFilter(smiling=True)
    spec = query.spec_of(f)
    assert spec.smiling is True
    assert query.expressions_of(spec)
    assert query.expressions_of(f)
    assert not query.expressions_of(LibraryFilterSpec(quality='low'))


def test_a_filter_naming_eyes_is_refused_and_no_spec_field_carries_it() -> None:
    wire: Any = LibraryFilter
    spec: Any = LibraryFilterSpec
    with pytest.raises(ValidationError):
        wire(eyes='open')
    with pytest.raises(TypeError):
        spec(eyes='open')
    assert 'eyes' not in LibraryFilter.model_fields


@pytest.mark.anyio
async def test_a_filter_naming_smiling_with_faces_off_is_refused_409_before_any_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def off(session: Any, project: uuid.UUID) -> str:
        return words.FACES_OFF_LIBRARY

    monkeypatch.setattr(expressions_access, 'refusal', off)
    with pytest.raises(RequestRejectedError) as raised:
        await query.library_scope(NO_SESSION, PROJECT, expressions=True)
    assert raised.value.status_code == 409
    assert 'faces_off' in str(raised.value.detail)
    assert words.FACES_OFF_LIBRARY in str(raised.value.detail)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ('enabled', 'styles', 'sentence'),
    [
        (False, {}, words.FACES_OFF_LIBRARY),
        (True, {'face': 'blur'}, words.EXPRESSIONS_COVERED),
        (True, {}, None),
    ],
)
async def test_expressions_are_served_only_with_faces_on_and_not_covered(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, styles: dict[str, str], sentence: str | None
) -> None:
    async def values(session: Any, project: uuid.UUID) -> settings.LibraryValues:
        return settings.LibraryValues(faces_enabled=enabled)

    async def covered(session: Any, project: uuid.UUID, surface: str) -> dict[str, str]:
        assert surface == 'in_app'
        return styles

    monkeypatch.setattr(settings, 'read_values', values)
    monkeypatch.setattr(expressions_access, 'surface_styles', covered)
    monkeypatch.setattr('src.services.library.people.face_switch.faces_enabled', lambda: True)
    assert await expressions_access.refusal(NO_SESSION, PROJECT) == sentence
    assert await expressions_access.served(NO_SESSION, PROJECT) is (sentence is None)
