"""The ``rule`` term of every library list: a ``library_rule/1`` as JSON, checked once with a smart album's
limits and ANDed with the flat terms inside the one builder."""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest
from pydantic import ValidationError

from src.db.queries.library_filter import PENDING, LibraryScope, filter_rule, known_fields
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_rules import MAX_DEPTH, RuleError
from src.schemas.curation.library_organise import LibraryFilter
from src.services.library import query, timeline


SCOPE = LibraryScope(project_id=uuid.uuid4(), location_policy='store')
FAVOURITE = {'field': 'favourite', 'op': 'is', 'value': True}
NO_PLACE = {'field': 'has_location', 'op': 'is', 'value': False}
SENTINEL: Any = object()
ARCHIVED = {'field': 'archived', 'op': 'is', 'value': True}


def _where(**f: Any) -> tuple[str, ...]:
    return query.build(SCOPE, query.ListSpec(LibraryFilterSpec(**f))).where


def _rule(match: str, *rules: Any) -> str:
    return json.dumps({'match': match, 'rules': list(rules)})


def test_all_any_and_none_compile_as_the_rule_does() -> None:
    assert _where(rule=_rule('all', FAVOURITE, NO_PLACE))[-1] == '(s.favourite AND s.lat IS NULL)'
    assert _where(rule=_rule('any', FAVOURITE, NO_PLACE))[-1] == '(s.favourite OR s.lat IS NULL)'
    assert (
        _where(rule=_rule('none', FAVOURITE, NO_PLACE))[-1] == 'NOT (s.favourite OR s.lat IS NULL)'
    )


def test_a_group_nests_inside_a_rule() -> None:
    inner = {'group': {'match': 'any', 'rules': [NO_PLACE, ARCHIVED]}}
    where = _where(rule=_rule('all', FAVOURITE, inner))
    assert where[-1] == '(s.favourite AND (s.lat IS NULL OR s.archived))'


def test_the_rule_is_anded_with_the_flat_terms_in_the_one_builder() -> None:
    flat = _where(favourite=True)
    both = _where(favourite=True, rule=_rule('any', NO_PLACE, ARCHIVED))
    assert both[: len(flat)] == flat
    assert both[len(flat) :] == ('(s.lat IS NULL OR s.archived)', *both[len(flat) + 1 :])


def test_the_rule_is_no_longer_pending() -> None:
    assert 'rule_groups' not in PENDING
    assert 'rule' in known_fields()
    assert filter_rule(_rule('all', FAVOURITE))['match'] == 'all'


def test_a_list_without_a_rule_is_unchanged() -> None:
    assert _where() == _where(rule=None)


def _nested(levels: int) -> str:
    rule: dict[str, Any] = {'match': 'all', 'rules': [FAVOURITE]}
    for _ in range(levels):
        rule = {'match': 'all', 'rules': [{'group': rule}]}
    return json.dumps(rule)


def test_the_limits_of_a_smart_album_apply_to_the_term() -> None:
    assert filter_rule(_nested(MAX_DEPTH - 1))
    with pytest.raises(RuleError, match='groups nest at most 3 levels deep') as refused:
        filter_rule(_nested(MAX_DEPTH))
    assert isinstance(refused.value, ValueError)  # a list route answers 400 with this text
    with pytest.raises(RuleError, match='unknown field'):
        _where(rule=_rule('all', {'field': 'no_such_field', 'op': 'is', 'value': True}))


def test_a_rule_that_is_not_json_is_refused_by_the_wire() -> None:
    with pytest.raises(ValidationError):
        LibraryFilter(rule='{"match": ')
    with pytest.raises(ValidationError):
        LibraryFilter(rule='[1, 2]')


def test_a_stored_rule_the_wire_would_refuse_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match='rule'):
        filter_rule('{"match": ')


@pytest.mark.asyncio
async def test_the_scope_of_a_list_resolves_what_its_rule_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    async def fake(_session: Any, _project: Any, **kw: Any) -> Any:
        seen.update(kw)
        return SENTINEL

    monkeypatch.setattr(query, 'library_scope', fake)
    rule = _rule('all', {'field': 'class_name', 'op': 'contains_any', 'value': ['car']})
    scope = await timeline.scope_for(None, uuid.uuid4(), LibraryFilterSpec(rule=rule))  # type: ignore[arg-type]
    assert scope is SENTINEL
    assert list(seen['rules']) == [json.loads(rule)]
    seen.clear()
    await timeline.scope_for(None, uuid.uuid4(), LibraryFilterSpec())  # type: ignore[arg-type]
    assert list(seen['rules']) == []
