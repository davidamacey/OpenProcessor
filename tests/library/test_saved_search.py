"""Saved searches: the ``meaning`` rule field, the search it keeps, and every reader of a stored rule that
must not compile it to SQL."""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from typing import Any

import pytest

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import (
    FAMILIES,
    LibraryScope,
    compile_rule,
    rule_fields,
    smart_album_clause,
)
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_rules import (
    SAVED_SEARCH_SENTENCE,
    RuleError,
    conditions_of_filter,
    holds_meaning,
    split_meaning,
    validate_rule,
)
from src.schemas.curation.library_organise import LibraryFilter
from src.schemas.curation.library_rules import LibraryRule
from src.schemas.curation.library_search import SearchQuery
from src.services.library import query, search, smart_albums


PROJECT = uuid.uuid4()
NO_SESSION: Any = None
ALBUM = str(uuid.uuid4())
EXAMPLE = str(uuid.uuid4())
FAVOURITE = {'field': 'favourite', 'op': 'is', 'value': True}
BEACH = {'field': 'meaning', 'op': 'matches', 'value': 'beach'}
LIKE = {'field': 'meaning', 'op': 'like_photo', 'value': EXAMPLE}


def _rule(match: str = 'all', *rules: Any) -> dict[str, Any]:
    return {'match': match, 'rules': list(rules)}


def test_meaning_is_a_served_rule_field_valid_only_in_a_saved_search() -> None:
    row = rule_fields()['meaning']
    assert row.semantic
    assert row.operators == ('matches', 'like_photo')
    validate_rule(_rule('all', FAVOURITE, BEACH), rule_fields(), kind='saved_search')
    for kind in ('smart_album', 'calendar_album'):
        with pytest.raises(RuleError, match='only a saved search may hold it'):
            validate_rule(_rule('all', BEACH), rule_fields(), kind=kind)


def test_a_meaning_search_sits_alone_at_the_top_of_an_all_rule() -> None:
    with pytest.raises(RuleError, match='directly in the rule'):
        validate_rule(
            _rule('all', {'group': _rule('all', BEACH)}), rule_fields(), kind='saved_search'
        )
    with pytest.raises(RuleError, match='one meaning search'):
        validate_rule(_rule('all', BEACH, LIKE), rule_fields(), kind='saved_search')
    with pytest.raises(RuleError, match='matches all'):
        validate_rule(_rule('any', BEACH, FAVOURITE), rule_fields(), kind='saved_search')


def test_the_meaning_wire_in_a_smart_album_is_refused_with_the_path() -> None:
    with pytest.raises(RuleError) as refused:
        smart_albums.check_rule(
            LibraryRule.model_validate(_rule('all', FAVOURITE, BEACH)), 'smart_album'
        )
    assert refused.value.path == 'rules[1].field'


def test_the_meaning_is_split_from_the_rest_of_the_rule() -> None:
    assert holds_meaning(_rule('all', FAVOURITE, BEACH))
    assert not holds_meaning(_rule('all', FAVOURITE))
    meaning, rest = split_meaning(_rule('all', FAVOURITE, BEACH))
    assert meaning == BEACH
    assert rest == _rule('all', FAVOURITE)
    assert split_meaning(_rule('all', LIKE)) == (LIKE, None)


def test_a_rule_holding_a_meaning_never_compiles_to_sql() -> None:
    with pytest.raises(ValueError, match='read by the search'):
        compile_rule(_rule('all', BEACH), LibraryScope(project_id=PROJECT), Binder())


def test_the_smart_album_filter_refuses_a_saved_search_with_the_served_sentence() -> None:
    scope = LibraryScope(
        project_id=PROJECT, smart_album_rules={ALBUM: _rule('all', FAVOURITE, BEACH)}
    )
    with pytest.raises(ValueError, match='open this saved search from search') as refused:
        query.build(scope, query.ListSpec(LibraryFilterSpec(smart_album=ALBUM)))
    assert str(refused.value) == SAVED_SEARCH_SENTENCE
    with pytest.raises(ValueError, match=SAVED_SEARCH_SENTENCE):
        smart_album_clause(ALBUM, scope, Binder())


def test_a_smart_album_without_a_meaning_still_compiles() -> None:
    scope = LibraryScope(project_id=PROJECT, smart_album_rules={ALBUM: _rule('all', FAVOURITE)})
    built = query.build(scope, query.ListSpec(LibraryFilterSpec(smart_album=ALBUM)))
    assert '(s.favourite)' in built.where


def test_the_schema_a_rule_builder_reads_does_not_offer_the_meaning_search() -> None:
    assert 'meaning' not in [f.field for f in smart_albums.rule_schema().fields]


# --- the filter kept in a saved search ------------------------------------------------------------


def _spec(**f: Any) -> LibraryFilterSpec:
    return query.spec_of(LibraryFilter(**f))


def test_each_filter_term_a_search_keeps_becomes_a_condition_the_flat_filter_runs() -> None:
    scope = LibraryScope(project_id=PROJECT, location_policy='store')
    for f in (
        {'favourite': True},
        {'has_location': False},
        {'on_this_day': True},
        {'taken_from': '2019-06-01', 'taken_to': '2019-06-30'},
        {'camera_model': ['X100'], 'lens_model': ['35mm']},
        {'pick': 'pick'},
        {'text': 'harbour'},
        {'keyword': ['trip/lisbon']},
    ):
        spec = _spec(**f)
        rule = _rule('all', *conditions_of_filter(spec))
        validate_rule(rule, rule_fields(), kind='saved_search')
        flat_binder, rule_binder = Binder(), Binder()
        flat = ' AND '.join(
            c for fam in FAMILIES.values() for c in fam.clauses(spec, scope, flat_binder)
        )
        assert compile_rule(rule, scope, rule_binder) == f'({flat})'
        assert rule_binder.params == flat_binder.params


def test_a_filter_term_with_no_rule_field_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match='album, geo_bbox'):
        conditions_of_filter(_spec(album=str(uuid.uuid4()), geo_bbox=[0, 0, 1, 1]))
    with pytest.raises(ValueError, match='visibility'):
        conditions_of_filter(_spec(visibility='trash'))


def test_a_grouped_filter_is_kept_as_a_group() -> None:
    inner = _rule('any', FAVOURITE, {'field': 'archived', 'op': 'is', 'value': True})
    conds = conditions_of_filter(_spec(rule=json.dumps(inner)))
    assert conds == [{'group': inner}]


# --- opening a saved search runs the search route's own list ---------------------------------------


def _patch(
    monkeypatch: pytest.MonkeyPatch, stored: dict[str, Any] | None, *, present: bool
) -> None:
    async def stored_rule(*_a: Any) -> Any:
        return stored

    async def has_photo(*_a: Any) -> bool:
        return present

    monkeypatch.setattr(search, 'project_tx', lambda *_a: asynccontextmanager(_tx)())
    monkeypatch.setattr(search, '_stored_rule', stored_rule)
    monkeypatch.setattr(search, 'photo_present', has_photo)


async def _tx() -> Any:
    yield


@pytest.mark.asyncio
async def test_opening_a_saved_search_asks_the_search_route_for_its_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch(monkeypatch, _rule('all', FAVOURITE, BEACH), present=True)
    opened, note = await search.open_saved(NO_SESSION, PROJECT, SearchQuery(smart_album=ALBUM))
    assert (opened.q, opened.example_image_id, opened.smart_album) == ('beach', None, None)
    assert json.loads(opened.rule or '') == _rule('all', FAVOURITE)
    assert note is None


@pytest.mark.asyncio
async def test_a_search_by_example_keeps_the_example_and_says_when_it_was_erased(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch(monkeypatch, _rule('all', FAVOURITE, LIKE), present=True)
    kept, note = await search.open_saved(NO_SESSION, PROJECT, SearchQuery(smart_album=ALBUM))
    assert (kept.q, kept.example_image_id, note) == (None, EXAMPLE, None)
    _patch(monkeypatch, _rule('all', FAVOURITE, LIKE), present=False)
    gone, note = await search.open_saved(NO_SESSION, PROJECT, SearchQuery(smart_album=ALBUM))
    assert (gone.q, gone.example_image_id) == (None, None)
    assert json.loads(gone.rule or '') == _rule('all', FAVOURITE)
    assert note == search.EXAMPLE_ERASED_SENTENCE


@pytest.mark.asyncio
async def test_a_smart_album_without_a_meaning_or_an_unknown_one_is_left_to_the_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    q = SearchQuery(smart_album=ALBUM)
    _patch(monkeypatch, _rule('all', FAVOURITE), present=True)
    assert await search.open_saved(NO_SESSION, PROJECT, q) == (q, None)
    _patch(monkeypatch, None, present=True)
    assert await search.open_saved(NO_SESSION, PROJECT, q) == (q, None)
    plain = SearchQuery(q='x')
    assert await search.open_saved(NO_SESSION, PROJECT, plain) == (plain, None)


@pytest.mark.asyncio
async def test_typed_words_beside_a_saved_search_are_refused_and_a_rule_is_anded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch(monkeypatch, _rule('all', BEACH), present=True)
    with pytest.raises(ValueError, match='not both'):
        await search.open_saved(NO_SESSION, PROJECT, SearchQuery(smart_album=ALBUM, q='dog'))
    own = _rule('all', {'field': 'archived', 'op': 'is', 'value': True})
    opened, _ = await search.open_saved(
        NO_SESSION,
        PROJECT,
        SearchQuery(smart_album=ALBUM, rule=json.dumps(own)),
    )
    assert (
        json.loads(opened.rule or '') == own
    )  # nothing else in the saved search: the own rule stays
    _patch(monkeypatch, _rule('all', FAVOURITE, BEACH), present=True)
    both, _ = await search.open_saved(
        NO_SESSION,
        PROJECT,
        SearchQuery(smart_album=ALBUM, rule=json.dumps(own)),
    )
    assert json.loads(both.rule or '') == _rule(
        'all', {'group': own}, {'group': _rule('all', FAVOURITE)}
    )


# --- the stored rule is read by the repository, never by SQL in the service ---------------------------


@pytest.mark.asyncio
async def test_the_stored_rule_of_a_saved_search_is_read_through_the_repository(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.db.repos import library_smart_albums as albums

    asked: list[tuple[Any, list[str]]] = []

    async def stored_rules(_session: Any, project: Any, ids: Any) -> list[albums.StoredRule]:
        asked.append((project, list(ids)))
        return [albums.StoredRule(ALBUM, _rule('all', FAVOURITE), 'saved_search', 1)]

    monkeypatch.setattr(albums, 'stored_rules', stored_rules)
    got = await search._stored_rule(NO_SESSION, PROJECT, str(ALBUM))
    assert got == _rule('all', FAVOURITE)
    assert asked == [(PROJECT, [str(ALBUM)])]
    assert await search._stored_rule(NO_SESSION, PROJECT, 'not-an-id') is None


@pytest.mark.asyncio
async def test_the_stored_rules_of_a_scope_are_read_through_the_repository(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.db.repos import library_smart_albums as albums
    from src.services.library import query

    async def stored_rules(_session: Any, _project: Any, ids: Any) -> list[albums.StoredRule]:
        return [albums.StoredRule(i, _rule('all', FAVOURITE), 'saved_search', 1) for i in ids]

    monkeypatch.setattr(albums, 'stored_rules', stored_rules)
    found, calendar = await query._stored_rules(NO_SESSION, PROJECT, [str(ALBUM), 'junk'])
    assert found == {str(ALBUM): _rule('all', FAVOURITE), 'junk': None}
    assert calendar == {}
