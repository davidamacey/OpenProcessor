"""``library_rule/1``: the grammar against the served fields, and the compiler's AND, OR and NOT."""

from __future__ import annotations

import re
import uuid
from typing import Any

import pytest

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import FAMILIES, LibraryScope, compile_rule, rule_fields
from src.domain.holidays import holiday_token
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_rules import MAX_CONDITIONS, MAX_DEPTH, RuleError, validate_rule, values_of
from src.domain.library_rules_schema import RuleFieldSpecRow


PERSON = str(uuid.uuid4())
SCOPE = LibraryScope(
    project_id=uuid.uuid4(),
    location_policy='store',
    class_families={'car': (3, 7), 'boat': ()},
    class_family_names={'car': ('car', 'van'), 'boat': ()},
    person_keys={PERSON: 11},
)
# one valid value per value kind (the pick field takes its closed list)
SAMPLES: dict[str, Any] = {
    'bool': True,
    'number': 30,
    'date_range': ['2019-06-01', ''],
    'text': 'harbour',
    'string_list': ['car'],
}
# the served table of the card, field -> (value_kind, operators)
SERVED = {
    'taken_at': ('date_range', ('between',)),
    'taken_within_days': ('number', ('lte',)),
    'on_this_day': ('bool', ('is',)),
    'year': ('string_list', ('in',)),
    'class_name': ('string_list', ('contains_any', 'contains_all', 'contains_none')),
    'keyword': ('string_list', ('contains_any', 'contains_all', 'contains_none')),
    'camera_model': ('string_list', ('in', 'not_in')),
    'lens_model': ('string_list', ('in', 'not_in')),
    'favourite': ('bool', ('is',)),
    'archived': ('bool', ('is',)),
    'has_location': ('bool', ('is',)),
    'pick': ('string_list', ('in',)),
    'place': ('string_list', ('contains_any', 'contains_none')),
    'text': ('text', ('matches',)),
    'person': ('string_list', ('contains_any', 'contains_all', 'contains_none')),
    'event': ('string_list', ('in',)),
    'trip': ('string_list', ('in',)),
    'holiday': ('string_list', ('in',)),
    'calendar_event': ('string_list', ('in', 'summary_contains')),
    'album': ('string_list', ('in',)),
    'not_in_album': ('bool', ('is',)),
    'has_keyword': ('bool', ('is',)),
    'utility': ('bool', ('is',)),
    'cleanup': ('bool', ('is',)),  # L-CU: the near-copy category of the clean-up page
}


def _value(row: RuleFieldSpecRow) -> Any:
    if row.choices:
        return [row.choices[0]]
    if row.field == 'year':
        return ['2019']
    if row.field == 'place':
        return ['country:PT']
    if row.field == 'person':
        return [PERSON]
    if row.field in ('event', 'trip', 'album'):
        return [PERSON]
    if row.field == 'holiday':
        return [holiday_token('Good Friday', [403, 418])]
    if row.field == 'calendar_event':
        return [PERSON]
    return SAMPLES[row.value_kind]


def _cond(field: str, op: str, value: Any) -> dict[str, Any]:
    return {'field': field, 'op': op, 'value': value}


def _rule(*rules: dict[str, Any], match: str = 'all') -> dict[str, Any]:
    return {'match': match, 'rules': list(rules)}


def _fault(rule: Any, kind: str = 'smart_album', fields: Any = None) -> RuleError:
    with pytest.raises(RuleError) as caught:
        validate_rule(rule, fields or rule_fields(), kind=kind)
    return caught.value


def test_the_served_fields_are_the_table_of_the_card() -> None:
    served = {f: (r.value_kind, r.operators) for f, r in rule_fields().items()}
    # the meaning search is the registry's own row (a saved search's; no family compiles it)
    assert served == {**SERVED, 'meaning': ('text', ('matches', 'like_photo'))}


@pytest.mark.parametrize(
    ('field', 'op'), [(f, op) for f, (_k, ops) in SERVED.items() for op in ops]
)
def test_every_field_and_operator_validates_and_compiles(field: str, op: str) -> None:
    row = rule_fields()[field]
    rule = _rule(_cond(field, op, _value(row)))
    validate_rule(rule, rule_fields(), kind='smart_album')
    sql = compile_rule(rule, SCOPE, Binder())
    assert sql.startswith('(')
    assert sql.endswith(')')


def test_nesting_to_the_depth_limit_and_one_more() -> None:
    leaf = _cond('favourite', 'is', True)
    rule: dict[str, Any] = _rule(leaf)
    for _ in range(MAX_DEPTH - 1):
        rule = _rule({'group': rule})
    validate_rule(rule, rule_fields(), kind='smart_album')
    fault = _fault(_rule({'group': rule}))
    assert fault.path == 'rules[0].group.rules[0].group.rules[0].group'


def test_the_condition_limit() -> None:
    leaf = _cond('favourite', 'is', True)
    validate_rule(_rule(*[leaf] * MAX_CONDITIONS), rule_fields(), kind='smart_album')
    fault = _fault(_rule(*[leaf] * MAX_CONDITIONS, {'group': _rule(leaf)}))
    assert fault.path == f'rules[{MAX_CONDITIONS}].group.rules[0]'


def test_the_error_names_the_json_path() -> None:
    rule = _rule(
        _cond('favourite', 'is', True),
        {'group': _rule(_cond('taken_within_days', 'lte', 'soon'), match='none')},
    )
    assert _fault(rule).path == 'rules[1].group.rules[0].value'
    assert _fault(_rule(_cond('favourite', 'eq', True))).path == 'rules[0].op'
    assert _fault({'match': 'some', 'rules': []}).path == 'match'
    assert _fault(_rule(_cond('pick', 'in', ['maybe']))).path == 'rules[0].value'
    assert _fault(_rule(_cond('taken_at', 'between', ['', '']))).path == 'rules[0].value'
    assert _fault(_rule({'field': 'favourite', 'op': 'is'})).path == 'rules[0]'


def test_geo_is_not_served() -> None:
    fault = _fault(_rule(_cond('geo', 'within_bbox', [[0.0, 0.0, 1.0, 1.0]])))
    assert (fault.path, fault.message) == ('rules[0].field', "unknown field 'geo'")


def test_a_semantic_field_is_refused_in_a_smart_album_only() -> None:
    fields = {
        **rule_fields(),
        'meaning': RuleFieldSpecRow('meaning', 'Looks like', 'text', ('contains',), semantic=True),
    }
    rule = _rule(_cond('meaning', 'contains', 'a red car'))
    assert _fault(rule, 'smart_album', fields).path == 'rules[0].field'
    validate_rule(rule, fields, kind='saved_search')


def test_a_forgotten_person_is_accepted_and_matches_nothing() -> None:
    rule = _rule(_cond('person', 'contains_any', ['forgotten']), match='any')
    validate_rule(rule, rule_fields(), kind='smart_album')
    assert compile_rule(rule, SCOPE, Binder()) == '(FALSE)'
    unserved = {f: r for f, r in rule_fields().items() if f != 'person'}
    validate_rule(rule, unserved, kind='smart_album')
    assert _fault(_rule(_cond('person', 'contains_any', ['p1'])), fields=unserved).path == (
        'rules[0].field'
    )


def test_any_is_or_and_none_is_not_of_or() -> None:
    a, b = _cond('favourite', 'is', True), _cond('archived', 'is', False)
    assert compile_rule(_rule(a, b), SCOPE, Binder()) == '(s.favourite AND NOT s.archived)'
    assert compile_rule(_rule(a, b, match='any'), SCOPE, Binder()) == (
        '(s.favourite OR NOT s.archived)'
    )
    assert compile_rule(_rule(a, b, match='none'), SCOPE, Binder()) == (
        'NOT (s.favourite OR NOT s.archived)'
    )


def test_every_condition_is_null_free() -> None:
    """A condition is a bare NOT NULL flag, an EXISTS (or a parenthesised OR of two, the objects of a photo's
    items and of a video's tracks), or opens with a NOT NULL guard, so ``NOT``
    never turns a NULL into a dropped photo (each family's own null rule; the database tier proves
    the counts). ``s.photo_key IN (SELECT <definer key function>(...))`` is the one membership shape:
    both sides are ``bigint NOT NULL`` keys (``photo_state`` and ``photo_search`` primary keys), so the
    test is never NULL and ``NOT IN`` has no NULL member to trap (PostgreSQL 18, 9.25.2 ``IN``:
    https://www.postgresql.org/docs/18/functions-subquery.html#FUNCTIONS-SUBQUERY-IN)."""
    guarded = re.compile(
        r'^\(?(NOT )?(\(?s\.taken_local IS NOT NULL|EXISTS|s\.(favourite|archived)$|'
        r's\.pick = ANY|s\.lat IS (NOT )?NULL|\(\(?EXISTS|\(FALSE|'
        r's\.photo_key IN \(SELECT public\.op_photos_matching\()'
    )
    for field, (_kind, ops) in SERVED.items():
        row = rule_fields()[field]
        for op in ops:
            family = next(f for f in FAMILIES.values() if row in f.rule_fields)
            sql = family.condition(field, op, _value(row), SCOPE, Binder())
            assert guarded.match(sql), f'{field} {op}: {sql}'


def test_an_all_group_compiles_to_the_sql_of_the_equal_filter() -> None:
    f = LibraryFilterSpec(
        taken_from='2019-06-01',
        taken_to='2019-08-31',
        favourite=True,
        keyword=('Travel',),
        camera_model=('X100V',),
        has_location=True,
        class_name=('car',),
    )
    b = Binder()
    conjuncts = [c for fam in FAMILIES.values() for c in fam.clauses(f, SCOPE, b)]
    rule = _rule(
        _cond('taken_at', 'between', ['2019-06-01', '2019-08-31']),
        _cond('favourite', 'is', True),
        _cond('keyword', 'contains_all', ['Travel']),
        _cond('camera_model', 'in', ['X100V']),
        _cond('has_location', 'is', True),
        _cond('class_name', 'contains_all', ['car']),
    )
    rb = Binder()
    assert compile_rule(rule, SCOPE, rb) == '(' + ' AND '.join(conjuncts) + ')'
    assert rb.params == b.params


def test_the_class_names_a_rule_asks() -> None:
    rule = _rule(
        _cond('class_name', 'contains_any', ['car']),
        {'group': _rule(_cond('class_name', 'contains_none', ['boat', 'car']))},
    )
    assert values_of(rule, 'class_name') == ['car', 'boat', 'car']
