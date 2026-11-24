"""The SQL of the exclusion rules: one predicate per rule kind over ``photo_state s``, the decision
override, the fail-closed test, and the statements that read the rules.

Not a family of the registry: a rule is not a filter field, and only the two clause sets of
:mod:`src.domain.library_visibility` combine these tests
(:class:`ExclusionSql` is their :class:`~src.domain.library_visibility.RuleSql`). Every predicate is
TRUE or FALSE, never NULL, and each reaches an index:

- person: the person's faces that are assigned, confirmed or in the question band (``suggested``),
  through ``ix_faces_photo_key`` and the primary key of ``face_state``, bound to the live end of the
  person's merge chain; or a candidate of the rule (the unique index of ``exclusion_candidates``,
  which leads with ``rule_key, photo_key``);
- class: the objects family's ``condition`` (``ix_items_photo_key``, the primary key of ``item_state``);
- text: the text family's ``condition`` (the GIN index of ``photo_search``);
- date range: the time family's ``condition`` on ``s.taken_local``;
- yearly date: the month and day of ``s.taken_local``, a test on the row the list reads;
- place: the place family's ``condition`` (``photo_places``, primary key) or the location family's box
  test on ``s.lat`` and ``s.lon``;
- album: the collections family's album test (``membership_state``, primary key).

A person's decision on one photo and rule (``photo_exclusions``, primary key ``(photo_key, rule_key)``)
overrides the predicate both ways: ``forced`` covers the photo, ``released`` frees it.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, Final

from src.db.queries.library_filter import collections, location, objects, place, text, time
from src.db.queries.library_filter.objects import LibraryScope
from src.domain.fold_face import ASSIGNED, CONFIRMED, SUGGESTED
from src.domain.library_visibility import VIEW_LEVELS, ActiveRule
from src.domain.place_keys import admin1_key, country_key, locality_key


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from src.db.queries.item_filter.scope import Binder, FilterScope

_COVERING = f"('{ASSIGNED}', '{CONFIRMED}', '{SUGGESTED}')"
_UNPROCESSED: Final = (
    '(NOT EXISTS (SELECT 1 FROM analysis_ledger xl WHERE xl.photo_key = s.photo_key '
    "AND xl.kind = 'face_detector' AND xl.state = 'done') "
    'OR (EXISTS (SELECT 1 FROM faces xf WHERE xf.photo_key = s.photo_key) '
    'AND NOT EXISTS (SELECT 1 FROM analysis_ledger xl WHERE xl.photo_key = s.photo_key '
    "AND xl.kind = 'face_grouping' AND xl.state = 'done')))"
)
_LEAP, _COMMON = 2000, 2001

_RULE_ROWS = (
    'SELECT r.rule_key, r.rule_id, r.subject_kind, r.subject, r.level, r.enabled, r.note, '
    'r.revision, r.created_at, r.updated_at, e.entity_id AS entity_id '
    'FROM exclusion_rules r '
    "LEFT JOIN entities e ON e.entity_key = (r.subject ->> 'entity_key')::bigint "
    'AND e.project_id = r.project_id '
    'WHERE r.project_id = :project'
)
ENABLED_RULES_SQL = _RULE_ROWS + ' AND r.enabled ORDER BY r.rule_key'
"""The enabled rules of a library (at most 200, so no index beyond the project's unique key
``uq_exclusion_rules_rule_id``) with the wire id of the person or album a rule names (``NULL`` when
that entity is gone)."""
RULES_SQL = _RULE_ROWS + ' ORDER BY r.rule_key'
"""Every rule of a library, enabled or not, as :data:`ENABLED_RULES_SQL` reads them."""
RULE_SQL = _RULE_ROWS + ' AND r.rule_id = CAST(:rule_id AS uuid)'
"""One rule by its wire id (``uq_exclusion_rules_rule_id``)."""
RULE_COUNT_SQL = 'SELECT count(*) FROM exclusion_rules WHERE project_id = :project'
INSERT_RULE_SQL = (
    'INSERT INTO exclusion_rules (project_id, rule_id, subject_kind, subject, level, enabled, note, '
    'revision) VALUES (:project, COALESCE(CAST(:rule_id AS uuid), uuidv7()), :subject_kind, '
    'CAST(:subject AS jsonb), :level, :enabled, :note, :revision) RETURNING rule_id'
)
"""A new rule; ``:rule_id`` is ``NULL`` for a new id, or the id of a deleted rule an undo brings back."""
UPDATE_RULE_SQL = (
    'UPDATE exclusion_rules SET level = :level, enabled = :enabled, note = :note, '
    'revision = revision + 1, updated_at = now() '
    'WHERE project_id = :project AND rule_key = :rule_key AND revision = :expected RETURNING rule_key'
)
"""A changed rule, only at the revision the person edited against (primary key)."""
DELETE_RULE_SQL = 'DELETE FROM exclusion_rules WHERE project_id = :project AND rule_key = :rule_key'
DELETE_ALL_RULES_SQL = 'DELETE FROM exclusion_rules WHERE project_id = :project'
DELETE_PERSON_RULES_SQL = (
    "DELETE FROM exclusion_rules WHERE project_id = :project AND subject_kind = 'person' "
    "AND (subject ->> 'entity_key')::bigint = ANY(CAST(:keys AS bigint[]))"
)
"""The rules of the persons whose keys are given (a person and every person merged into it)."""
DECIDED_PHOTOS_SQL = (
    'SELECT DISTINCT photo_key FROM photo_exclusions '
    'WHERE rule_key = ANY(CAST(:keys AS bigint[])) ORDER BY photo_key'
)
"""The photos a person decided under the rules (``ix_photo_exclusions_rule``)."""
RULE_TALLIES_SQL = (
    'SELECT r.rule_key, '
    '(SELECT count(*) FROM photo_exclusions d WHERE d.rule_key = r.rule_key) AS n_reviewed, '
    '(SELECT count(DISTINCT c.photo_key) FROM exclusion_candidates c WHERE c.rule_key = r.rule_key '
    'AND NOT EXISTS (SELECT 1 FROM photo_exclusions d WHERE d.photo_key = c.photo_key '
    'AND d.rule_key = c.rule_key)) AS n_candidates '
    'FROM exclusion_rules r WHERE r.project_id = :project AND r.rule_key = ANY(CAST(:keys AS bigint[]))'
)
"""Per rule, the photos a person decided (``ix_photo_exclusions_rule``) and the candidate photos
still waiting for a decision (``ix_exclusion_candidates_review``, then the primary key of
``photo_exclusions``)."""
AUDIT_SQL = (
    'SELECT run_at, n_photos_excluded, n_candidates, n_reviewed, n_pending_faces, thresholds, '
    'face_model, sweep_state FROM exclusion_audit WHERE rule_key = :rule_key '
    'ORDER BY run_at DESC, audit_key DESC LIMIT :limit'
)
"""The newest sweeps and nightly checks of one rule (``ix_exclusion_audit_rule``)."""
ALBUM_KEY_SQL = (
    'SELECT entity_key FROM entities WHERE project_id = :project '
    "AND entity_id = CAST(:album_id AS uuid) AND kind = 'album'"
)
"""An album's key by its wire id (the unique key of ``entities``)."""
ENTITY_ID_SQL = 'SELECT entity_id FROM entities WHERE project_id = :project AND entity_key = :key'
"""The wire id of the person or album a new rule names (primary key of ``entities``)."""
ENTITY_NAMES_SQL = (
    'SELECT entity_key, name FROM entity_state WHERE entity_key = ANY(CAST(:keys AS bigint[]))'
)
"""The names of the albums the rules name (primary key of ``entity_state``)."""


def active_rule(row: Mapping[str, Any], person_keys: Mapping[str, int | None]) -> ActiveRule:
    """A rule row of :data:`RULES_SQL` as a statement applies it: a person rule bound to the live end
    of its person in ``person_keys`` (by wire id; ``None`` when the person is gone), an album rule to
    its album's wire id."""
    entity = None if row['entity_id'] is None else str(row['entity_id'])
    kind = row['subject_kind']
    return ActiveRule(
        rule_key=int(row['rule_key']),
        subject_kind=kind,
        level=row['level'],
        subject=row['subject'],
        person_key=person_keys.get(entity) if kind == 'person' and entity else None,
        album_id=entity if kind == 'album' else None,
    )


def counts_sql(tests: Sequence[str]) -> str:
    """How many photos of the library outside the trash pass each of ``tests``, in one scan of the
    project's ``photo_state`` rows (columns ``n0``, ``n1``, ...; the project is ``:project``)."""
    columns = ', '.join(f'count(*) FILTER (WHERE {t}) AS n{i}' for i, t in enumerate(tests))
    return (
        f'SELECT {columns} FROM photo_state s '  # nosec B608  constant fragments; values are bound
        'WHERE s.project_id = CAST(:project AS uuid) AND s.trashed_at IS NULL'
    )


def tests_sql(tests: Sequence[str]) -> str:
    """The value of each of ``tests`` on one photo (``:photo_key``; columns ``t0``, ``t1``, ...)."""
    columns = ', '.join(f'({t}) AS t{i}' for i, t in enumerate(tests))
    return f'SELECT {columns} FROM photo_state s WHERE s.photo_key = :photo_key'  # nosec B608  constant fragments; values are bound


def subset_sql(where: Sequence[str]) -> str:
    """The photo keys among ``:keys`` (``= ANY``, the primary key of ``photo_state``) that pass
    ``where``."""
    tests = ' AND '.join(['s.photo_key = ANY(CAST(:keys AS bigint[]))', *where])
    return f'SELECT s.photo_key FROM photo_state s WHERE {tests}'  # nosec B608  constant fragments; values are bound


def rules_of(scope: FilterScope) -> tuple[ActiveRule, ...]:
    """The enabled rules a library scope carries (none for any other scope)."""
    return scope.exclusion_rules if isinstance(scope, LibraryScope) else ()


def annual_days(month: int, day: int, span_days: int) -> list[int]:
    """The ``month * 100 + day`` values a yearly date covers: the date and the ``span_days`` after it,
    in a leap year and in a common year (so a span over the end of February covers the 29th and the
    1st of March either way). Raises ``ValueError`` for a date no year has."""
    out: set[int] = set()
    for year in (_LEAP, _COMMON):
        try:
            first = dt.date(year, month, day)
        except ValueError:
            continue
        for i in range(span_days + 1):
            d = first + dt.timedelta(days=i)
            out.add(d.month * 100 + d.day)
    if not out:
        msg = f'annual_date: {month}-{day} is not a date of any year'
        raise ValueError(msg)
    return sorted(out)


def _person(rule: ActiveRule, b: Binder) -> str:
    tests = []
    if rule.person_key is not None:
        tests.append(
            'EXISTS (SELECT 1 FROM faces xf JOIN face_state xfs ON xfs.face_key = xf.face_key '  # nosec B608  constant fragments; values are bound
            f'WHERE xf.photo_key = s.photo_key AND xfs.person_entity_key = {b.bind(rule.person_key, cast="bigint")} '
            f'AND xfs.person_state IN {_COVERING})'
        )
    if rule.rule_key is not None:
        tests.append(
            'EXISTS (SELECT 1 FROM exclusion_candidates xc '  # nosec B608  constant fragments; values are bound
            f'WHERE xc.rule_key = {b.bind(rule.rule_key, cast="bigint")} AND xc.photo_key = s.photo_key)'
        )
    return '(' + ' OR '.join(tests) + ')' if tests else 'FALSE'


def _place(subject: Mapping[str, Any], scope: FilterScope, b: Binder) -> str:
    bbox = subject.get('bbox')
    if bbox is not None:
        return f'({location.in_bbox(tuple(float(v) for v in bbox), scope, b)})'
    country, admin1, locality = (subject.get(k) for k in ('country_code', 'admin1', 'locality'))
    if locality is not None:
        key = locality_key(int(locality))
    elif admin1 is not None:
        if country is None:
            msg = 'place: a region (admin1) needs its country_code'
            raise ValueError(msg)
        key = admin1_key(country, admin1)
    elif country is not None:
        key = country_key(country)
    else:
        msg = 'place: give a country, a region, a locality or a bbox'
        raise ValueError(msg)
    return place.condition('place', 'contains_any', [key], scope, b)


def _annual(subject: Mapping[str, Any], b: Binder) -> str:
    if subject.get('holiday') is not None:
        msg = 'annual_date: a holiday rule is not available'
        raise ValueError(msg)
    days = annual_days(int(subject['month']), int(subject['day']), int(subject.get('span_days', 0)))
    month_day = "date_part('month', s.taken_local)::integer * 100 + date_part('day', s.taken_local)::integer"
    return f'(s.taken_local IS NOT NULL AND ({month_day}) = ANY({b.bind(days, cast="integer[]")}))'


def _album(rule: ActiveRule, scope: FilterScope, b: Binder) -> str:
    if rule.album_id is None:
        return 'FALSE'
    return collections.in_album(rule.album_id, scope, b)


def predicate(rule: ActiveRule, scope: FilterScope, b: Binder) -> str:
    """The test of ``rule``'s subject alone, without a person's decisions.

    Raises:
        ValueError: a subject the rule kind cannot hold (a stored rule that no longer reads fails
            closed: the list refuses rather than shows what the rule hid).
    """
    subject = rule.subject
    kinds: dict[str, Callable[[], str]] = {
        'person': lambda: _person(rule, b),
        'class': lambda: objects.condition(
            'class_name', 'contains_any', [subject['class_name']], scope, b
        ),
        'text': lambda: text.condition('text', 'matches', subject['text'], scope, b),
        'date_range': lambda: time.condition(
            'taken_at', 'between', [subject['from'], subject['to']], scope, b
        ),
        'annual_date': lambda: _annual(subject, b),
        'place': lambda: _place(subject, scope, b),
        'album': lambda: _album(rule, scope, b),
    }
    build = kinds.get(rule.subject_kind)
    if build is None:
        msg = f'exclusion rule: the kind {rule.subject_kind!r} is not served'
        raise ValueError(msg)
    return build()


_VIDEO_TAKEN: Final = "(v.capture ->> 'taken_local')"
"""A video's local capture time as the source scan stored it (ISO text, ``YYYY-MM-DDTHH:MM:SS``)."""


def _video_excluded(rule: ActiveRule, b: Binder) -> str | None:
    """The test of ``rule`` over a video (``library_videos v``): the date kinds read the video's
    local capture date; a person, class or text rule has no face, object or text row on a video, and
    a place or album rule no position or membership, so they never cover one (``None``)."""
    subject = rule.subject
    if rule.subject_kind == 'date_range':
        start, end = b.bind(subject['from']), b.bind(subject['to'])
        return f'left({_VIDEO_TAKEN}, 10) BETWEEN {start} AND {end}'
    if rule.subject_kind == 'annual_date':
        if subject.get('holiday') is not None:
            msg = 'annual_date: a holiday rule is not available'
            raise ValueError(msg)
        days = annual_days(
            int(subject['month']), int(subject['day']), int(subject.get('span_days', 0))
        )
        month_days = [f'{d // 100:02d}-{d % 100:02d}' for d in days]
        return f'substr({_VIDEO_TAKEN}, 6, 5) = ANY({b.bind(month_days, cast="text[]")})'
    return None


def video_view_clauses(rules: Sequence[ActiveRule], b: Binder) -> list[str]:
    """The conjuncts that keep the videos of hide-level rules out of a video list (over
    ``library_videos v``; a video with no capture time is never covered)."""
    tests = [
        t for r in rules if r.level in VIEW_LEVELS and (t := _video_excluded(r, b)) is not None
    ]
    return [f'NOT COALESCE(({" OR ".join(tests)}), false)'] if tests else []


class ExclusionSql:
    """The :class:`~src.domain.library_visibility.RuleSql` of one statement: the rules' tests over
    ``photo_state s``, their values bound through the statement's own binder."""

    def __init__(self, scope: FilterScope, b: Binder) -> None:
        self._scope = scope
        self._b = b

    def excluded(self, rule: ActiveRule) -> str:
        """The rule's predicate, overridden both ways by a person's decision on the photo."""
        found = predicate(rule, self._scope, self._b)
        if rule.rule_key is None:
            return f'({found})'
        key = self._b.bind(rule.rule_key, cast='bigint')
        return (
            "COALESCE((SELECT xd.decision = 'forced' FROM photo_exclusions xd "  # nosec B608  constant fragments; values are bound
            f'WHERE xd.photo_key = s.photo_key AND xd.rule_key = {key}), {found})'
        )

    def unprocessed(self) -> str:
        """No ``face_detector`` ledger row ``done``, or faces and no ``face_grouping`` row ``done``
        (the primary key of ``analysis_ledger``; ``analyser_id`` is ignored)."""
        return _UNPROCESSED
