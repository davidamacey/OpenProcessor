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
overrides the predicate both ways: ``forced`` covers the photo, ``released`` frees it. A clause set
reads the decisions of all its rules in one probe of that primary key, and its person rules share one
face probe and one candidate probe (:meth:`ExclusionSql.excluded`).
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, Final

from src.db.queries.library_filter import collections, location, objects, place, text, time
from src.db.queries.library_filter.objects import LibraryScope, hiding
from src.domain.fold_face import ASSIGNED, CONFIRMED, SUGGESTED
from src.domain.library_filter import UNDATED_BUCKET
from src.domain.library_visibility import CREATED_LEVELS, PERSON_RULE, VIEW_LEVELS, ActiveRule
from src.domain.location_policy import DEFAULT_LOCATION_POLICY, serves_places, serves_towns
from src.domain.place_keys import admin1_key, country_key, locality_key, parse_place_key
from src.domain.tallies import BUCKET_SQL


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from src.db.queries.item_filter.scope import Binder, FilterScope

_COVERING = f"('{ASSIGNED}', '{CONFIRMED}', '{SUGGESTED}')"
# The faces test is a scalar subquery with LIMIT 1 on purpose: an EXISTS inside an OR is planned as a hashed
# subplan whenever the faces fit in work_mem, which reads every face of the library before the first photo
# is judged, even for a read that stops after a few hundred photos. This form is always one probe of
# ix_faces_photo_key per photo.
_UNPROCESSED: Final = (
    '(NOT EXISTS (SELECT 1 FROM analysis_ledger xl WHERE xl.photo_key = s.photo_key '
    "AND xl.kind = 'face_detector' AND xl.state = 'done') "
    'OR ((SELECT 1 FROM faces xf WHERE xf.photo_key = s.photo_key LIMIT 1) IS NOT NULL '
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
VIEW_REVISIONS_SQL = (
    'SELECT rule_id, revision, updated_at, subject_kind FROM exclusion_rules '
    'WHERE project_id = :project AND enabled AND level = ANY(CAST(:levels AS text[])) '
    'ORDER BY rule_id'
)
"""The id, revision, last change (a PATCH, or a person's decision under the rule) and kind of each
enabled rule of the view levels, in id order (at most 200 rows; ``uq_exclusion_rules_rule_id``)."""
PERSON_MERGES_SQL = (
    "SELECT md5(coalesce(string_agg(entity_key::text || '>' || merged_into::text, ',' "
    "ORDER BY entity_key), '')) FROM entity_state WHERE project_id = :project "
    "AND kind = 'person' AND merged_into IS NOT NULL"
)
"""A fingerprint of the library's person merges (``ix_entity_state_list``, led by project and kind):
every merge, and every merge undone, changes it."""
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
LIVE_DECISION_PHOTOS_SQL = (
    'SELECT DISTINCT c.photo_key FROM public.op_rule_decision_claims(:rule_id) AS c '
    'WHERE NOT EXISTS (SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id) '
    'ORDER BY c.photo_key'
)
"""The photos with a live ``exclusion_forced`` or ``exclusion_released`` claim naming one rule by its
wire id (``ix_claims_exclusion_rule``, read for the bound project by the definer function: ``->>`` is
not leakproof; then ``uq_claims_withdraws`` per claim): what an undo of a delete refolds, whatever the
delete's own list holds."""
RULE_TALLIES_SQL = (
    'SELECT r.rule_key, '
    '(SELECT count(*) FROM photo_exclusions d WHERE d.rule_key = r.rule_key '
    'AND d.project_id = r.project_id) AS n_reviewed, '
    '(SELECT count(DISTINCT c.photo_key) FROM exclusion_candidates c WHERE c.rule_key = r.rule_key '
    'AND c.project_id = r.project_id '
    'AND NOT EXISTS (SELECT 1 FROM photo_exclusions d WHERE d.photo_key = c.photo_key '
    'AND d.rule_key = c.rule_key AND d.project_id = c.project_id)) AS n_candidates '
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


def subject_days(subject: Mapping[str, Any]) -> list[int]:
    """The ``month * 100 + day`` values a yearly date rule covers: a date and its span, or a holiday's days as
    they were worked out for the library's country when the rule was made (``days``). A holiday rule that holds
    none covers nothing it could name, so it is refused rather than guessed.

    Raises:
        ValueError: a holiday rule without its days, or a date no year has."""
    if subject.get('holiday') is not None:
        days = subject.get('days')
        if not days:
            msg = 'annual_date: a holiday rule holds no days (it was not worked out for a country)'
            raise ValueError(msg)
        return sorted({int(d) for d in days})
    return annual_days(int(subject['month']), int(subject['day']), int(subject.get('span_days', 0)))


def _person_tests(persons: str | None, rule_keys: str | None, kept: str = '') -> list[str]:
    """The person test of one or several person rules: a face of one of ``persons`` (a SQL array of
    live person keys) assigned, confirmed or in the question band, or a candidate of one of
    ``rule_keys`` (a SQL array); ``kept`` is a further test on the candidate's ``xc.rule_key``."""
    tests = []
    if persons is not None:
        tests.append(
            'EXISTS (SELECT 1 FROM faces xf JOIN face_state xfs ON xfs.face_key = xf.face_key '  # nosec B608  constant fragments; values are bound
            f'WHERE xf.photo_key = s.photo_key AND xfs.person_entity_key = ANY({persons}) '
            f'AND xfs.person_state IN {_COVERING})'
        )
    if rule_keys is not None:
        tests.append(
            'EXISTS (SELECT 1 FROM exclusion_candidates xc '  # nosec B608  constant fragments; values are bound
            f'WHERE xc.rule_key = ANY({rule_keys}) AND xc.photo_key = s.photo_key{kept})'
        )
    return tests


def _person(rule: ActiveRule, b: Binder) -> str:
    tests = _person_tests(
        None if rule.person_key is None else f'ARRAY[{b.bind(rule.person_key, cast="bigint")}]',
        None if rule.rule_key is None else f'ARRAY[{b.bind(rule.rule_key, cast="bigint")}]',
    )
    return '(' + ' OR '.join(tests) + ')' if tests else 'FALSE'


def _place_key(subject: Mapping[str, Any]) -> str:
    """The place key of a place rule without a ``bbox``."""
    country, admin1, locality = (subject.get(k) for k in ('country_code', 'admin1', 'locality'))
    if locality is not None:
        return locality_key(int(locality))
    if admin1 is not None:
        if country is None:
            msg = 'place: a region (admin1) needs its country_code'
            raise ValueError(msg)
        return admin1_key(country, admin1)
    if country is not None:
        return country_key(country)
    msg = 'place: give a country, a region, a locality or a bbox'
    raise ValueError(msg)


def _place(subject: Mapping[str, Any], scope: FilterScope, b: Binder) -> str:
    kept_out = hiding(scope)
    bbox = subject.get('bbox')
    if bbox is not None:
        return f'({location.in_bbox(tuple(float(v) for v in bbox), kept_out, b)})'
    return place.condition('place', 'contains_any', [_place_key(subject)], kept_out, b)


def _annual(subject: Mapping[str, Any], b: Binder) -> str:
    return annual_condition(subject_days(subject), b)


def annual_condition(days: Sequence[int], b: Binder, alias: str = 's') -> str:
    """The photos taken on any of ``days`` (``month * 100 + day``) of any year: the one test of a yearly rule,
    shared by the exclusion rules and the ``holiday`` field of a smart album. ``alias`` is the ``photo_state``
    the test reads (``s``; a track's video is ``vs``)."""
    taken = f'{alias}.taken_local'
    month_day = f"date_part('month', {taken})::integer * 100 + date_part('day', {taken})::integer"
    return f'({taken} IS NOT NULL AND ({month_day}) = ANY({b.bind(days, cast="integer[]")}))'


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


def _video_dates(rule: ActiveRule, b: Binder) -> str | None:
    """The date test of ``rule`` over the video of a track: the video's photo state (``photo_state vs``, the
    row a video's capture time lives in, as a photo's) is taken inside the rule's local days. The other kinds
    have no test here: a video is covered by the photo rules, and the track reads that follow the video's
    place or person read the video's photo, not the track."""
    subject = rule.subject
    if rule.subject_kind == 'date_range':
        start, end = b.bind(subject['from']), b.bind(subject['to'])
        return (
            f'(vs.taken_local >= CAST({start} AS timestamp) '
            f"AND vs.taken_local < CAST({end} AS timestamp) + interval '1 day')"
        )
    if rule.subject_kind == 'annual_date':
        return annual_condition(subject_days(subject), b, alias='vs')
    return None


_ZONE_MARGIN: Final = "interval '14 hours'"
"""The widest UTC offset: a track's UTC span meets a local date when it meets that date's day widened
by this on both sides (fail closed: a track near midnight is dropped rather than shown)."""
_TOWN_REACH_DEG: Final = 1.0
"""How far from a town a position can be and still be resolved to it, in degrees of latitude: the
places job resolves a position to its nearest town within 100 km (``places.MAX_KM``), and a degree of
latitude is 111 km. A longitude degree shrinks with ``cos(latitude)``."""
_BOX_SLACK_DEG: Final = 0.01
"""A box rule widened by about a kilometre, the rounding of ``store_coarse``."""


def _track_box() -> str:
    """The track's box widened by :data:`_TOWN_REACH_DEG` (a ``box`` over ``media_tracks t``)."""
    r = _TOWN_REACH_DEG
    lon = f'{r} / cos(radians(least(85.0, greatest(abs(t.min_lat), abs(t.max_lat)) + {r})))'
    return (
        f'box(point(t.min_lon - {lon}, t.min_lat - {r}), point(t.max_lon + {lon}, t.max_lat + {r}))'
    )


def _track_in_place(subject: Mapping[str, Any], b: Binder) -> str:
    """A track's box meets the place: a box rule's box, or the reach of a town of the named country,
    region or locality (``geo_places`` through ``ix_geo_places_point``, one probe per track)."""
    bbox = subject.get('bbox')
    if bbox is not None:
        w, s, e, n = (b.bind(float(v), cast='double precision') for v in bbox)
        d = _BOX_SLACK_DEG
        return (
            f'(t.min_lon <= {e} + {d} AND t.max_lon >= {w} - {d} '
            f'AND t.min_lat <= {n} + {d} AND t.max_lat >= {s} - {d})'
        )
    key = parse_place_key(_place_key(subject))
    if key.level == 'country':
        town = f'g.country_code = {b.bind(key.country)}'
    elif key.level == 'admin1':
        town = f'g.country_code = {b.bind(key.country)} AND g.admin1_code = {b.bind(key.admin1)}'
    else:
        town = f'g.geonames_id = {b.bind(key.geonames_id, cast="integer")}'
    return f'EXISTS (SELECT 1 FROM geo_places g WHERE point(g.lon, g.lat) <@ {_track_box()} AND {town})'  # nosec B608  constant fragments; values are bound


def _track_in_dates(rule: ActiveRule, b: Binder) -> str | None:
    """A track's UTC span meets the local days of a date rule (``None`` for the other kinds)."""
    subject = rule.subject
    if rule.subject_kind == 'date_range':
        first = f"(CAST({b.bind(subject['from'])} AS timestamp) AT TIME ZONE 'UTC')"
        last = f"(CAST({b.bind(subject['to'])} AS timestamp) AT TIME ZONE 'UTC')"
        return (
            f'(t.end_utc >= {first} - {_ZONE_MARGIN} '
            f"AND t.start_utc < {last} + interval '1 day' + {_ZONE_MARGIN})"
        )
    if rule.subject_kind == 'annual_date':
        days = subject_days(subject)
        month_days = [f'{d // 100:02d}-{d % 100:02d}' for d in days]
        span = (
            f"generate_series(date_trunc('day', (t.start_utc AT TIME ZONE 'UTC') - {_ZONE_MARGIN}), "
            f"(t.end_utc AT TIME ZONE 'UTC') + {_ZONE_MARGIN}, interval '1 day') xd(d)"
        )
        return (
            f"EXISTS (SELECT 1 FROM {span} WHERE to_char(xd.d, 'MM-DD') = "  # nosec B608  constant fragments; values are bound
            f'ANY({b.bind(month_days, cast="text[]")}))'
        )
    return None


def track_view_clauses(rules: Sequence[ActiveRule], scope: FilterScope, b: Binder) -> list[str]:
    """The conjuncts that keep a track card out of every track surface under hide-level rules (over
    ``media_tracks t`` with its video ``library_videos v`` and the video's ``photo_state vs`` left joined): the
    track whole, never clipped, when its span meets a hidden date, its box meets a hidden place, or its
    video was taken on a hidden date. A person, class, text or album rule has no row on a track and never covers one.
    Under the location policy ``drop`` no place is stored and no place rule may be enabled."""
    tests: list[str] = []
    for rule in rules:
        if rule.level not in VIEW_LEVELS:
            continue
        if rule.subject_kind == 'place':
            if (scope.location_policy or DEFAULT_LOCATION_POLICY) != 'drop':
                tests.append(_track_in_place(rule.subject, b))
        elif (dates := _track_in_dates(rule, b)) is not None:
            tests.append(dates)
            if (video := _video_dates(rule, b)) is not None:
                tests.append(f'(t.video_key IS NOT NULL AND {video})')
    return [f'NOT COALESCE(({" OR ".join(tests)}), false)'] if tests else []


_OPEN_FACE_WORK: Final = (
    'SELECT xl.photo_key FROM analysis_ledger xl WHERE xl.project_id = {project} '
    "AND xl.kind IN ('face_detector', 'face_grouping') AND xl.state <> 'done'"
)
"""The photos whose faces are not yet detected or grouped (``ix_analysis_ledger_open``). It names every
photo :data:`_UNPROCESSED` covers because every path that adds a photo to a library writes its
``face_detector`` row ``pending`` (and a still its ``face_grouping`` row) in the photo's transaction
(INTERFACE section 7, the M7 ruling as amended for videos; ``store_new_photos``, its callers pinned by
``tests/library/test_library_photo_writers.py``), so no library photo lacks a detector row and the hidden
set never reads the library for one. A video's ``face_grouping`` row is written when its analysis finishes,
and until then its open detector row keeps it hidden."""


def _annual_keys(subject: Mapping[str, Any], project: str, b: Binder) -> str:
    """The photos taken on the days of a yearly date in each year the library holds photos of (the
    years of ``sum_timeline_now``, which equals a ``GROUP BY`` of ``photo_state``): one range of
    ``ix_photo_state_taken`` per year and day. A 29 February in a common year reads the 1st of March,
    a superset the caller's test narrows. The day's end is computed beside its start in a lateral subquery
    with a LIMIT, which is not flattened into the join: ``day + interval`` is not leakproof, so as a qual under
    row-level security it would not be an index condition
    (https://www.postgresql.org/docs/18/ddl-rowsecurity.html)."""
    days = subject_days(subject)
    undated = b.bind(UNDATED_BUCKET, cast='date')
    return (
        "SELECT s.photo_key FROM (SELECT DISTINCT date_part('year', xt.bucket)::integer AS y "  # nosec B608  constant fragments; values are bound
        f'FROM sum_timeline_now xt WHERE xt.project_id = {project} AND xt.bucket > {undated}) xy '
        f'CROSS JOIN unnest({b.bind(days, cast="integer[]")}) AS xd(d) '
        'CROSS JOIN LATERAL (SELECT CAST(make_date(xy.y, xd.d / 100, 1) + (mod(xd.d, 100) - 1) AS '
        'timestamp) AS day, CAST(make_date(xy.y, xd.d / 100, 1) + mod(xd.d, 100) AS timestamp) AS day_end '
        'LIMIT 1) xs '
        f'JOIN photo_state s ON s.project_id = {project} AND s.taken_local >= xs.day '
        'AND s.taken_local < xs.day_end'
    )


def _place_keys(
    subject: Mapping[str, Any], scope: FilterScope, project: str, b: Binder
) -> list[str]:
    """The photos of a place rule: a box through ``ix_photo_state_location``, a country, region or town
    through ``ix_photo_places_filter`` (a town's country and region from ``geo_places``, primary key).
    A town rule covers the rows of the town's region that keep no town (all of its rows where the location
    policy keeps none), as :func:`_place` tests one photo."""
    bbox = subject.get('bbox')
    if not serves_places(scope.location_policy or DEFAULT_LOCATION_POLICY):
        return [f'SELECT s.photo_key FROM photo_state s WHERE s.project_id = {project}']  # nosec B608  constant fragments; values are bound
    if bbox is not None:
        box = location.in_bbox(tuple(float(v) for v in bbox), hiding(scope), b)
        return [f'SELECT s.photo_key FROM photo_state s WHERE s.project_id = {project} AND {box}']  # nosec B608  constant fragments; values are bound
    key = parse_place_key(_place_key(subject))
    rows = f'SELECT xp.photo_key FROM photo_places xp WHERE xp.project_id = {project} '  # nosec B608  constant fragments; values are bound
    if key.level == 'country':
        return [f'{rows}AND xp.country_code = {b.bind(key.country)}']
    if key.level == 'admin1':
        return [
            f'{rows}AND xp.country_code = {b.bind(key.country)} AND xp.admin1 = {b.bind(key.admin1)}'
        ]
    geonames_id = b.bind(key.geonames_id, cast='integer')
    one = f'(SELECT * FROM geo_places WHERE geonames_id = {geonames_id}) xg'  # nosec B608  constant fragments; values are bound
    towns = serves_towns(scope.location_policy or DEFAULT_LOCATION_POLICY)
    # one read per index range: the town's own rows, and the region's rows that keep no town
    kept = (
        (' AND xp.geonames_id = xg.geonames_id', ' AND xp.geonames_id IS NULL') if towns else ('',)
    )
    town = (
        f'SELECT xp.photo_key FROM {one} JOIN LATERAL ({rows}AND xp.country_code = xg.country_code '  # nosec B608  constant fragments; values are bound
        'AND xp.admin1 {admin1}{town}) xp ON TRUE'
    )
    return [
        read
        for t in kept
        for read in (
            town.format(admin1='= xg.admin1_code', town=t),
            town.format(admin1='IS NULL', town=t) + ' WHERE xg.admin1_code IS NULL',
        )
    ]


def _album_keys(rule: ActiveRule, project: str, b: Binder) -> list[str]:
    """The photos of an album rule (primary key of ``membership_state``, led by the album's key)."""
    if rule.album_id is None:
        return []
    album = (
        f'SELECT entity_key FROM entities WHERE project_id = {project} '  # nosec B608  constant fragments; values are bound
        f"AND entity_id = {b.bind(rule.album_id, cast='uuid')} AND kind = 'album'"
    )
    return [
        (
            f'SELECT xm.subject_key FROM membership_state xm WHERE xm.entity_key = ({album}) '  # nosec B608  constant fragments; values are bound
            "AND xm.subject_kind = 'photo'"
        )
    ]


def _class_keys(name: str, scope: FilterScope, project: str, b: Binder) -> list[str]:
    """The photos holding an object of a class family (``ix_item_state_class_updated``, led by the
    project and the class, then the primary key of ``items``) and the videos with a track of one of
    its names (``ix_video_object_tracks_class``, led by the project and the class name; a video holds
    many tracks of one class, hence ``DISTINCT``)."""
    families = scope.class_families if isinstance(scope, LibraryScope) else {}
    if name not in families:
        msg = f'class_name: {name!r} was not resolved for this request'
        raise ValueError(msg)
    if not families[name]:
        return []
    names = scope.class_family_names.get(name) if isinstance(scope, LibraryScope) else None
    if not names:
        msg = f'class_name: the names of {name!r} were not resolved for this request'
        raise ValueError(msg)
    return [
        (
            'SELECT xi.photo_key FROM item_state xst JOIN items xi ON xi.item_key = xst.item_key '  # nosec B608  constant fragments; values are bound
            f'WHERE xst.project_id = {project} AND xi.project_id = {project} '
            f'AND xst.class_id = ANY({b.bind(list(families[name]), cast="integer[]")})'
        ),
        (
            'SELECT DISTINCT xv.photo_key FROM video_object_tracks xv '  # nosec B608  constant fragments; values are bound
            f'WHERE xv.project_id = {project} '
            f'AND xv.class_name = ANY({b.bind(list(names), cast="text[]")})'
        ),
    ]


def _rule_keys(rule: ActiveRule, scope: FilterScope, project: str, b: Binder) -> list[str]:
    """The statements that read the photos ``rule``'s subject may cover, each through its own index."""
    subject = rule.subject
    kind = rule.subject_kind
    if kind == PERSON_RULE:
        if rule.person_key is None:
            return []
        return [
            (
                'SELECT xf.photo_key FROM face_state xfs JOIN faces xf ON xf.face_key = xfs.face_key '  # nosec B608  constant fragments; values are bound
                f'WHERE xfs.person_entity_key = {b.bind(rule.person_key, cast="bigint")} '
                f'AND xfs.person_state IN {_COVERING}'
            )
        ]
    if kind == 'class':
        return _class_keys(subject['class_name'], scope, project, b)
    if kind == 'text':
        return [
            (
                'SELECT xm.photo_key FROM public.op_photos_matching('  # nosec B608  constant fragments; values are bound
                f"websearch_to_tsquery('{text.CONFIG}', {b.bind(str(subject['text']).strip())})) "
                'AS xm(photo_key)'
            )
        ]
    if kind == 'date_range':
        between = time.condition('taken_at', 'between', [subject['from'], subject['to']], scope, b)
        dated = (
            f'SELECT s.photo_key FROM photo_state s WHERE s.project_id = {project} AND {between}'  # nosec B608  constant fragments; values are bound
        )
        return [dated]
    if kind == 'annual_date':
        return [_annual_keys(subject, project, b)]
    if kind == 'place':
        return _place_keys(subject, scope, project, b)
    if kind == 'album':
        return _album_keys(rule, project, b)
    msg = f'exclusion rule: the kind {kind!r} is not served'
    raise ValueError(msg)


def hidden_keys_sql(rules: Sequence[ActiveRule], scope: FilterScope, b: Binder) -> str:
    """The photo keys the hide-level ``rules`` may take out of the views, as one ``UNION``: each
    rule's subject read through its own index (:func:`_rule_keys`), the photos forced under a saved
    rule (``ix_photo_exclusions_rule``), the candidates of a saved person rule (the unique index of
    ``exclusion_candidates``, led by ``rule_key``) and, while a person rule hides, the photos whose
    faces are not yet processed (:data:`_OPEN_FACE_WORK`). A superset: the caller keeps the photos
    the view clauses leave out, so a released decision frees a photo there. Its cost follows the
    photos the rules cover, not the library."""
    hiding = [r for r in rules if r.level in VIEW_LEVELS]
    project = _project_of(scope, b)
    reads = _covering_reads(hiding, scope, project, b)
    if any(r.subject_kind == PERSON_RULE for r in hiding):
        reads.append(_OPEN_FACE_WORK.format(project=project))
    return _union(reads)


def shared_left_out_keys_sql(rules: Sequence[ActiveRule], scope: FilterScope, b: Binder) -> str:
    """The photo keys the share rule may leave out of the shown photos, as one ``UNION``: the photos each
    block- or hide-level rule may cover (each subject through its own index, the forced decisions, the candidates
    of a person rule), the photos whose faces are not yet processed (:data:`_OPEN_FACE_WORK`, which names every one
    the rule's ``processed`` test fails) and the videos (``ix_photo_state_videos``). A superset: the caller keeps
    the photos the rule leaves out. Its cost follows the photos the rule leaves out, not the library."""
    creating = [r for r in rules if r.level in CREATED_LEVELS]
    project = _project_of(scope, b)
    videos = (
        'SELECT xv.photo_key FROM photo_state xv '  # nosec B608  constant fragments; values are bound
        f"WHERE xv.project_id = {project} AND xv.media_kind = 'video'"
    )
    return _union(
        [
            *_covering_reads(creating, scope, project, b),
            _OPEN_FACE_WORK.format(project=project),
            videos,
        ]
    )


def _project_of(scope: FilterScope, b: Binder) -> str:
    if scope.project_id is None:
        msg = 'the photos a rule covers need a scope bound to a project'
        raise ValueError(msg)
    return b.bind(scope.project_id, cast='uuid')


def _covering_reads(
    rules: Sequence[ActiveRule], scope: FilterScope, project: str, b: Binder
) -> list[str]:
    """The reads of the photos ``rules`` may cover: each subject through its own index, the photos
    forced under a saved rule and the candidates of a saved person rule."""
    reads = [read for r in rules for read in _rule_keys(r, scope, project, b)]
    saved = [r.rule_key for r in rules if r.rule_key is not None]
    if saved:
        reads.append(
            'SELECT xpe.photo_key FROM photo_exclusions xpe '  # nosec B608  constant fragments; values are bound
            f"WHERE xpe.rule_key = ANY({b.bind(saved, cast='bigint[]')}) AND xpe.decision = 'forced'"
        )
    swept = [r.rule_key for r in rules if r.subject_kind == PERSON_RULE and r.rule_key is not None]
    if swept:
        reads.append(
            'SELECT xc.photo_key FROM exclusion_candidates xc '  # nosec B608  constant fragments; values are bound
            f'WHERE xc.rule_key = ANY({b.bind(swept, cast="bigint[]")})'
        )
    return reads


def _union(reads: Sequence[str]) -> str:
    return ' UNION '.join(f'({r})' for r in reads) if reads else 'SELECT NULL::bigint WHERE FALSE'


def rule_counts_sql(rules: Sequence[ActiveRule], scope: FilterScope, b: Binder) -> str:
    """One row: per rule (``n0``, ``n1``, ...) how many photos outside the trash it covers, then
    (``waiting``) how many are not yet checked for faces while a person rule is among ``rules``
    (else 0). Each count reads the photos its rule's kind may cover through its own index and probes
    ``photo_state`` once per such photo (:func:`hidden_count_sql`), so its cost follows what the
    rule covers, never a pass over the library (audit M6); the waiting count reads the face work as
    the hidden set does."""
    project = _project_of(scope, b)
    sql = ExclusionSql(scope, b)
    base = (f's.project_id = {project}', 's.trashed_at IS NULL')
    columns = [
        f'({hidden_count_sql(_union(_covering_reads([r], scope, project, b)), (*base, sql.excluded([r])))}) AS n{i}'
        for i, r in enumerate(rules)
    ]
    if any(r.subject_kind == PERSON_RULE for r in rules):
        # a photo with both rows open is one photo
        open_work = (
            f'SELECT DISTINCT xw.photo_key FROM ({_OPEN_FACE_WORK.format(project=project)}) xw'  # nosec B608  constant fragments
        )
        waiting = hidden_count_sql(open_work, (*base, sql.unprocessed()))
        columns.append(f'({waiting}) AS waiting')
    else:
        columns.append('0 AS waiting')
    return 'SELECT ' + ', '.join(columns)


def _hidden_rows(candidates: str, where: Sequence[str], columns: str) -> str:
    """``columns`` of the candidate photos ``where`` keeps, one primary-key probe of ``photo_state``
    per candidate: the ``LIMIT`` keeps the lateral read a probe (a subquery with a ``LIMIT`` is not
    pulled up into a join, so a large candidate set never turns it into a scan of the library;
    PostgreSQL 18, 7.2.1.5 "LATERAL Subqueries")."""
    return (
        f'FROM ({candidates}) AS xh(photo_key) CROSS JOIN LATERAL (SELECT {columns} '  # nosec B608  constant fragments; values are bound
        f'FROM photo_state s WHERE s.photo_key = xh.photo_key AND {" AND ".join(where)} LIMIT 1) h'
    )


def hidden_photos_sql(candidates: str, where: Sequence[str]) -> str:
    """The keys of the candidate photos ``where`` keeps, as a statement another one reads from."""
    return f'SELECT xh.photo_key {_hidden_rows(candidates, where, "1 AS one")}'  # nosec B608  constant fragments


def covered_photos_sql(rules: Sequence[ActiveRule], scope: FilterScope, b: Binder) -> str:
    """The keys of the photos ``rules`` cover, a person's decisions included, each once."""
    project = _project_of(scope, b)
    covered = ExclusionSql(scope, b).excluded(rules)
    return hidden_photos_sql(
        _union(_covering_reads(rules, scope, project, b)), (f's.project_id = {project}', covered)
    )


def left_out_fingerprint_sql(left_out: str) -> str:
    """How many photos the ``left_out`` statement names and the largest of their keys (0 for none):
    what a stored result computed under a view compares to see that what the rules hide moved."""
    return f'SELECT count(*), coalesce(max(xlo.photo_key), 0) FROM ({left_out}) xlo'  # nosec B608  constant fragments


def hidden_count_sql(candidates: str, where: Sequence[str]) -> str:
    """How many of the candidate photos ``where`` keeps."""
    return f'SELECT count(*) {_hidden_rows(candidates, where, "1 AS one")}'  # nosec B608  constant fragments


def hidden_months_sql(candidates: str, where: Sequence[str]) -> str:
    """Per bucket of ``sum_timeline`` (its own :data:`~src.domain.tallies.BUCKET_SQL`: the month's
    first day, ``0001-01-01`` for the photos with no date) how many of the candidate photos ``where``
    keeps."""
    return (
        f'SELECT {BUCKET_SQL} AS bucket, count(*) AS n '  # nosec B608  constant fragments
        f'{_hidden_rows(candidates, where, "s.taken_local")} GROUP BY 1'
    )


class ExclusionSql:
    """The :class:`~src.domain.library_visibility.RuleSql` of one statement: the rules' tests over
    ``photo_state s``, their values bound through the statement's own binder."""

    def __init__(self, scope: FilterScope, b: Binder) -> None:
        self._scope = scope
        self._b = b

    def excluded(self, rules: Sequence[ActiveRule]) -> str:
        """Whether any of ``rules`` covers the photo: an unsaved rule (a preview) by its predicate, the
        saved ones as :meth:`_decided` combines them."""
        tests = [f'({predicate(r, self._scope, self._b)})' for r in rules if r.rule_key is None]
        saved = [r for r in rules if r.rule_key is not None]
        if saved:
            tests.insert(0, self._decided(saved))
        return f'({" OR ".join(tests)})' if tests else 'FALSE'

    def _decided(self, rules: Sequence[ActiveRule]) -> str:
        """The saved rules with the person's decisions on the photo, read in one probe of the primary
        key of ``photo_exclusions`` (``photo_key``, then ``rule_key = ANY``): a ``forced`` decision on
        any of them covers the photo; otherwise a rule covers it by its predicate unless the photo is
        ``released`` from that rule. The person rules share one face probe and one candidate probe
        (over the persons and rules not released), so a set of rules adds no probe per rule beyond the
        ones its other kinds read on their own tables (PostgreSQL 18, 9.24 "Subquery Expressions":
        ``EXISTS``, ``= ANY``; an aggregate without ``GROUP BY`` answers one row, so the decisions read
        as one row even when the photo has none)."""
        b = self._b
        keys = b.bind([r.rule_key for r in rules], cast='bigint[]')
        tests = [
            f'(({predicate(r, self._scope, b)}) '
            f'AND NOT {b.bind(r.rule_key, cast="bigint")} = ANY(xdec.released))'
            for r in rules
            if r.subject_kind != PERSON_RULE
        ]
        persons = [r for r in rules if r.subject_kind == PERSON_RULE]
        if persons:
            live = [(r.rule_key, r.person_key) for r in persons if r.person_key is not None]
            unreleased = None
            if live:
                pairs = (
                    f'unnest({b.bind([k for k, _ in live], cast="bigint[]")}, '
                    f'{b.bind([p for _, p in live], cast="bigint[]")}) AS xu(k, p)'
                )
                unreleased = f'ARRAY(SELECT xu.p FROM {pairs} WHERE NOT xu.k = ANY(xdec.released))'  # nosec B608  constant fragments; values are bound
            person_keys = b.bind([r.rule_key for r in persons], cast='bigint[]')
            tests.extend(
                _person_tests(unreleased, person_keys, ' AND NOT xc.rule_key = ANY(xdec.released)')
            )
        return (
            'EXISTS (SELECT 1 FROM (SELECT '  # nosec B608  constant fragments; values are bound
            "coalesce(bool_or(xpe.decision = 'forced'), false) AS forced, "
            "coalesce(array_agg(xpe.rule_key) FILTER (WHERE xpe.decision = 'released'), "
            "'{}'::bigint[]) AS released FROM photo_exclusions xpe "
            f'WHERE xpe.photo_key = s.photo_key AND xpe.rule_key = ANY({keys})) xdec '
            f'WHERE xdec.forced OR {" OR ".join(tests)})'
        )

    def unprocessed(self) -> str:
        """No ``face_detector`` ledger row ``done``, or faces and no ``face_grouping`` row ``done``
        (the primary key of ``analysis_ledger``; ``analyser_id`` is ignored)."""
        return _UNPROCESSED
