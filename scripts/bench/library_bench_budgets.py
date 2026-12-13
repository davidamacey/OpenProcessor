"""Time every budgeted library read against a library project and compare it with its budget.

The budgets are those of ``00_photo_library_plan.md`` section 10 (p95 server time, warm, one replica),
for the server reads that are a database statement: the constants in :data:`BUDGETS` give the 500k and
the 5M column. Each row runs its statement ``--runs`` times in each of ``--repetitions`` repetitions
(three by default) after one warm-up run, as the application role inside the project's scope, and records
the 50th, 95th and 99th percentile, the load average at the row, and the statement's
``EXPLAIN (ANALYZE, BUFFERS)`` (https://www.postgresql.org/docs/18/sql-explain.html) in
``<out>/explain/<row>.txt``. The verdict is the worst repetition's p95 against the budget. Statements are
the reads of INTERFACE section 5 written against the tables; they are not the route code, so a lane that
changes its read changes the row here too. Client times, thumbnails, previews, ingest and render
budgets are measured by other benches.

    library_bench_budgets.py --project bench-main --scale 5m --out artifacts_local/bench/lib-5m
    library_bench_budgets.py --project bench-main --scale 5m --rows people --out ...   # gate row 8

Exit code 1 when a row is over its budget. Run it under the host lock; label every result "replica".
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import math
import os
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.db.queries.library_filter import summary_buckets_sql
from src.db.repos.library_vocabulary_reads import COUNT_CAP, HELD_TOWN_CAP, NAME_LIMIT, places_sql
from src.db.repos.memory_surfaced import PICKS_OF_DAYS_SQL


SCALES: Final = ('500k', '5m')
GROUPS: Final = ('all', 'people')
WARM_UP_RUNS: Final = 1
HOST_FIELDS: Final = ('server_version', 'shared_buffers', 'work_mem', 'effective_cache_size')


@dataclass(frozen=True)
class Budget:
    """One budgeted read: the p95 budget in milliseconds at 500k and at 5M rows, and its statement."""

    name: str
    route: str
    ms_500k: float
    ms_5m: float
    statement: str
    group: str = 'all'
    needs: tuple[str, ...] = ()
    """Probe values the statement takes; a row whose probe finds nothing is skipped and says so."""
    binds_of: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None
    """The binds of a statement the service builds, from the project and the probe values."""

    def binds(self, params: Mapping[str, Any]) -> dict[str, Any]:
        return {**params, **(self.binds_of(params) if self.binds_of else {})}

    def budget(self, scale: str) -> float:
        return self.ms_500k if scale == '500k' else self.ms_5m


# the statements are fixed text with bind parameters only; nothing here is built from input
BUDGETS: Final = (
    Budget(
        'timeline_buckets', '{L}/timeline/buckets', 150, 400,
        summary_buckets_sql('vis'),
        binds_of=lambda v: {'sum_project': v['p'], 'vis': [0]},
    ),
    Budget(
        'timeline_photos', '{L}/timeline/photos (one month, 200 tiles)', 120, 250,
        'SELECT photo_key, taken_local FROM photo_state WHERE project_id = :p '
        'AND taken_local >= :month AND taken_local < :next_month '
        'AND NOT hidden AND NOT archived AND trashed_at IS NULL '
        'ORDER BY taken_local DESC NULLS LAST, photo_key DESC LIMIT 200',
        needs=('month', 'next_month'),
    ),
    Budget(
        'search', '{L}/search text + 3 filters, page 100', 300, 600,
        'SELECT st.photo_key FROM photo_search s JOIN photo_state st ON st.photo_key = s.photo_key '
        "WHERE s.project_id = :p AND st.project_id = :p AND s.doc @@ websearch_to_tsquery('simple', :word) "
        'AND st.taken_local >= :since AND st.lat IS NOT NULL '
        'AND NOT st.hidden AND NOT st.archived AND st.trashed_at IS NULL '
        'ORDER BY st.taken_local DESC NULLS LAST, st.photo_key DESC LIMIT 100',
        needs=('word', 'since'),
    ),
    Budget(
        'understand', '{L}/search/understand (the towns the sentence names: its widest read)', 100, 250,
        places_sql(()),
        needs=('word',),
        binds_of=lambda v: {
            'project': v['p'], 'names': [v['word']], 'n': NAME_LIMIT, 'cap': HELD_TOWN_CAP,
            'count_cap': COUNT_CAP,
        },
    ),
    Budget(
        'smart_album_preview', '{L}/smart_albums/preview', 300, 800,
        'SELECT count(*) AS n FROM photo_state WHERE project_id = :p AND favourite AND taken_local >= :since',
        needs=('since',),
    ),
    Budget(
        'facets', '{L}/facets (6 facets)', 250, 600,
        "SELECT 'make' AS facet, camera_make AS value, count(*) AS n FROM photo_capture WHERE project_id = :p GROUP BY 2 "
        "UNION ALL SELECT 'model', camera_model, count(*) FROM photo_capture WHERE project_id = :p GROUP BY 2 "
        "UNION ALL SELECT 'lens', lens_model, count(*) FROM photo_capture WHERE project_id = :p GROUP BY 2 "
        "UNION ALL SELECT 'year', date_part('year', taken_local)::text, count(*) FROM photo_capture WHERE project_id = :p GROUP BY 2 "
        "UNION ALL SELECT 'orientation', orientation::text, count(*) FROM photo_capture WHERE project_id = :p GROUP BY 2 "
        "UNION ALL SELECT 'located', has_location::text, count(*) FROM photo_capture WHERE project_id = :p GROUP BY 2",
    ),
    Budget(
        'map_cells', '{P}/map/cells with a library filter', 300, 700,
        'SELECT floor(lat / 0.5) AS cy, floor(lon / 0.5) AS cx, count(*) AS n FROM photo_state '
        'WHERE project_id = :p AND lat IS NOT NULL '
        'AND point(lon, lat) <@ box(point(:west, :south), point(:east, :north)) GROUP BY 1, 2',
        needs=('west', 'south', 'east', 'north'),
    ),
    Budget(
        'track', '{L}/tracks/{track_id}', 200, 300,
        'SELECT s.photo_key FROM media_tracks t JOIN photo_state s ON s.project_id = t.project_id '
        'AND s.lat IS NOT NULL AND point(s.lon, s.lat) <@ box(point(t.min_lon, t.min_lat), point(t.max_lon, t.max_lat)) '
        'WHERE t.project_id = :p AND t.track_key = :track ORDER BY s.taken_local DESC NULLS LAST, s.photo_key DESC LIMIT 200',
        needs=('track',),
    ),
    Budget(
        'people', '{L}/people', 200, 400,
        "SELECT entity_key, name, member_count FROM entity_state WHERE project_id = :p AND kind = 'person' "
        "AND state = 'active' AND NOT hidden ORDER BY member_count DESC, entity_key LIMIT 100",
        group='people',
    ),
    Budget(
        'person_photos', '{L}/people/{person_id}/photos page', 150, 300,
        'SELECT st.photo_key FROM membership_state m JOIN photo_state st ON st.photo_key = m.subject_key '
        "WHERE m.project_id = :p AND m.entity_key = :person AND m.subject_kind = 'photo' "
        'ORDER BY st.taken_local DESC NULLS LAST, st.photo_key DESC LIMIT 100',
        group='people',
        needs=('person',),
    ),
    Budget(
        'folder_tree', '{L}/folders (one level: names by loose index scan, each count capped at 10,000)', 500, 1500,
        'WITH RECURSIVE kids(n, seg) AS ('
        "(SELECT 1, split_part(substr(p.storage_key, :cut), '/', 1) FROM photos p WHERE p.project_id = :p "
        'AND p.storage_key COLLATE "C" >= CAST(:base AS text) AND p.storage_key COLLATE "C" < CAST(:high AS text) '
        "AND strpos(substr(p.storage_key, :cut), '/') > 0 ORDER BY p.storage_key COLLATE \"C\" LIMIT 1) "
        "UNION ALL SELECT kids.n + 1, split_part(substr(nx.storage_key, :cut), '/', 1) FROM kids "
        'CROSS JOIN LATERAL (SELECT p.storage_key FROM photos p WHERE p.project_id = :p '
        "AND p.storage_key COLLATE \"C\" >= CAST(:base AS text) || kids.seg || '0' "
        'AND p.storage_key COLLATE "C" < CAST(:high AS text) '
        "AND strpos(substr(p.storage_key, :cut), '/') > 0 ORDER BY p.storage_key COLLATE \"C\" LIMIT 1) nx "
        'WHERE kids.n < 501) '
        'SELECT k.seg, c.n FROM kids k CROSS JOIN LATERAL (SELECT count(*) AS n FROM (SELECT 1 FROM photos p '
        'WHERE p.project_id = :p AND p.storage_key COLLATE "C" >= CAST(:base AS text) || k.seg || \'/\' '
        "AND p.storage_key COLLATE \"C\" < CAST(:base AS text) || k.seg || '0' LIMIT 10001) q) c ORDER BY k.n",
        needs=('base', 'high', 'cut'),
    ),
    Budget(
        'folder_list', '{L}/timeline/photos of one folder (folder set), page 100', 150, 300,
        'SELECT s.photo_key, s.taken_local FROM photo_state s WHERE s.project_id = :p '
        'AND s.trashed_at IS NULL AND NOT s.hidden AND NOT s.archived '
        'AND s.photo_key IN (SELECT p.photo_key FROM photos p WHERE p.project_id = :p '
        'AND p.storage_key COLLATE "C" >= CAST(:leaf AS text) AND p.storage_key COLLATE "C" < CAST(:leaf_high AS text)) '
        'ORDER BY s.taken_local DESC NULLS LAST, s.photo_key DESC LIMIT 100',
        needs=('leaf', 'leaf_high'),
    ),
    Budget(
        'today', '{L}/today (the picks of the day and the day before)', 60, 120,
        PICKS_OF_DAYS_SQL.text,
        binds_of=lambda v: {
            'project': v['p'],
            'days': [dt.datetime.now(dt.UTC).date(), dt.datetime.now(dt.UTC).date() - dt.timedelta(days=1)],
        },
    ),
    Budget(
        'today_pick', 'the daily pick: one page of 500 candidate memories', 250, 500,
        'SELECT d.entity_key, d.kind, d.period_start, d.period_end, d.stage, es.state, d.score_terms '
        'FROM memory_details d JOIN entity_state es ON es.entity_key = d.entity_key '
        "AND es.project_id = :p AND es.kind = 'memory' "
        'JOIN LATERAL (SELECT 1 FROM membership_state m JOIN photo_state s ON s.photo_key = m.subject_key '
        "WHERE m.entity_key = d.entity_key AND m.project_id = :p AND m.subject_kind = 'photo' "
        'AND NOT s.hidden AND NOT s.archived AND s.trashed_at IS NULL LIMIT 1) shown ON true '
        "WHERE d.project_id = :p AND d.stage = 'ready' AND es.state <> 'dismissed' "
        'ORDER BY d.period_start DESC, d.entity_key DESC LIMIT 500',
    ),
    Budget(
        'cleanup', '{L}/cleanup (near copies not the best of their stack: count and bytes, capped at 10,001)', 200, 500,
        'SELECT count(*) AS n, COALESCE(sum(p.size_bytes), 0)::bigint AS bytes FROM ('
        'SELECT s.photo_key FROM near_dup_members nm JOIN near_dup_groups g ON g.id = nm.group_id '
        "AND g.reason = 'near_copy' JOIN photo_state s ON s.photo_key = nm.member_id "
        "WHERE nm.purpose = 'dedup' AND nm.run_id = (SELECT r.id FROM near_dup_runs r WHERE r.project_id = :p "
        "AND r.level = 'image' AND r.status = 'current' LIMIT 1) AND s.project_id = :p "
        'AND s.photo_key <> COALESCE(g.auto_top_key, g.representative_id) '
        'AND NOT s.hidden AND NOT s.archived AND s.trashed_at IS NULL LIMIT 10001) t '
        'JOIN photos p ON p.photo_key = t.photo_key',
    ),
)  # fmt: skip

# one probe: the statement that finds the value, and the names it gives (None rows mean "not there")
PROBES: Final = {
    'month': (
        "SELECT bucket AS month, (bucket + interval '1 month')::date AS next_month FROM sum_timeline_now "
        "WHERE project_id = :p AND vis = 0 AND bucket > DATE '0001-01-01' GROUP BY bucket HAVING sum(n) > 0 "
        'ORDER BY sum(n) DESC, bucket LIMIT 1 OFFSET 0'
    ),
    'since': (
        "SELECT (max(taken_local) - interval '3 years')::date AS since FROM photo_state WHERE project_id = :p"
    ),
    'word': (
        "SELECT word FROM ts_stat('SELECT doc FROM photo_search WHERE project_id = ''' || :p || ''' LIMIT 20000') "
        'ORDER BY ndoc DESC, word OFFSET 10 LIMIT 1'
    ),
    'box': (
        'SELECT percentile_cont(0.25) WITHIN GROUP (ORDER BY lon) AS west, '
        'percentile_cont(0.25) WITHIN GROUP (ORDER BY lat) AS south, '
        'percentile_cont(0.75) WITHIN GROUP (ORDER BY lon) AS east, '
        'percentile_cont(0.75) WITHIN GROUP (ORDER BY lat) AS north '
        'FROM (SELECT lat, lon FROM photo_state WHERE project_id = :p AND lat IS NOT NULL LIMIT 20000) g'
    ),
    'folder': (
        "SELECT b AS base, left(b, -1) || '0' AS high, length(b) + 1 AS cut, "
        "regexp_replace(k, '[^/]*$', '') AS leaf, left(regexp_replace(k, '[^/]*$', ''), -1) || '0' AS leaf_high "
        "FROM (SELECT storage_key AS k, split_part(storage_key, '/', 1) || '/' AS b FROM photos "
        'WHERE project_id = :p ORDER BY photo_key DESC LIMIT 1) t'
    ),
    'track': 'SELECT track_key AS track FROM media_tracks WHERE project_id = :p ORDER BY track_key LIMIT 1',
    'person': (
        "SELECT entity_key AS person FROM entity_state WHERE project_id = :p AND kind = 'person' "
        'ORDER BY member_count DESC, entity_key LIMIT 1'
    ),
}
PROBE_OF: Final = {
    'month': 'month', 'next_month': 'month', 'since': 'since', 'word': 'word',
    'west': 'box', 'south': 'box', 'east': 'box', 'north': 'box', 'track': 'track', 'person': 'person',
    'base': 'folder', 'high': 'folder', 'cut': 'folder', 'leaf': 'folder', 'leaf_high': 'folder',
}  # fmt: skip


def percentile(values: Sequence[float], q: float) -> float:
    """The nearest-rank ``q`` quantile (0 < q <= 1) of ``values``."""
    if not values:
        raise ValueError('no values')
    if not 0 < q <= 1:
        raise ValueError(f'quantile {q} is not in (0, 1]')
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def verdict(p95_by_repetition: Sequence[float], budget_ms: float) -> str:
    """``pass`` when every repetition's p95 is within the budget, else ``over``."""
    return 'pass' if max(p95_by_repetition) <= budget_ms else 'over'


def select_rows(group: str) -> tuple[Budget, ...]:
    if group not in GROUPS:
        raise ValueError(f'--rows must be one of {GROUPS}, not {group!r}')
    return tuple(b for b in BUDGETS if group in ('all', b.group))


def probes_needed(rows: Sequence[Budget]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(PROBE_OF[n] for b in rows for n in b.needs))


def row_summary(
    budget: Budget, scale: str, repetitions: Sequence[Sequence[float]], load: float
) -> dict[str, Any]:
    """The report row of one budget from the timings (milliseconds) of each repetition."""
    pooled = [t for rep in repetitions for t in rep]
    p95s = [percentile(rep, 0.95) for rep in repetitions]
    return {
        'row': budget.name,
        'route': budget.route,
        'budget_p95_ms': budget.budget(scale),
        'p50_ms': round(percentile(pooled, 0.5), 2),
        'p95_ms': round(percentile(pooled, 0.95), 2),
        'p99_ms': round(percentile(pooled, 0.99), 2),
        'p95_by_repetition_ms': [round(v, 2) for v in p95s],
        'runs': len(pooled),
        'load_avg_1m': round(load, 2),
        'verdict': verdict(p95s, budget.budget(scale)),
    }


async def find_probes(session: Any, project: uuid.UUID, names: Sequence[str]) -> dict[str, Any]:
    """The probe values the rows need, read from the project's own data."""
    found: dict[str, Any] = {}
    for name in names:
        row = (await session.execute(text(PROBES[name]), {'p': str(project)})).mappings().first()
        if row is not None and all(v is not None for v in row.values()):
            found.update(row)
    return found


async def time_row(
    session: Any, budget: Budget, params: Mapping[str, Any], runs: int
) -> list[float]:
    """``runs`` timings in milliseconds of the statement (the first, warm-up run is not kept)."""
    statement = text(budget.statement)
    for _ in range(WARM_UP_RUNS):
        await session.execute(statement, params)
    timings: list[float] = []
    for _ in range(runs):
        started = time.perf_counter()
        await session.execute(statement, params)
        timings.append((time.perf_counter() - started) * 1000)
    return timings


async def explain_row(session: Any, budget: Budget, params: Mapping[str, Any]) -> str:
    result = await session.execute(text(f'EXPLAIN (ANALYZE, BUFFERS) {budget.statement}'), params)
    return '\n'.join(r[0] for r in result.all())


async def host_header(session: Any, project: uuid.UUID) -> dict[str, Any]:
    header: dict[str, Any] = {'cpus': os.cpu_count(), 'load_avg': os.getloadavg()}
    for name in HOST_FIELDS:
        header[name] = (await session.execute(text(f'SHOW {name}'))).scalar_one()
    header['photo_state_rows'] = (
        await session.execute(
            text('SELECT count(*) FROM photo_state WHERE project_id = :p'), {'p': str(project)}
        )
    ).scalar_one()
    return header


async def run(a: argparse.Namespace, project: uuid.UUID) -> dict[str, Any]:
    from src.db.session import async_session_factory, project_tx

    rows = select_rows(a.rows)
    out = Path(a.out)
    (out / 'explain').mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {'label': 'replica', 'scale': a.scale, 'rows': []}
    async with async_session_factory()() as session, project_tx(session, project):
        report['header'] = await host_header(session, project)
        values = await find_probes(session, project, probes_needed(rows))
        for budget in rows:
            probed = {'p': str(project), **{n: values.get(n) for n in budget.needs}}
            if any(probed[n] is None for n in budget.needs):
                report['rows'].append(
                    {
                        'row': budget.name,
                        'verdict': 'skipped',
                        'reason': f'no data for {budget.needs}',
                    }
                )
                continue
            params = budget.binds(probed)
            repetitions = [
                await time_row(session, budget, params, a.runs) for _ in range(a.repetitions)
            ]
            summary = row_summary(budget, a.scale, repetitions, os.getloadavg()[0])
            (out / 'explain' / f'{budget.name}.txt').write_text(
                await explain_row(session, budget, params)
            )
            report['rows'].append(summary)
    (out / 'bench.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
    return report


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--project', required=True, help='slug of the library project to time')
    parser.add_argument(
        '--scale', choices=SCALES, required=True, help='which budget column applies'
    )
    parser.add_argument(
        '--rows', choices=GROUPS, default='all', help='"people" runs the people rows only'
    )
    parser.add_argument('--runs', type=int, default=30, help='timed runs per repetition')
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--out', required=True, help='folder for bench.json and the EXPLAIN files')
    a = parser.parse_args(argv)
    if a.runs < 1 or a.repetitions < 1:
        parser.error('--runs and --repetitions must be at least 1')
    return a


async def resolve_and_run(a: argparse.Namespace) -> dict[str, Any]:
    """Resolve the slug and time the rows as the application role: the hardened images mount only
    that role's password, and every read here is one it may do."""
    from src.services.config_store.bound_project import project_id_for

    return await run(a, await project_id_for(a.project))


def main(argv: Sequence[str] | None = None) -> int:
    from src.db.engine import run_with_engine
    from src.services.projects.script_binding import bind_script_actor

    a = parse(argv)
    bind_script_actor('library bench budgets')
    report = asyncio.run(run_with_engine(resolve_and_run(a), 'op-library-bench'))
    for row in report['rows']:
        sys.stdout.write(json.dumps(row) + '\n')
    return 1 if any(r['verdict'] == 'over' for r in report['rows']) else 0


if __name__ == '__main__':
    sys.exit(main())
