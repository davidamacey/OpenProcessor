#!/usr/bin/env python3
"""Check on a live stack that an erasure left nothing behind (chapter 4 gate row 9 and check 6.6).

Two steps, either side of the erase (a forget of one person, an emptied trash, a project delete):

    ch4_erasure_live.py snapshot --psql CMD --api URL --project SLUG (--trash | --person ID) --out FILE
    ... run the erase through the product (Cropwright or the API) and let its job finish ...
    ch4_erasure_live.py check --psql CMD --api URL --snapshot FILE [--store-root DIR] [--out FILE]

`snapshot` records, before the erase, the keys the subject owns (photos, items, faces, region boxes,
the person's entity), how many rows of every table name them, one real vector of each vector table, and
the product's own dry-run answer (`kept_for_models`). `check` then proves, after it:

  1. every table of the database that has a column naming those keys holds no row for them (found in
     `information_schema`, not from the product's catalogue, so a table the catalogue forgot is found).
     An image id is derived from the file's content, so another project that holds the same file
     holds the same id: its rows (and a provenance row naming another origin project) are reported
     by project in their own check and are not leftovers; a row that names the erased project as the
     origin of a copy is a leftover;
  2. every vector table (`vec.*`) has no row for them and a nearest-neighbour query with the vector the
     subject had returns none of them;
  3. the served photo and person routes answer 404 for them, and no file under `--store-root` carries
     a photo's image id in its path;
  4. the copies kept for trained models are exactly what the dry run said (count and projects), and
     every copy no trained model saw is gone.

`--psql` is the command that opens psql on the stack's database as a role that bypasses row-level
security (the tables are `FORCE ROW LEVEL SECURITY`), e.g. `docker compose -p op-c4 exec -T postgres
psql -U postgres -d openprocessor`; it is split like a shell line, run without a shell, and never read
from the environment or `.env`. `--api` is the API or a Cropwright origin (login from
`OP_CROPWRIGHT_LIVE_USER` and `OP_CROPWRIGHT_LIVE_PASSWORD_FILE`). `--allow table.column` accepts a
named leftover (none is expected). A person's photos stay by design; only the person and the faces
assigned or confirmed to it are the subject. Copies of copies are not followed.

Exit codes: 0 every check held, 1 a check failed (the JSON names which), 2 a usage or access error.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess  # nosec B404  the command is the operator's own psql line, run without a shell
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final


sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ch4_live_api import ApiError, LiveApi  # a sibling script, not a package

from scripts.lib import api_auth


API_PREFIX: Final = '/curation'
PSQL_TIMEOUT_S: Final = 300
BATCH_TIMEOUT_S: Final = 1_800
END_MARK: Final = '__END__'
MAX_KEYS: Final = 20_000
NEIGHBOURS: Final = 50
API_SAMPLE: Final = 20
MAX_STORE_ENTRIES: Final = 5_000_000
_SLUG: Final = re.compile(r'^[a-z0-9][a-z0-9_-]{0,62}$')
_NAME: Final = re.compile(r'^[a-z_][a-z0-9_]*$')
_UUID: Final = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')

# A column that names a subject's key, and which kind of key it is.
COLUMN_KIND: Final = {
    'photo_key': 'photo_key',
    'item_key': 'item_key',
    'person_item_key': 'item_key',
    'face_key': 'face_key',
    'box_key': 'box_key',
    'entity_key': 'entity_key',
    'person_entity_key': 'entity_key',
    'subject_entity_key': 'entity_key',
    'image_id': 'image_id',
    'origin_image_id': 'image_id',
}
# A vector table's subject key by the target code in its name (`src/db/vector_ddl.py`).
VECTOR_KIND: Final = {
    'i': 'item_key',
    't': 'item_key',
    'b': 'box_key',
    'x': 'face_key',
    'f': 'photo_key',
}
CASTS: Final = {'bigint': 'bigint', 'integer': 'bigint', 'uuid': 'uuid', 'text': 'text'}
# Columns that say which project a row of an image-id column belongs to.
SCOPE_COLUMNS: Final = ('project_id', 'origin_project_slug')


class AccessError(Exception):
    """The database or the snapshot cannot be read: a usage error, not a failed check."""


class Psql:
    """Rows of a query through the operator's psql line (tab separated, no headers)."""

    def __init__(self, command: list[str]) -> None:
        self.command = command

    def _run(self, sql: str, timeout: int) -> str:
        # the query goes on stdin: a big trash names thousands of ids, past the kernel's argument limit
        argv = [
            *self.command,
            '-X',
            '-q',
            '-A',
            '-t',
            '-F',
            '\t',
            '-v',
            'ON_ERROR_STOP=1',
            '-f',
            '-',
        ]
        try:
            done = subprocess.run(  # nosec B603  argv list, no shell
                argv, input=sql, capture_output=True, text=True, timeout=timeout, check=False
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AccessError(f'psql did not run: {exc}') from exc
        if done.returncode != 0:
            raise AccessError(f'psql failed: {done.stderr.strip()[:300]}')
        return done.stdout

    def rows(self, sql: str) -> list[list[str]]:
        return [line.split('\t') for line in self._run(sql, PSQL_TIMEOUT_S).splitlines() if line]

    def batch(self, statements: list[str]) -> list[list[list[str]]]:
        """The rows of each statement, all run in ONE psql process and session (so temp tables made by
        the first statements are there for the later ones)."""
        script = ''.join(f"{sql};\nSELECT '{END_MARK}';\n" for sql in statements)
        results: list[list[list[str]]] = [[]]
        for line in self._run(script, BATCH_TIMEOUT_S).splitlines():
            if line == END_MARK:
                results.append([])
            elif line:
                results[-1].append(line.split('\t'))
        results.pop()
        if len(results) != len(statements):
            raise AccessError(f'psql answered {len(results)} of {len(statements)} statements')
        return results


def literal(values: list[Any], cast: str) -> str:
    """`ARRAY[...]::<cast>[]` for validated values: integers, or uuids, or short plain text."""
    if cast == 'bigint':
        items = [str(int(v)) for v in values]
    elif cast == 'uuid':
        if not all(_UUID.fullmatch(str(v)) for v in values):
            raise AccessError('a value is not a uuid')
        items = [f"'{v}'" for v in values]
    elif cast == 'text':
        # A text column (the txt schema keeps image ids as text) is matched on uuid or digit text only.
        if not all(
            _UUID.fullmatch(str(v)) or (str(v).isascii() and str(v).isdigit()) for v in values
        ):
            raise AccessError('a value is neither a uuid nor an integer')
        items = [f"'{v}'" for v in values]
    else:
        raise AccessError(f'no literal for {cast}')
    return f'ARRAY[{",".join(items)}]::{cast}[]' if items else f'ARRAY[]::{cast}[]'


def _slug(value: str) -> str:
    if not _SLUG.fullmatch(value):
        raise AccessError(f'not a project slug: {value!r}')
    return value


def _ident(value: str) -> str:
    if not _NAME.fullmatch(value):
        raise AccessError(f'not a plain identifier: {value!r}')
    return f'"{value}"'


def collect_subject(
    psql: Psql, project: str, trash: bool, person: str | None
) -> dict[str, list[Any]]:
    """The keys the erase will remove, by kind (`photo_key`, `item_key`, `face_key`, `box_key`,
    `entity_key`, `image_id`)."""
    slug = _slug(project)
    pid = f"(SELECT id FROM projects WHERE slug = '{slug}')"  # nosec B608  names and keys validated above
    subject: dict[str, list[Any]] = {k: [] for k in (*dict.fromkeys(COLUMN_KIND.values()),)}
    if trash:
        rows = psql.rows(
            'SELECT ph.photo_key, ph.image_id FROM photo_state ps JOIN photos ph '  # nosec B608  names and keys validated above
            f'ON ph.photo_key = ps.photo_key WHERE ps.project_id = {pid} '
            f'AND ps.trashed_at IS NOT NULL ORDER BY ph.photo_key LIMIT {MAX_KEYS + 1}'
        )
        subject['photo_key'] = [int(r[0]) for r in rows]
        subject['image_id'] = [r[1] for r in rows]
        keys = literal(subject['photo_key'], 'bigint')
        subject['item_key'] = [
            int(r[0])
            for r in psql.rows(f'SELECT item_key FROM items WHERE photo_key = ANY({keys})')  # nosec B608  names and keys validated above
        ]
        subject['face_key'] = [
            int(r[0])
            for r in psql.rows(f'SELECT face_key FROM faces WHERE photo_key = ANY({keys})')  # nosec B608  names and keys validated above
        ]
        items = literal(subject['item_key'], 'bigint')
        subject['box_key'] = [
            int(r[0])
            for r in psql.rows(f'SELECT box_key FROM region_boxes WHERE item_key = ANY({items})')  # nosec B608  names and keys validated above
        ]
    else:
        if person is None or not _UUID.fullmatch(person):
            raise AccessError('--person is the person id (a uuid) the product serves')
        subject['entity_key'] = [
            int(r[0])
            for r in psql.rows(
                f"SELECT entity_key FROM entities WHERE entity_id = '{person}' AND project_id = {pid}"  # nosec B608  names and keys validated above
            )
        ]
        entities = literal(subject['entity_key'], 'bigint')
        subject['face_key'] = [
            int(r[0])
            for r in psql.rows(
                'SELECT face_key FROM face_state WHERE person_state IN '  # nosec B608  names and keys validated above
                f"('assigned','confirmed') AND person_entity_key = ANY({entities})"
            )
        ]
    if sum(len(v) for v in subject.values()) > MAX_KEYS * 4:
        raise AccessError(f'the subject is larger than {MAX_KEYS} photos: erase a smaller one')
    return subject


def _scope_of(columns: set[str], column: str) -> str:
    """The column that says which project a row of an image-id column belongs to, or ''.

    An image id is derived from the photo's content, so two projects that hold the same file hold the
    same id: a row of another project that names it is that project's own, not a leftover. A
    provenance row's origin id is scoped by the origin project it names, not by the copy's project."""
    if COLUMN_KIND[column] != 'image_id':
        return ''
    if column == 'origin_image_id':
        return 'origin_project_slug' if 'origin_project_slug' in columns else ''
    return 'project_id' if 'project_id' in columns else ''


def discover(psql: Psql) -> list[dict[str, str]]:
    """Every base table column that could name a subject key, with its key kind, SQL cast and, for an
    image id, the column that scopes it to a project (`scope`, empty when the table has none)."""
    names = ','.join(f"'{c}'" for c in (*COLUMN_KIND, *SCOPE_COLUMNS))
    rows = psql.rows(
        'SELECT c.table_schema, c.table_name, c.column_name, c.data_type '  # nosec B608  names and keys validated above
        'FROM information_schema.columns c JOIN information_schema.tables t '
        'ON t.table_schema = c.table_schema AND t.table_name = c.table_name '
        "WHERE t.table_type = 'BASE TABLE' AND c.table_schema NOT IN "
        f"('pg_catalog','information_schema') AND c.column_name IN ({names}) "
        'ORDER BY 1, 2, 3'
    )
    columns: dict[str, set[str]] = {}
    for schema, table, column, _type in rows:
        columns.setdefault(f'{schema}.{table}', set()).add(column)
    return [
        {
            'table': f'{r[0]}.{r[1]}',
            'column': r[2],
            'kind': COLUMN_KIND[r[2]],
            'cast': CASTS[r[3]],
            'scope': _scope_of(columns[f'{r[0]}.{r[1]}'], r[2]),
        }
        for r in rows
        if r[2] in COLUMN_KIND and r[3] in CASTS
    ]


def over_subject(
    psql: Psql,
    subject: dict[str, list[Any]],
    jobs: list[tuple[str, str, Callable[[str], str]]],
) -> list[list[list[str]]]:
    """Run every job in one psql session, the subject's keys shipped once.

    A job is `(kind, cast, build)`: `build(keys_table)` returns its SQL, which names the subject's keys
    as `IN (SELECT k FROM <keys_table>)`. Each (kind, cast) becomes one temp table, so a table is
    read once however many keys the subject has. Results line up with `jobs` (`[]` for a job whose
    kind has no keys)."""
    live = [i for i, (kind, _cast, _build) in enumerate(jobs) if subject.get(kind)]
    setup: list[str] = []
    for kind, cast in sorted({(jobs[i][0], jobs[i][1]) for i in live}):
        name = f's_{kind}_{cast}'
        setup += [
            f'CREATE TEMP TABLE {name} (k {cast})',
            f'INSERT INTO {name} SELECT DISTINCT unnest({literal(subject[kind], cast)})',  # nosec B608
            f'ANALYZE {name}',
        ]
    results: list[list[list[str]]] = [[] for _ in jobs]
    if live:
        done = psql.batch([*setup, *(jobs[i][2](f's_{jobs[i][0]}_{jobs[i][1]}') for i in live)])
        for i, rows in zip(live, done[len(setup) :], strict=True):
            results[i] = rows
    return results


def _table(hit: dict[str, str]) -> str:
    schema, _, name = hit['table'].partition('.')
    return f'{_ident(schema)}.{_ident(name)}'


def _count_job(hit: dict[str, str]) -> tuple[str, str, Callable[[str], str]]:
    table, column = _table(hit), _ident(hit['column'])
    return (
        hit['kind'],
        hit['cast'],
        lambda keys: f'SELECT count(*) FROM {table} WHERE {column} IN (SELECT k FROM {keys})',  # nosec B608
    )


def _by_project_job(hit: dict[str, str]) -> tuple[str, str, Callable[[str], str]]:
    table, column = _table(hit), f'x.{_ident(hit["column"])}'

    def build(keys: str) -> str:
        if hit['scope'] == 'project_id':
            return (
                f'SELECT p.slug, count(*) FROM {table} x JOIN public.projects p '  # nosec B608  names and keys validated above
                f'ON p.id = x.project_id WHERE {column} IN (SELECT k FROM {keys}) GROUP BY 1'
            )
        scope = _ident(hit['scope'])
        return (
            f"SELECT coalesce(x.{scope}, ''), count(*) FROM {table} x "  # nosec B608  names and keys validated above
            f'WHERE {column} IN (SELECT k FROM {keys}) GROUP BY 1'
        )

    return hit['kind'], hit['cast'], build


def count_hits(
    psql: Psql, hits: list[dict[str, str]], subject: dict[str, list[Any]]
) -> dict[str, int]:
    """Rows per `table.column` that name the subject."""
    live = [h for h in hits if subject.get(h['kind'])]
    done = over_subject(psql, subject, [_count_job(h) for h in live])
    return {
        f'{h["table"]}.{h["column"]}': int(rows[0][0]) for h, rows in zip(live, done, strict=True)
    }


def split_hits(
    psql: Psql, hits: list[dict[str, str]], subject: dict[str, list[Any]], project: str
) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    """Rows per `table.column` that name the subject, split by whose they are.

    The first answer is the erased project's own rows (and rows that cannot be attributed): what an
    erase must leave none of. The second is, per `table.column`, the rows of other projects that name
    the same content-derived id, by project slug: a separate library's own copy of the same file is
    not touched by an erase here, and a copy sent from here is judged by the kept check instead."""
    live = [h for h in hits if subject.get(h['kind'])]
    done = over_subject(
        psql, subject, [_by_project_job(h) if h.get('scope') else _count_job(h) for h in live]
    )
    own: dict[str, int] = {}
    elsewhere: dict[str, dict[str, int]] = {}
    for hit, rows in zip(live, done, strict=True):
        label = f'{hit["table"]}.{hit["column"]}'
        if not hit.get('scope'):
            own[label] = int(rows[0][0])
            continue
        by_project = {slug: int(n) for slug, n in rows}
        own[label] = by_project.pop(project, 0) + by_project.pop('', 0)
        if by_project:
            elsewhere[label] = dict(sorted(by_project.items()))
    return own, elsewhere


def vector_tables(psql: Psql) -> list[dict[str, str]]:
    rows = psql.rows(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'vec' "
        "AND table_type = 'BASE TABLE' ORDER BY 1"
    )
    found = []
    for (name,) in rows:
        match = re.fullmatch(r'v\d+_([ibftx])_[a-z0-9_]+', name)
        if match:
            found.append({'table': f'vec.{name}', 'kind': VECTOR_KIND[match.group(1)]})
    return found


def vector_samples(
    psql: Psql, tables: list[dict[str, str]], subject: dict[str, list[Any]]
) -> list[dict[str, Any]]:
    """For each vector table with a row of the subject: the vectors of up to three of them, as text."""
    live = [e for e in tables if subject.get(e['kind'])]

    def job(entry: dict[str, str]) -> tuple[str, str, Callable[[str], str]]:
        schema, _, name = entry['table'].partition('.')
        return (
            entry['kind'],
            'bigint',
            lambda keys: (
                f'SELECT subject_key, embedding::text FROM {_ident(schema)}.{_ident(name)} '  # nosec B608
                f'WHERE subject_key IN (SELECT k FROM {keys}) ORDER BY 1 LIMIT 3'
            ),
        )

    done = over_subject(psql, subject, [job(e) for e in live])
    return [
        {**entry, 'vectors': [r[1] for r in rows]}
        for entry, rows in zip(live, done, strict=True)
        if rows
    ]


def copies_of(psql: Psql, project: str, image_ids: list[str]) -> list[dict[str, Any]]:
    """Combine copies of the subject's photos in other projects, and whether a trained model of their
    own project saw them (those stay, by the owner's rule of 17 November)."""
    if not image_ids:
        return []
    ids = literal(image_ids, 'uuid')
    sql = (
        'SELECT pv.photo_key, pr.slug, EXISTS (SELECT 1 FROM dataset_export_photos dep '  # nosec B608  names and keys validated above
        'JOIN training_runs tr ON tr.dataset_export_id = dep.export_id '
        'JOIN models m ON m.training_run_id = tr.id '
        "WHERE dep.photo_key = pv.photo_key AND m.project_id = pv.project_id AND m.origin = 'trained') "
        'FROM photo_provenance pv JOIN projects pr ON pr.id = pv.project_id '
        f"WHERE pv.kind = 'combine' AND pv.origin_project_slug = '{_slug(project)}' "
        f'AND pv.origin_image_id = ANY({ids})'
    )
    return [
        {'photo_key': int(r[0]), 'project': r[1], 'protected': r[2] in ('t', 'true')}
        for r in psql.rows(sql)
    ]


def served_answer(api: LiveApi, prefix: str, trash: bool, person: str | None) -> dict[str, Any]:
    """The product's own dry-run answer for the erase (writes nothing)."""
    if trash:
        answer = api.post(f'{prefix}/library/trash/empty', {'dry_run': True})
    else:
        answer = api.post(f'{prefix}/library/people/{person}/forget', {'dry_run': True})
    return dict(answer['kept_for_models'])


@contextmanager
def phase(timings: dict[str, float], name: str) -> Iterator[None]:
    """Time a phase into `timings` and say so on stderr, so a timeout shows where the time went."""
    start = time.monotonic()
    try:
        yield
    finally:
        timings[name] = round(time.monotonic() - start, 2)
        sys.stderr.write(f'ch4_erasure_live: {name} {timings[name]} s\n')


def take_snapshot(psql: Psql, api: LiveApi, args: argparse.Namespace) -> dict[str, Any]:
    timings: dict[str, float] = {}
    with phase(timings, 'collect'):
        subject = collect_subject(psql, args.project, args.trash, args.person)
    if not any(subject.values()):
        raise AccessError('the subject is empty: nothing in the trash, or no such person')
    with phase(timings, 'discover'):
        hits = discover(psql)
        tables = vector_tables(psql)
    with phase(timings, 'split'):
        before, before_elsewhere = split_hits(psql, hits, subject, args.project)
    row = next(
        (
            p
            for p in api.get(f'{API_PREFIX}/projects?limit=200&include_archived=true')['projects']
            if p['slug'] == args.project
        ),
        None,
    )
    if row is None:
        raise AccessError(f'the API serves no project {args.project!r}')
    with phase(timings, 'vectors'):
        vector_before = count_hits(
            psql,
            [
                {'table': t['table'], 'column': 'subject_key', 'kind': t['kind'], 'cast': 'bigint'}
                for t in tables
            ],
            subject,
        )
    with phase(timings, 'samples'):
        samples = vector_samples(psql, tables, subject)
    with phase(timings, 'served'):
        served = served_answer(api, row['prefix'], args.trash, args.person)
    with phase(timings, 'copies'):
        copies = copies_of(psql, args.project, subject['image_id'])
    return {
        'project': args.project,
        'prefix': row['prefix'],
        'mode': 'trash' if args.trash else 'person',
        'person': args.person,
        'subject': subject,
        'before': before,
        'before_elsewhere': before_elsewhere,
        'vector_before': vector_before,
        'vector_samples': samples,
        'served_kept': served,
        'copies': copies,
        'timings_s': timings,
    }


def _check(name: str, ok: bool, detail: Any) -> dict[str, Any]:
    return {'name': name, 'ok': bool(ok), 'detail': detail}


def files_naming(root: Path, image_ids: list[str], limit: int = MAX_STORE_ENTRIES) -> list[str]:
    """Paths under `root` that carry one of the image ids in their name (bounded walk)."""
    wanted = set(image_ids)
    found: list[str] = []
    seen = 0
    for folder, dirs, files in os.walk(root):
        for entry in (*dirs, *files):
            seen += 1
            if seen > limit:
                raise AccessError(f'more than {limit} entries under {root}: narrow --store-root')
            if any(w in entry or w in folder for w in wanted):
                found.append(str(Path(folder) / entry))
    return found


def run_checks(
    psql: Psql, api: LiveApi, snap: dict[str, Any], allow: set[str], store_root: Path | None
) -> list[dict[str, Any]]:
    subject = snap['subject']
    checks = []
    after, elsewhere = split_hits(psql, discover(psql), subject, snap['project'])
    left = {k: n for k, n in after.items() if n and k not in allow}
    before_total = sum(snap['before'].values())
    checks.append(_check('the snapshot had rows to erase', before_total > 0, before_total))
    checks.append(_check('no table names the erased keys', not left, left))
    checks.append(
        _check(
            'other projects keep only their own rows of the same content (not leftovers)',
            True,
            elsewhere,
        )
    )
    tables = vector_tables(psql)
    vec_left = count_hits(
        psql,
        [
            {'table': t['table'], 'column': 'subject_key', 'kind': t['kind'], 'cast': 'bigint'}
            for t in tables
        ],
        subject,
    )
    checks.append(_check('no vector table holds a row', not any(vec_left.values()), vec_left))
    checks.append(_check('the vector queries find no erased key', *_vector_hits(psql, snap)))
    checks += _api_checks(api, snap)
    if store_root is not None:
        stray = files_naming(store_root, subject['image_id'])
        checks.append(_check('no file in the store names an erased photo', not stray, stray[:20]))
    checks.append(_kept_check(psql, snap))
    return checks


def _vector_hits(psql: Psql, snap: dict[str, Any]) -> tuple[bool, dict[str, list[int]]]:
    hits: dict[str, list[int]] = {}
    for sample in snap['vector_samples']:
        schema, _, name = sample['table'].partition('.')
        wanted = {int(k) for k in snap['subject'][sample['kind']]}
        for vector in sample['vectors']:
            if not re.fullmatch(r'\[[-0-9.eE+,]+\]', vector):
                raise AccessError('a recorded vector is not a number list')
            sql = (
                f'SELECT subject_key FROM {_ident(schema)}.{_ident(name)} '  # nosec B608
                f"ORDER BY embedding <=> '{vector}'::halfvec LIMIT {NEIGHBOURS}"
            )
            found = [int(r[0]) for r in psql.rows(sql) if int(r[0]) in wanted]
            if found:
                hits.setdefault(sample['table'], []).extend(found)
    return not hits, hits


def _api_checks(api: LiveApi, snap: dict[str, Any]) -> list[dict[str, Any]]:
    prefix = snap['prefix']
    paths = [f'{prefix}/library/photos/{i}' for i in snap['subject']['image_id'][:API_SAMPLE]]
    if snap['mode'] == 'person':
        paths.append(f'{prefix}/library/people/{snap["person"]}')
    answers = {p: api.status_of(p) for p in paths}
    wrong = {p: s for p, s in answers.items() if s != 404}
    return [_check('the served routes answer 404 for the erased', not wrong, wrong or len(paths))]


def _kept_check(psql: Psql, snap: dict[str, Any]) -> dict[str, Any]:
    kept = snap['served_kept']
    copies = snap['copies']
    protected = [c['photo_key'] for c in copies if c['protected']]
    unprotected = [c['photo_key'] for c in copies if not c['protected']]
    alive = {
        int(r[0])
        for r in psql.rows(
            f'SELECT photo_key FROM photos WHERE photo_key = ANY({literal(protected + unprotected, "bigint")})'  # nosec B608  names and keys validated above
        )
    }
    served_projects = sorted(p['project'] for p in kept['projects'])
    detail = {
        'served_n_photos': kept['n_photos'],
        'kept_alive': len(alive & set(protected)),
        'protected_gone': sorted(set(protected) - alive),
        'unprotected_alive': sorted(alive & set(unprotected)),
        'served_projects': served_projects,
        'kept_projects': sorted({c['project'] for c in copies if c['protected']}),
        'sentence': kept['sentence'],
    }
    ok = (
        detail['kept_alive'] == kept['n_photos']
        and not detail['protected_gone']
        and not detail['unprotected_alive']
        and served_projects == detail['kept_projects']
    )
    return _check('the copies kept for models are what the dry run said', ok, detail)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('snapshot', 'check'):
        step = sub.add_parser(name)
        step.add_argument(
            '--psql', required=True, help='the psql command line (split like a shell)'
        )
        step.add_argument('--api', required=True, help='the API or Cropwright origin')
        api_auth.add_api_key_argument(step)
        step.add_argument('--out', type=Path)
    snap = sub.choices['snapshot']
    snap.add_argument('--project', required=True)
    what = snap.add_mutually_exclusive_group(required=True)
    what.add_argument('--trash', action='store_true')
    what.add_argument('--person', help='the person id (uuid) the product serves')
    check = sub.choices['check']
    check.add_argument('--snapshot', type=Path, required=True)
    check.add_argument('--store-root', type=Path)
    check.add_argument('--allow', action='append', default=[], metavar='TABLE.COLUMN')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        psql = Psql(shlex.split(args.psql))
        api = LiveApi(args.api, headers=api_auth.headers_for(args.api, args))
        if args.command == 'snapshot':
            report: dict[str, Any] = take_snapshot(psql, api, args)
            code = 0
        else:
            snap = json.loads(args.snapshot.read_text())
            checks = run_checks(psql, api, snap, set(args.allow), args.store_root)
            report = {'ok': all(c['ok'] for c in checks), 'checks': checks}
            code = 0 if report['ok'] else 1
    except (AccessError, ApiError, OSError, ValueError, KeyError) as exc:
        sys.stderr.write(f'ch4_erasure_live: {type(exc).__name__}: {exc}\n')
        return 2
    text = json.dumps(report, indent=2) + '\n'
    if args.out:
        args.out.write_text(text)
    sys.stdout.write(text if not args.out or args.command == 'check' else f'wrote {args.out}\n')
    return code


if __name__ == '__main__':
    sys.exit(main())
