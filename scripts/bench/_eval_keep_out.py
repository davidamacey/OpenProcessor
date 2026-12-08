"""The ``keep_out_union`` row of the understand gate (lane L-MF, chapter 10): what the meanings keep out of
created outputs, over the judged utility truth, against one baseline.

The product keeps a photo out of a memory, a featured photo, a calendar album and the other created outputs
when it is a member of an active ``utility`` meaning or when an active meaning holds it in
``meaning_keep_out`` (a score at or above the meaning's keep-out limit but below its photo threshold). The row
reads exactly that, per photo of the judged truth (``library_eval_utility.py truth``), through the two SQL
fragments the created-output rule itself uses, as the application role bound to the project: the statement is
plan-tested the same way (``tests/db/test_meanings_build_plans.py``).

Why a baseline: today's keep-out already holds back about 3.6 percent of the ordinary photos on PE and more on
MobileCLIP (``docs/CURATION.md``, "The shipped set and the build"), so "the union keeps at most 1.0 percent of
ordinary photos out" could never pass for any step. The bar is the cost of the lane's own steps: the **extra**
ordinary photos kept out over a baseline written once, before the first step that adds or lowers a keep-out.
Every later step is scored against the same file, so two steps of 0.9 percent each cannot both pass. A raised
cut keeps fewer photos out (negative extra); the bar never sees it, so the ledger lists the photos the
baseline kept out and the library no longer does, and the recall of the union per kind now and at the baseline.

Ordinary photos are those the truth gives no class (an empty ``classes``).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from scripts.bench._eval_api import EXIT_TOO_FEW, Bar
from scripts.bench._eval_run_ch9 import not_measured, score
from scripts.bench._eval_stats import wilson
from src.db.queries.library_filter.meanings import KEEP_OUT_SQL, UTILITY_MEMBER_SQL


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

ROW: Final = 'keep_out_union'
EXTRA: Final = 'keep_out_union_extra_ordinary'
LEDGER: Final = 'keep_out_union_ledger'
TRUTH_FILE: Final = 'utility_truth.json'
BASELINE_FILE: Final = 'keep_out_baseline.json'
TRUTH_SCHEMA: Final = 'utility-truth/1'
BASELINE_SCHEMA: Final = 'keep-out-baseline/1'
MAX_EXTRA: Final = 0.01
MIN_ORDINARY: Final = 300
"""With no extra photo at all the one-sided 95 percent Wilson upper bound is 2.706 / (n + 2.706): 1.0 percent
needs 268 ordinary photos, so a truth with fewer cannot pass and the bar says ``too_few`` instead."""
ONE_SIDED: Final = 0.90
"""``wilson`` is two-sided; the upper end of its 90 percent interval is the one-sided 95 percent bound."""
BATCH: Final = 5000
APPLICATION_NAME: Final = 'op-keep-out-eval'

_BIND: Final = 'SELECT op_bind_scope(%s, %s::uuid, %s, %s::bigint)'
_PROJECT_OF: Final = 'SELECT id FROM projects WHERE slug = %s'
STATEMENT: Final = (
    'SELECT p.image_id, '
    "EXISTS (SELECT 1 FROM analysis_ledger l WHERE l.photo_key = s.photo_key AND l.kind = 'meanings' "
    "AND l.state = 'done') AS analysed, "
    f'({UTILITY_MEMBER_SQL} OR NOT ({KEEP_OUT_SQL})) AS kept_out '  # nosec B608  constant fragments, bound values
    'FROM photo_state s JOIN photos p ON p.project_id = s.project_id AND p.photo_key = s.photo_key '
    'WHERE p.project_id = %(project)s::uuid AND p.image_id = ANY(%(ids)s::uuid[])'
)
"""One batch of the truth's photos: which are stored, which the meanings build has finished, which the
created-output rule keeps out by its meanings. ``photo_state s`` is the alias both fragments use."""


def keep_out_bars() -> tuple[Bar, ...]:
    """The bar of the row, registered before anything is read (the one-sided Wilson upper bound is read
    against ``bound``, see :func:`row_extra`)."""
    return (Bar(EXTRA, MAX_EXTRA, MAX_EXTRA, 'upper', MIN_ORDINARY),)


@dataclass(frozen=True)
class Truth:
    """The judged utility truth: ``classes`` of every photo by wire image id (empty: an ordinary photo)."""

    classes: Mapping[str, tuple[str, ...]]

    @property
    def ordinary(self) -> frozenset[str]:
        return frozenset(i for i, c in self.classes.items() if not c)

    @property
    def ids(self) -> list[str]:
        return sorted(self.classes)

    def digest(self) -> str:
        """Which photos these are: a baseline is read only against the truth it was written for."""
        return hashlib.sha256('\n'.join(self.ids).encode()).hexdigest()


@dataclass(frozen=True)
class Reading:
    """What the library says of the truth's photos: stored, through the meanings build, kept out."""

    found: frozenset[str]
    analysed: frozenset[str]
    kept_out: frozenset[str]


Reader = Callable[[Sequence[str]], Reading]


def read_truth(path: Path) -> Truth:
    body = json.loads(path.read_text())
    if body.get('schema') != TRUTH_SCHEMA:
        stop(f'{path} is not a {TRUTH_SCHEMA} file (library_eval_utility.py truth writes it)')
    classes = {p['image_id']: tuple(p['classes']) for p in body['photos'] if p.get('image_id')}
    if not classes:
        stop(f'{path} holds no photo with an image_id: build the library from it first')
    return Truth(classes)


def stop(message: str) -> None:
    """Refuse the run: a truth, a baseline and a library that do not belong together measure nothing."""
    print(message, file=sys.stderr)
    raise SystemExit(EXIT_TOO_FEW)


# ------------------------------------------------------------------ the read


def read_library(project: str, ids: Sequence[str]) -> Reading:
    """The truth's photos as the application role sees them in ``project``: one statement per
    ``BATCH`` photos, each in a transaction bound to the project the way ``project_tx`` binds one."""
    from src.db.engine import one_off_connection
    from src.services.projects.script_binding import bind_script_actor

    bind_script_actor('keep out evaluation')
    found: set[str] = set()
    analysed: set[str] = set()
    kept: set[str] = set()
    with one_off_connection('app', APPLICATION_NAME) as sa:
        conn = sa.connection.driver_connection
        if conn is None:
            raise SystemExit('no database connection')
        conn.autocommit = True
        with conn.transaction():
            conn.execute(_BIND, ('deployment', None, 'system', None))
            row = conn.execute(_PROJECT_OF, (project,)).fetchone()
        if row is None:
            stop(f'no project named {project!r}')
        project_id = str(row[0])
        for start in range(0, len(ids), BATCH):
            with conn.transaction():
                conn.execute(_BIND, ('project', project_id, 'system', None))
                rows = conn.execute(
                    STATEMENT, {'project': project_id, 'ids': list(ids[start : start + BATCH])}
                ).fetchall()
            for image_id, done, out in rows:
                wire = image_id.hex
                found.add(wire)
                if done:
                    analysed.add(wire)
                if out:
                    kept.add(wire)
    return Reading(frozenset(found), frozenset(analysed), frozenset(kept))


def read_checked(reader: Reader, truth: Truth, project: str) -> Reading:
    """The reading, refused when it cannot stand for the truth: a photo the library lacks, or one the
    meanings build has not closed (it is not kept out yet and would pass for a photo that is not)."""
    reading = reader(truth.ids)
    absent = len(truth.classes) - len(reading.found)
    if absent:
        stop(f'{absent} photos of the truth are not in project {project!r}: it is another library')
    unclosed = len(truth.classes) - len(reading.analysed)
    if unclosed:
        stop(
            f'{unclosed} photos of project {project!r} are not through the meanings build: '
            'run it (POST {L}/meanings/build) and wait for the job before the row'
        )
    return reading


# ------------------------------------------------------------------ the baseline


def write_baseline(reader: Reader, truth_path: Path, baseline_path: Path, project: str) -> int:
    """Store the kept-out set once. Written once per lane, before the first step that adds or lowers a
    keep-out; a file that exists is never replaced (a second baseline would hide the cost of the steps
    taken since the first)."""
    if baseline_path.exists():
        stop(
            f'{baseline_path} exists: the baseline is written once; delete it only to start a new lane'
        )
    truth = read_truth(truth_path)
    reading = read_checked(reader, truth, project)
    baseline_path.write_text(
        json.dumps(
            {
                'schema': BASELINE_SCHEMA,
                'project': project,
                'written_at': dt.datetime.now(dt.UTC).isoformat(timespec='seconds'),
                'truth_sha256': truth.digest(),
                'photos': len(truth.classes),
                'kept_out': sorted(reading.kept_out),
            }
        )
    )
    print(
        json.dumps(
            {'baseline': str(baseline_path), 'project': project, 'kept_out': len(reading.kept_out)}
        )
    )
    return 0


def read_baseline(path: Path, truth: Truth, project: str) -> frozenset[str]:
    body = json.loads(path.read_text())
    if body.get('schema') != BASELINE_SCHEMA:
        stop(f'{path} is not a {BASELINE_SCHEMA} file')
    if body['project'] != project:
        stop(
            f'{path} was written for project {body["project"]!r}, not {project!r}: one baseline per library'
        )
    if body['truth_sha256'] != truth.digest():
        stop(
            f'{path} was written for other photos than this truth holds: a baseline needs the same truth'
        )
    return frozenset(body['kept_out'])


# ------------------------------------------------------------------ the row


def _upper(k: int, n: int) -> float:
    return wilson(k, n, ONE_SIDED)[1]


def row_extra(bars: Mapping[str, Bar], extra: int, ordinary: int) -> dict[str, Any]:
    """``extra`` of ``ordinary`` photos against the registered bar, read on the one-sided 95 percent Wilson
    upper bound (``upper95``); a truth with too few ordinary photos is ``too_few``."""
    row = score(bars, EXTRA, extra, ordinary)
    if row['verdict'] != 'too_few':
        low, high = wilson(extra, ordinary, ONE_SIDED)
        bar = bars[EXTRA]
        row |= {
            'lower95': low,
            'upper95': high,
            'verdict': 'pass' if row['rate'] <= bar.point and high <= bar.bound else 'fail',
        }
    row['interval'] = 'one-sided 95 percent Wilson'
    return row


def _recall(
    classes: Mapping[str, tuple[str, ...]], kept: Iterable[str]
) -> dict[str, dict[str, int]]:
    """Per class and over every photo of any class: how many of the truth's photos the set holds."""
    kept = frozenset(kept)
    names = sorted({c for cs in classes.values() for c in cs})
    positives = {i for i, cs in classes.items() if cs}
    out = {
        name: {
            'k': sum(1 for i, cs in classes.items() if name in cs and i in kept),
            'n': sum(1 for cs in classes.values() if name in cs),
        }
        for name in names
    }
    out['any'] = {'k': len(positives & kept), 'n': len(positives)}
    return out


def row_ledger(truth: Truth, now: frozenset[str], baseline: frozenset[str]) -> dict[str, Any]:
    """No bar: today's whole union, the photos a raised cut released, and the recall of the union per kind."""
    ordinary = truth.ordinary
    n = len(ordinary)
    out_now = len(ordinary & now)
    return {
        'bar': LEDGER,
        'verdict': 'ledger',
        'ordinary': n,
        'ordinary_kept_out_now': out_now,
        'ordinary_kept_out_now_upper95': _upper(out_now, n),
        'ordinary_kept_out_baseline': len(ordinary & baseline),
        'ordinary_released_since_baseline': len((ordinary & baseline) - now),
        'utility_recall_now': _recall(truth.classes, now),
        'utility_recall_baseline': _recall(truth.classes, baseline),
    }


def row_keep_out_union(
    reader: Reader,
    bars: Mapping[str, Bar],
    project: str,
    truth_path: Path,
    baseline_path: Path,
) -> list[dict[str, Any]]:
    """The extra ordinary photos kept out over the baseline, and the ledger beside it."""
    if not truth_path.is_file():
        return [
            not_measured(
                bars,
                EXTRA,
                f'truth missing: {truth_path} (--build with --utility writes it; or library_eval_utility.py '
                f'truth --utility <utility_photos dir> --understand-manifest <work>/understand_manifest.json '
                f'--out {truth_path})',
            )
        ]
    if not baseline_path.is_file():
        return [
            not_measured(
                bars,
                EXTRA,
                f'baseline missing: write it once, before the first keep-out step, with '
                f'--keep-out-write-baseline ({baseline_path})',
            )
        ]
    truth = read_truth(truth_path)
    baseline = read_baseline(baseline_path, truth, project)
    reading = read_checked(reader, truth, project)
    ordinary = truth.ordinary
    extra = len((ordinary & reading.kept_out) - baseline)
    return [row_extra(bars, extra, len(ordinary)), row_ledger(truth, reading.kept_out, baseline)]
