"""Generated route and job families of the load plan (plan 18 section 6.2), the exclusions with reasons, and the coverage check.

Run ``python -m scripts.bench.sqlaudit.load.families`` to check the coverage and print, for each step, the calls it gets in
a 7-minute turn and the percentiles that sample count reports. Nobody hand-picks the lists: they come from ``contracts/openapi/{core,curation}.json`` and
``src/config/task_routes``.

A route family is the method plus the path up to the first segment after ``{project}`` (the second one for ``library/...``
and ``sharing/...``); outside a project, the first segment of a core route and the first two of a ``/curation/...`` route.
A job family is one Celery task name with its queue.
"""

from __future__ import annotations

import fnmatch
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from scripts.bench.sqlaudit.load import pacing
from scripts.bench.sqlaudit.load.steps import PROJECT_PREFIX


if TYPE_CHECKING:
    from scripts.bench.sqlaudit.load.steps import Persona

ROOT: Final = Path(__file__).resolve().parents[4]
CONTRACTS: Final = ROOT / 'contracts' / 'openapi'
EXCLUSIONS: Final = Path(__file__).with_name('exclusions.toml')
CONTRACT_FILES: Final = ('core.json', 'curation.json')
METHODS: Final = frozenset({'get', 'put', 'post', 'delete', 'patch'})
_NESTED: Final = frozenset({'library', 'sharing'})


def family_of(method: str, path: str) -> str:
    """The family key of one contract operation, for example ``GET {P}/clusters`` or ``POST {P}/library/people``."""
    segments = [s for s in path.split('/') if s]
    if path.startswith(PROJECT_PREFIX):
        rest = segments[3:]
        take = 2 if rest[:1] and rest[0] in _NESTED else 1
        key = '{P}/' + '/'.join(rest[:take])
    elif segments[:1] == ['curation']:
        key = '/' + '/'.join(segments[:2])
    else:
        key = '/' + '/'.join(segments[:1])
    return f'{method.upper()} {key}'


def contract_operations(contracts: Path = CONTRACTS) -> set[tuple[str, str]]:
    """Every (METHOD, path template) of the core and curation contracts."""
    operations: set[tuple[str, str]] = set()
    for name in CONTRACT_FILES:
        document = json.loads((contracts / name).read_text(encoding='utf-8'))
        for path, item in document['paths'].items():
            operations.update((method.upper(), path) for method in item if method in METHODS)
    return operations


def route_families(contracts: Path = CONTRACTS) -> dict[str, list[tuple[str, str]]]:
    """Family key -> its operations, sorted."""
    families: dict[str, list[tuple[str, str]]] = {}
    for method, path in sorted(contract_operations(contracts)):
        families.setdefault(family_of(method, path), []).append((method, path))
    return families


def job_families() -> dict[str, str]:
    """Task name -> queue, from the one task-route table."""
    from src.config.task_routes import ROUTES

    return dict(ROUTES)


@dataclass(frozen=True)
class Exclusion:
    """One excluded family: an ``fnmatch`` pattern (or a queue) and the reason it is not a scenario row."""

    match: str
    reason: str


@dataclass(frozen=True)
class Exclusions:
    routes: tuple[Exclusion, ...]
    job_patterns: tuple[Exclusion, ...]
    job_queues: tuple[Exclusion, ...]


def load_exclusions(path: Path = EXCLUSIONS) -> Exclusions:
    """Read ``exclusions.toml``; an entry without a reason or without exactly one selector is an error."""
    data = tomllib.loads(path.read_text(encoding='utf-8'))
    unknown = set(data) - {'route', 'job'}
    if unknown:
        raise ValueError(f'{path.name}: unknown tables {sorted(unknown)}')
    routes = [_entry(row, ('match',)) for row in data.get('route', [])]
    patterns: list[Exclusion] = []
    queues: list[Exclusion] = []
    for row in data.get('job', []):
        if 'queue' in row:
            queues.append(_entry({**row, 'match': row['queue']}, ('queue', 'reason')))
        else:
            patterns.append(_entry(row, ('match',)))
    return Exclusions(tuple(routes), tuple(patterns), tuple(queues))


def _entry(row: dict[str, str], selectors: tuple[str, ...]) -> Exclusion:
    reason = str(row.get('reason', '')).strip()
    if len(reason) < 20:
        raise ValueError(f'exclusion {row.get("match")!r} needs a reason of at least 20 characters')
    if not all(k in row for k in selectors):
        raise ValueError(f'exclusion {row!r} lacks {selectors}')
    return Exclusion(row['match'], reason)


@dataclass(frozen=True)
class Coverage:
    uncovered_routes: tuple[str, ...]
    uncovered_jobs: tuple[str, ...]
    stale_exclusions: tuple[str, ...]
    missing_scenario_routes: tuple[str, ...]
    unknown_starts: tuple[str, ...]


def scenario_operations(personas: tuple[Persona, ...]) -> set[tuple[str, str]]:
    return {(s.method, s.contract_path) for p in personas for s in p.steps}


def scenario_starts(personas: tuple[Persona, ...]) -> set[str]:
    return {t for p in personas for s in p.steps for t in s.starts}


def check_coverage(
    personas: tuple[Persona, ...], exclusions: Exclusions, contracts: Path = CONTRACTS
) -> Coverage:
    """Compare the generated lists with the scenarios and the exclusions (6.2): nothing uncovered, nothing stale.

    An exclusion applies to the families no scenario covers; one that matches none of them is stale (a scenario took the
    family over, or the family left the contract).
    """
    families = route_families(contracts)
    jobs = job_families()
    operations = contract_operations(contracts)
    scenario_ops = scenario_operations(personas)
    covered_families = {family_of(m, p) for m, p in scenario_ops & operations}
    started = scenario_starts(personas)

    stale: list[str] = []
    excluded_families: set[str] = set()
    residual_families = set(families) - covered_families
    for entry in exclusions.routes:
        hits = {f for f in residual_families if fnmatch.fnmatchcase(f, entry.match)}
        if not hits:
            stale.append(f'route {entry.match}')
        excluded_families |= hits
    excluded_jobs: set[str] = set()
    residual_jobs = {t for t in jobs if t not in started}
    for entry in exclusions.job_patterns:
        hits_tasks = {t for t in residual_jobs if fnmatch.fnmatchcase(t, entry.match)}
        if not hits_tasks:
            stale.append(f'job {entry.match}')
        excluded_jobs |= hits_tasks
    for entry in exclusions.job_queues:
        hits_tasks = {t for t in residual_jobs if jobs[t] == entry.match}
        if not hits_tasks:
            stale.append(f'queue {entry.match}')
        excluded_jobs |= hits_tasks

    return Coverage(
        uncovered_routes=tuple(sorted(set(families) - covered_families - excluded_families)),
        uncovered_jobs=tuple(sorted(set(jobs) - started - excluded_jobs)),
        stale_exclusions=tuple(sorted(stale)),
        missing_scenario_routes=tuple(f'{m} {p}' for m, p in sorted(scenario_ops - operations)),
        unknown_starts=tuple(sorted(started - set(jobs))),
    )


def main() -> int:
    from scripts.bench.sqlaudit.load.scenarios import PERSONAS

    coverage = check_coverage(PERSONAS, load_exclusions())
    families = route_families()
    print(
        f'{len(families)} route families, {len(job_families())} job families, {len(PERSONAS)} personas'
    )
    problems = 0
    for label, rows in vars(coverage).items():
        if rows:
            problems += len(rows)
            print(f'{label}:')
            for row in rows:
                print(f'  {row}')
    for persona in PERSONAS:
        if persona.stream:
            continue
        for route, calls in pacing.main_path_shortfalls(persona):
            problems += 1
            print(
                f'{persona.name}: {route} gets {calls:.0f} calls in a turn, under {pacing.MAIN_PATH_CALLS}'
            )
        for step in persona.steps:
            calls = pacing.calls_in_turn(persona, step)
            print(
                f'{persona.name:18} {calls:7.0f} calls {",".join(pacing.reported_percentiles(calls)) or "none":8} {step.method} {step.path}'
            )
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
