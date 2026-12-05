"""The dataset-level "ready to train" checklist (``GET /quality/readiness``).

The same questions Train's preflight asks of a request, asked of the dataset alone: enough checked
examples per class and a fair test set (the preflight's own ``class_balance_check`` and
``test_holdout_check``, one implementation), machine labels nobody has checked, the accuracy
audit, near-duplicate groups, unlabelled objects on exportable photos and whether the newest
export is current. Each check links to the items that need work.

:func:`build_readiness` is pure over :class:`ReadinessFacts`; :func:`gather_facts` reads them.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id
from src.db.repos.dataset_exports import get_export
from src.db.repos.export_counts import (
    ClassCoverageCounts,
    coverage_per_class,
    photos_per_class,
    unlabeled_on_exportable,
    validated_counts_per_class,
)
from src.db.repos.export_reads import last_item_change
from src.db.repos.near_dup_holdout import holdout_total
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.quality import (
    ClassCoverage,
    DatasetReadiness,
    ReadinessCheck,
    ReadinessClassRow,
    ReadinessLink,
    ReadinessSeverity,
    Verdict,
)
from src.services.curation.audit import load_report
from src.services.curation.dataset_thresholds import MIN_PHOTOS_PER_CLASS
from src.services.curation.export_choice import resolve_export_choice
from src.services.curation.export_manifest import read_export_manifest_of
from src.services.curation.region_class import item_classes
from src.services.training.preflight_checks import (
    PreflightCheck,
    class_balance_check,
    classes_to_judge,
    test_holdout_check,
)


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.list_totals import Total
    from src.services.classes.registry import RegistryClassEntry

TOP_CLASSES = 10
"""Classes a check names."""


@dataclass(frozen=True)
class ReadinessFacts:
    coverage: list[ClassCoverage]
    class_ids: dict[str, int]
    """The registry id of each covered class name, for the preflight's own check functions."""
    exportable: dict[int, int]
    """Items per registry class id that an export writes (:func:`validated_counts_per_class`);
    a count at the guard's cap is a lower bound."""
    holdout_items: int
    """Items in the frozen test holdout."""
    audit: dict[str, Any]
    """``GET /audit/report``: audited, pending, detector precision per class."""
    near_dup_stale: list[str]
    """``level:reason`` per stale level of the near-duplicate groups; empty when current."""
    unlabeled_on_exportable: int
    """Unclassed items on photos that have a validated item; at least this many when capped."""
    unlabeled_capped: bool
    """The count stopped at the guard's cap: ``unlabeled_on_exportable`` is a lower bound."""
    export: tuple[str, str] | None
    """``(severity, message)`` of the newest export's currency; ``None`` when there is no export."""


class _Names:
    """The registry lookup the preflight's check functions take, over the covered classes."""

    def __init__(self, names: dict[int, str]) -> None:
        self._names = names

    def get(self, class_id: int) -> Any:
        name = self._names.get(class_id)
        return None if name is None else type('Entry', (), {'class_name': name})()


_LEVEL_NOUNS = {'image': 'photo', 'item': 'object'}
_STALE_WORDS = {
    'pending': 'have items not grouped yet',
    'rebuild_required': 'need a full rebuild',
    'no_run': 'have never been built',
}


def stale_phrases(levels: Iterable[tuple[str, Sequence[str]]]) -> list[str]:
    """One phrase per reason the near-duplicate groups are out of date, naming every level it
    holds for ("the photo and object groups have never been built"), so a reason is said once."""
    nouns: dict[str, list[str]] = {}
    for level, reasons in levels:
        for reason in reasons:
            nouns.setdefault(reason, []).append(_LEVEL_NOUNS[level])
    return [f'the {" and ".join(n)} groups {_STALE_WORDS[reason]}' for reason, n in nouns.items()]


def _link(label: str, section: str, query: str | None = None) -> ReadinessLink:
    return ReadinessLink(section=section, query=query, label=label)


def _severity(value: str) -> ReadinessSeverity:
    """A preflight severity as a readiness one: what could not be read is a warning, never ok."""
    return 'ok' if value == 'ok' else 'block' if value == 'block' else 'warn'


def _from_preflight(
    check: PreflightCheck, check_id: str, link: ReadinessLink, f: ReadinessFacts
) -> ReadinessCheck:
    by_id = {i: name for name, i in f.class_ids.items()}
    rows = [
        ReadinessClassRow(
            class_name=by_id[int(r['class_id'])],
            count=int(r.get('validated', r.get('test_crops', 0))),
        )
        for r in (check.detail or {}).get('classes', [])
    ]
    return ReadinessCheck(
        id=check_id,
        label=check.label,
        severity=_severity(check.severity),
        message=check.message,
        count=len(rows) or None,
        link=link if check.severity != 'ok' else None,
        classes=rows[:TOP_CLASSES],
    )


def _no_classes(check_id: str) -> ReadinessCheck:
    """Nothing to judge is not a pass: say there are no classes yet and where to make them."""
    return ReadinessCheck(
        id=check_id,
        label=PreflightCheck(name=check_id, severity='warn', message='').label,
        severity='warn',
        message='No classes yet. Add classes on the Classes page, or import a dataset that has them.',
        count=0,
        link=_link('Add classes', 'classes'),
        classes=[],
    )


def _class_balance(f: ReadinessFacts, names: _Names) -> ReadinessCheck:
    if not f.coverage:
        return _no_classes('class_balance')
    ids = classes_to_judge(
        [f.class_ids[c.class_name] for c in f.coverage], f.exportable, chosen=False
    )
    check = class_balance_check(ids, f.exportable, names)
    return _from_preflight(
        check, 'class_balance', _link('Label more objects', 'workspace', 'view=clusters'), f
    )


def _split_coverage(f: ReadinessFacts) -> ReadinessCheck:
    """The preflight's class-coverage-in-the-splits question, asked before an export exists: an
    export cuts its splits by photo, so a class whose checked objects sit on fewer than
    ``MIN_PHOTOS_PER_CLASS`` photos outside the test set cannot get both a training and a
    validation example, however many objects it has."""
    check_id = 'export_class_split_coverage'
    if not f.coverage:
        return _no_classes(check_id)
    with_objects = set(
        classes_to_judge(
            [f.class_ids[c.class_name] for c in f.coverage], f.exportable, chosen=False
        )
    )
    judged = [c for c in f.coverage if f.class_ids[c.class_name] in with_objects]
    label = PreflightCheck(name=check_id, severity='ok', message='').label
    if not judged:
        return ReadinessCheck(
            id=check_id,
            label=label,
            severity='warn',
            message='No class has a checked object yet, so there is nothing to split.',
            count=0,
            link=_link('Label more objects', 'workspace', 'view=clusters'),
            classes=[],
        )
    short = sorted(
        (c for c in judged if c.photos < MIN_PHOTOS_PER_CLASS),
        key=lambda c: (c.photos, c.class_name),
    )
    if not short:
        return ReadinessCheck(
            id=check_id,
            label=label,
            severity='ok',
            message=(
                f'All {len(judged)} {"class" if len(judged) == 1 else "classes"} with checked '
                f'objects sit on at least {MIN_PHOTOS_PER_CLASS} photos outside the test set.'
            ),
            count=0,
            link=None,
            classes=[],
        )
    rows = [ReadinessClassRow(class_name=c.class_name, count=c.photos) for c in short]
    listed = ', '.join(f'{r.display_name} {r.count:,}' for r in rows[:3])
    return ReadinessCheck(
        id=check_id,
        label=label,
        severity='block',
        message=(
            f'{len(rows)} {"class has" if len(rows) == 1 else "classes have"} checked objects on '
            f'fewer than {MIN_PHOTOS_PER_CLASS} photos outside the test set ({listed}). An export '
            'keeps all the objects of a photo in one split, so it cannot give '
            f'{"it" if len(rows) == 1 else "them"} both training and validation examples. Check '
            'objects of the class on more photos, or leave it out of the run.'
        ),
        count=len(rows),
        link=_link('Label more objects', 'workspace', 'view=clusters'),
        classes=rows[:TOP_CLASSES],
    )


def _test_set(f: ReadinessFacts, names: _Names) -> ReadinessCheck:
    if not f.coverage:
        return _no_classes('test_holdout')
    if not f.holdout_items:
        return ReadinessCheck(
            id='test_holdout',
            label=PreflightCheck(name='test_holdout', severity='block', message='').label,
            severity='block',
            message='The test set is not frozen: no item is held out for testing.',
            count=0,
            link=_link('Freeze the test set', 'export'),
            classes=[],
        )
    ids = classes_to_judge(
        [f.class_ids[c.class_name] for c in f.coverage], f.exportable, chosen=False
    )
    test = {f.class_ids[c.class_name]: c.test for c in f.coverage}
    return _from_preflight(
        test_holdout_check(ids, test, names, frozen=True),
        'test_holdout',
        _link('Freeze the test set', 'export'),
        f,
    )


def _machine_labels(f: ReadinessFacts) -> ReadinessCheck:
    rows = sorted(
        (
            ReadinessClassRow(class_name=c.class_name, count=c.machine_only + c.detector_only)
            for c in f.coverage
            if c.machine_only + c.detector_only
        ),
        key=lambda r: (-r.count, r.class_name),
    )
    total = sum(r.count for r in rows)
    top = ', '.join(f'{r.display_name} {r.count:,}' for r in rows[:3])
    return ReadinessCheck(
        id='machine_labels',
        label='Machine labels not checked',
        severity='warn' if total else 'ok',
        message=(
            f'{total:,} machine labels are not checked ({top}). Use the link to check them one by one.'
            if total
            else 'Every machine label has been checked.'
        ),
        count=total,
        link=_link('Check machine labels', 'workspace', 'view=review&queue=check_machine')
        if total
        else None,
        classes=rows[:TOP_CLASSES],
    )


def _audit(f: ReadinessFacts) -> ReadinessCheck:
    report = f.audit
    audited, pending = int(report['audited']), int(report['pending'])
    rows = [
        ReadinessClassRow(
            class_name=str(s['name']),
            count=int(s['n']),
            precision=s['precision'],
            ci_low=s['ci_low'],
            ci_high=s['ci_high'],
        )
        for s in report['detector']
    ]
    rows.sort(key=lambda r: (r.precision is None, r.precision or 0.0, r.class_name))
    if not audited and not pending:
        message, count = 'No accuracy audit yet: how often the detector is right is unknown.', 0
    elif pending:
        message, count = f'{pending:,} sampled objects are waiting for a label.', pending
    else:
        message, count = f'The detector was checked on {audited:,} objects.', audited
    done = bool(audited) and not pending
    return ReadinessCheck(
        id='accuracy_audit',
        label='Accuracy audit',
        severity='ok' if done else 'warn',
        message=message,
        count=count,
        link=None if done else _link('Draw an audit sample', 'quality/audit'),
        classes=rows[:TOP_CLASSES],
    )


def _near_duplicates(f: ReadinessFacts) -> ReadinessCheck:
    stale = f.near_dup_stale
    message = (
        f'Near-duplicate groups are out of date: {"; ".join(stale)}. A duplicate may sit on '
        'both sides of the train and test split.'
        if stale
        else 'Near-duplicate groups are up to date; no group spans train and test.'
    )
    return ReadinessCheck(
        id='near_duplicates',
        label='Near-duplicate groups',
        severity='warn' if stale else 'ok',
        message=message,
        count=len(stale),
        link=_link('Build duplicate groups', 'workspace', 'view=gallery&near_dup=collapsed')
        if stale
        else None,
        classes=[],
    )


def _unlabeled(f: ReadinessFacts) -> ReadinessCheck:
    n = f.unlabeled_on_exportable
    if n:
        at_least = 'At least ' if f.unlabeled_capped else ''
        message = (
            f'{at_least}{n:,} detected objects on photos that will be exported have no class: '
            'the model would learn them as background.'
        )
    else:
        message = 'Every detected object on an exportable photo has a class.'
    return ReadinessCheck(
        id='unlabeled_objects',
        label='Unlabeled objects',
        severity='ok' if n == 0 else 'warn',
        message=message,
        count=n,
        count_capped=f.unlabeled_capped,
        link=None
        if n == 0
        else _link('Label the objects', 'workspace', 'view=detections&queue=to_label'),
        classes=[],
    )


def _export(f: ReadinessFacts) -> ReadinessCheck:
    label = 'Latest export'
    if f.export is None:
        severity, message = 'warn', 'Nothing has been exported yet.'
    else:
        severity, message = _severity(f.export[0]), f.export[1]
    return ReadinessCheck(
        id='export_current',
        label=label,
        severity=severity,
        message=message,
        count=None,
        link=_link('Export the dataset', 'export') if severity != 'ok' else None,
        classes=[],
    )


def build_readiness(f: ReadinessFacts, *, now: datetime | None = None) -> DatasetReadiness:
    names = _Names({f.class_ids[c.class_name]: c.class_name for c in f.coverage})
    checks = [
        _class_balance(f, names),
        _split_coverage(f),
        _test_set(f, names),
        _machine_labels(f),
        _audit(f),
        _near_duplicates(f),
        _unlabeled(f),
        _export(f),
    ]
    verdict: Verdict = (
        'blocked'
        if any(c.severity == 'block' for c in checks)
        else 'warn'
        if any(c.severity == 'warn' for c in checks)
        else 'ready'
    )
    return DatasetReadiness(
        verdict=verdict,
        checks=checks,
        coverage=f.coverage,
        min_photos_per_class=MIN_PHOTOS_PER_CLASS,
        computed_at=(now or datetime.now(UTC)).astimezone(UTC).isoformat(),
    )


def coverage_rows(
    counts: dict[int, ClassCoverageCounts],
    classes: list[RegistryClassEntry],
    photos: dict[int, int],
) -> tuple[list[ClassCoverage], dict[str, int]]:
    """A row per active whole-item class, zeros for a class with no items, and the registry id of
    each. ``counts`` and ``photos`` are by registry class id, as the record holds it."""
    rows: list[ClassCoverage] = []
    ids: dict[str, int] = {}
    for entry in item_classes(classes):
        found = counts.get(entry.class_id, ClassCoverageCounts(0, 0, 0, 0))
        rows.append(
            ClassCoverage(
                class_name=entry.class_name,
                validated=found.validated,
                machine_only=max(0, found.unchecked - found.detector_only),
                detector_only=found.detector_only,
                test=found.test,
                photos=photos.get(entry.class_id, 0),
            )
        )
        ids[entry.class_name] = entry.class_id
    return rows, ids


async def _unlabeled_on_exportable(
    session: AsyncSession, project_id: uuid.UUID, excluded_detector_ids: Sequence[int]
) -> Total:
    """Unclassed items on photos that carry an exportable item: the objects an export leaves as
    background, counted to the guard's cap (a lower bound beyond it). An object of a switched-off
    detector is not one of them."""
    async with project_tx(session, project_id):
        return await unlabeled_on_exportable(
            session, project_id, excluded_detector_ids=excluded_detector_ids
        )


async def _export_state(session: AsyncSession, project_id: uuid.UUID) -> tuple[str, str] | None:
    """The latest export as the checklist shows it, judged from its ``dataset_exports`` row:
    ``ok`` when no item changed since the row was written, ``warn`` when one did, ``unknown`` for
    an export without a record (made before exports recorded themselves, or removed by retention)."""
    from src.services.curation.export import resolve_current_export_dir

    try:
        manifest = await asyncio.to_thread(
            read_export_manifest_of, await asyncio.to_thread(resolve_current_export_dir)
        )
    except FileNotFoundError:
        return None
    if not manifest:
        return None
    recorded = manifest.get('dataset_export_id')
    async with project_tx(session, project_id):
        record = (
            await get_export(session, project_id, uuid.UUID(str(recorded))) if recorded else None
        )
        changed = await last_item_change(session, project_id) if record else None
    if record is None:
        return 'unknown', 'The latest export has no export record; export again.'
    made = record.created_at.astimezone(UTC).isoformat(timespec='seconds')
    if changed is not None and changed > record.created_at:
        return 'warn', f'Items changed after the latest export ({made}); export again.'
    return 'ok', f'The latest {record.kind} export was made at {made}; no item changed since.'


async def gather_facts(
    classes: list[RegistryClassEntry], near_dup_stale: list[str]
) -> ReadinessFacts:
    """Read every fact. ``near_dup_stale`` comes from PostgreSQL, so the route reads it."""
    project_id = current_project_id()
    async with async_session_factory()() as session:
        async with project_tx(session, project_id):
            counts = await coverage_per_class(session, project_id)
            held = await holdout_total(session, project_id)
            choice = await resolve_export_choice(session, project_id, None)
            whole_item_ids = [e.class_id for e in item_classes(classes)]
            photos = await photos_per_class(
                session, project_id, whole_item_ids, excluded_detector_ids=choice.analyser_ids
            )
            coverage, ids = coverage_rows(counts, classes, photos)
            exportable, _held_out = await validated_counts_per_class(
                session,
                project_id,
                list(ids.values()),
                excluded_detector_ids=choice.analyser_ids,
            )
        audit = await load_report(session)
        export = await _export_state(session, project_id)
        unlabeled = await _unlabeled_on_exportable(session, project_id, choice.analyser_ids)
    return ReadinessFacts(
        coverage=coverage,
        class_ids=ids,
        exportable=exportable,
        holdout_items=held,
        audit=audit,
        near_dup_stale=near_dup_stale,
        unlabeled_on_exportable=unlabeled.n,
        unlabeled_capped=unlabeled.capped,
        export=export,
    )


__all__ = [
    'ReadinessFacts',
    'build_readiness',
    'coverage_rows',
    'gather_facts',
]
