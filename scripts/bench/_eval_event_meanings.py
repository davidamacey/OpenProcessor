"""The ``event_meanings`` row of the understand gate (lane L-MF, chapter 10, RQ7 Part E).

No event cut is adopted today (the vector check withdrew fireworks's), so the row reports "not applicable" and
replays nothing; the replay below runs for the meanings listed in ``ADOPTED``.

RQ7 measured the cut of each event meaning on public Commons event groups, with its own event
grouping. This row replays the adopted cuts on the product: ``build_event_groups`` copies each judged
group's photos under a day of its own (``group_time`` and ``write_exif_time`` of the meanings tool),
ingests them, and lets the product build its events, meanings and memories; ``row_event_meanings``
then reads each group's event and counts, per adopted meaning, how many events carry it.

The groups include RQ7's tune half: the row replays the product's event builder against the cut, it is
not a second held-out test. The row has its own project, one library per encoder; it never runs with
the understanding library's manifest.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from scripts.bench._eval_api import (
    EXIT_TOO_FEW,
    Bar,
    ingest,
    paged,
    post_when_free,
    wait_job,
    write_exif_time,
)
from scripts.bench._eval_run_ch9 import not_measured, score
from scripts.bench.library_eval_meanings import (
    group_events,
    group_time,
    listed_meanings,
    matches_of,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from scripts.bench._eval_api import Api

SOURCE: Final = 'commons_events'
MEASURED_KINDS: Final = (
    'beach_day',
    'christmas',
    'dinner',
    'festival',
    'fireworks',
    'graduation',
    'party',
    'swimming',
)
ADOPTED: Final[tuple[str, ...]] = ()
"""The meanings an adopted event cut ships for. RQ7's fireworks cut was withdrawn when its vector check failed, so
none is adopted; the row reports that and replays nothing until a refit cut is adopted and listed here."""
NOT_APPLICABLE: Final = 'not applicable: no adopted event cut'
SETTLED: Final = ('confirmed', 'rejected')
MIN_POSITIVES: Final = 20
MIN_ONE_EVENT_SHARE: Final = 0.90
GROUPS_DIR: Final = 'event_groups'
MANIFEST: Final = 'event_groups_manifest.json'
STATUS: Final = '/library/meanings/status'
MEMORIES: Final = '/library/memories'
ROW: Final = 'event_meanings'
EVENT_KIND: Final = 'event'
PRECISION: Final = 'event_meaning_precision'
RECALL: Final = 'event_meaning_recall'
REPLAY_NOTE: Final = (
    'a replay on the product: the groups include RQ7 tune half, not a held-out test'
)


def event_meaning_bars() -> tuple[Bar, ...]:
    """The bars of the row, registered before any query runs (point held, Wilson reported)."""
    return (
        Bar(PRECISION, 0.90, 0.0, 'lower', MIN_POSITIVES),
        Bar(RECALL, 0.90, 0.0, 'lower', MIN_POSITIVES),
    )


# ------------------------------------------------------------------ the library


def selected_groups(
    groups: Sequence[Mapping[str, Any]], truth: Mapping[str, Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    """The judged groups of the measured kinds, by id; an ``unsettled`` group is never used."""
    return sorted(
        (
            g
            for g in groups
            if g['kind'] in MEASURED_KINDS and truth.get(g['id'], {}).get('status') in SETTLED
        ),
        key=lambda g: str(g['id']),
    )


def build_event_groups(
    api: Api,
    groups: Sequence[Mapping[str, Any]],
    truth: Mapping[str, Mapping[str, Any]],
    root: Path,
    api_root: str,
    work: Path,
    timeout: float,
    *,
    writer: Callable[[Path, str], None] = write_exif_time,
) -> list[dict[str, str]]:
    """Ingest the judged groups, each on a day of its own, and let the product build its events, meanings
    and memories. Returns the photos that failed to ingest (the jobs then do not run).

    ``root`` holds the group files by the names of ``groups.json``; ``api_root`` is the path the API reads
    ``work`` from. Writes ``event_groups_manifest.json`` in ``work``.
    """
    chosen = selected_groups(groups, truth)
    target = work / GROUPS_DIR
    target.mkdir(parents=True, exist_ok=True)
    photos: list[dict[str, Any]] = []
    owner: dict[str, int] = {}
    for k, group in enumerate(chosen):
        for slot, name in enumerate(group['files']):
            dest = target / f'e{k:03d}_{slot:03d}{Path(name).suffix}'
            shutil.copyfile(root / name, dest)
            writer(dest, group_time(k, slot).strftime('%Y:%m:%d %H:%M:%S'))
            photos.append({'file': dest.name})
            owner[dest.name] = k
    failed = ingest(api, photos, f'{api_root}/{GROUPS_DIR}', SOURCE)
    if failed:
        return failed
    ids: dict[int, list[str]] = {k: [] for k in range(len(chosen))}
    for p in photos:
        ids[owner[p['file']]].append(p['image_id'])
    manifest = [
        {
            'id': g['id'],
            'kind': g['kind'],
            'status': truth[g['id']]['status'],
            'day': group_time(k, 0).strftime('%Y-%m-%d'),
            'image_ids': ids[k],
        }
        for k, g in enumerate(chosen)
    ]
    (work / MANIFEST).write_text(json.dumps(manifest), encoding='utf-8')
    for path, body in (
        ('/library/events/rebuild', {'scope': 'full'}),
        ('/library/meanings/build', {}),
        ('/library/memories/build', {}),
    ):
        wait_job(api, post_when_free(api, path, body, timeout)['id'], timeout)
    return []


# ------------------------------------------------------------------ the row


def _with_events(
    api: Api, manifest: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], int, int]:
    """Each group with the stored meaning names of its day's event, ``None`` when no event holds at
    least half of the group's photos; also the counts of groups with a split event and with none."""
    held: dict[str, int] = {}
    for card in paged(api, '/library/events', 'events'):
        day = card['start_local'][:10]
        held[day] = max(held.get(day, 0), card['photo_count'])
    grouped = group_events(api, [dict(g) for g in manifest])
    split = missing = 0
    for g in grouped:
        size = held.get(g['day'], 0)
        if size == 0:
            missing += 1
        elif 2 * size < len(g['image_ids']):
            split += 1
        else:
            continue
        g['event_meanings'] = None
    return grouped, split, missing


def _counts(groups: Sequence[Mapping[str, Any]], name: str) -> dict[str, int]:
    """True and false matched events and the positives that have an event, for one meaning."""
    positives = [
        g
        for g in groups
        if g['kind'] == name and g['status'] == 'confirmed' and g['event_meanings'] is not None
    ]
    negatives = [
        g
        for g in groups
        if g['event_meanings'] is not None
        and (
            (g['status'] == 'confirmed' and g['kind'] != name)
            or (g['status'] == 'rejected' and g['kind'] == name)
        )
    ]
    return {
        'positives': len(positives),
        'true_matched': sum(name in g['event_meanings'] for g in positives),
        'false_matched': sum(name in g['event_meanings'] for g in negatives),
    }


def _scored(
    bars: Mapping[str, Bar], name: str, counts: Mapping[str, int], encoder: str
) -> list[dict[str, Any]]:
    tp, fp, pos = counts['true_matched'], counts['false_matched'], counts['positives']
    extra = {'meaning': name, 'encoder': encoder, 'positive_events': pos, 'note': REPLAY_NOTE}
    rows = [score(bars, PRECISION, tp, tp + fp, **extra), score(bars, RECALL, tp, pos, **extra)]
    if pos < MIN_POSITIVES:
        for row in rows:
            row['verdict'] = 'too_few'
    return rows


def _ledger(name: str, counts: Mapping[str, int], encoder: str) -> dict[str, Any]:
    tp, fp, pos = counts['true_matched'], counts['false_matched'], counts['positives']
    return {
        'bar': f'event_meaning_floor_{name}',
        'verdict': 'ledger',
        'meaning': name,
        'encoder': encoder,
        'precision': tp / (tp + fp) if tp + fp else None,
        'recall': tp / pos if pos else None,
        'matched_events': tp + fp,
        'positive_events': pos,
    }


def _event_memories(api: Api, name: str) -> dict[str, Any]:
    """Pass when a memory of kind ``event`` names the meaning in its detail."""
    memories = list(paged(api, MEMORIES, 'memories', kind=EVENT_KIND))
    named = sum(
        any(m['name'] == name for m in api.get(f'{MEMORIES}/{card["memory_id"]}')['meanings'])
        for card in memories
    )
    return {
        'bar': f'event_memories_{name}',
        'verdict': 'pass' if named else 'fail',
        'meaning': name,
        'event_memories': len(memories),
        'naming_the_meaning': named,
    }


def _listing_shift(
    api: Api, manifest: Sequence[Mapping[str, Any]], name: str, encoder: str
) -> dict[str, Any]:
    """The share of photos of other kinds' confirmed groups that carry the meaning's photo edge (M3 of
    the card: the number lists single photos at the group's cut, which RQ7 did not measure)."""
    row = {'bar': f'event_meaning_listing_shift_{name}', 'meaning': name, 'encoder': encoder}
    ids = listed_meanings(api, (name,))
    if name not in ids:
        return row | {'verdict': 'not_measured', 'reason': 'the meaning is not listed'}
    listed = set(matches_of(api, ids[name]))
    others = [
        i
        for g in manifest
        if g['status'] == 'confirmed' and g['kind'] != name
        for i in g['image_ids']
    ]
    hit = sum(i in listed for i in others)
    return row | {
        'verdict': 'ledger',
        'k': hit,
        'n': len(others),
        'rate': hit / len(others) if others else None,
    }


def not_applicable() -> dict[str, Any]:
    """The row's one line when no event cut is adopted: a ledger line, neither a pass nor a fail."""
    return {'bar': ROW, 'verdict': 'ledger', 'reason': NOT_APPLICABLE}


def row_event_meanings(
    api: Api, bars: Mapping[str, Bar], manifest: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Score the adopted meanings on the event library, or say that none is adopted; exit 3 when fewer than 90 percent of the groups
    became one event that holds at least half of their photos (the row would then measure the event
    builder, not the meaning)."""
    if not ADOPTED:
        return [not_applicable()]
    if not manifest:
        return [not_measured(bars, RECALL, 'the event library has no groups')]
    encoder = str(api.get(STATUS)['model'])
    groups, split, missing = _with_events(api, manifest)
    whole = len(manifest) - split - missing
    shares = {'groups': len(manifest), 'one_event': whole, 'split': split, 'missing': missing}
    if whole < MIN_ONE_EVENT_SHARE * len(manifest):
        print(f'event_meanings: too few groups became one event: {shares}', file=sys.stderr)
        raise SystemExit(EXIT_TOO_FEW)
    rows: list[dict[str, Any]] = [{'bar': 'event_groups_one_event', 'verdict': 'ledger', **shares}]
    for name in ADOPTED:
        rows += _scored(bars, name, _counts(groups, name), encoder)
        rows.append(_event_memories(api, name))
        rows.append(_listing_shift(api, manifest, name, encoder))
    rows += [_ledger(n, _counts(groups, n), encoder) for n in MEASURED_KINDS if n not in ADOPTED]
    return rows


__all__ = [
    'ADOPTED',
    'MANIFEST',
    'MEASURED_KINDS',
    'build_event_groups',
    'event_meaning_bars',
    'not_applicable',
    'row_event_meanings',
    'selected_groups',
]
