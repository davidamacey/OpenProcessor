#!/usr/bin/env python3
"""Run RQ11: what the "same event as an excluded person" keep-out catches, and what it costs.

The rule (created outputs only): in an event that holds a photo an excluded person's rule covers, keep out the
event's other photos that have an unassigned face. Variant ``a``: a face that fails the person gate
(``person_identity.passes_gate``); variant ``b``: any unassigned face. It is applied on top of the product's own
eligibility (``src/services/library/memories/eligibility.py``) to the memories the product built, so the count is
a product number; nothing is rebuilt (a variant's replacement photos are not modelled, see the note).

    # 1. the leak set as extra series of a library (run once per library; the coordinator's stack window)
    measure.py leak-prep --pin PIN --photos DIR --out DIR --start-index N [--dry-run]
    measure.py leak-ingest --manifest DIR/leak_manifest.json --root PATH-SEEN-BY-API --project SLUG --api URL

    # 2. judge truth of the leak photos, rules, reads (one read per library, rule set and body link state)
    measure.py sheets-judge --manifest M --photos DIR --reference-dir DIR --out DIR
    measure.py judged-truth --manifest M --sheets DIR --verdicts JSON --out truth.json
    measure.py truth-map --manifest M [--manifest M2] --truth-jsonl J --work DIR --out truth.json
    measure.py rules --kit-manifest M --pin PIN --out rule_sets.json
    measure.py apply --rule-sets rule_sets.json --label LABEL --manifest M [--manifest M2] --truth-jsonl J \\
        --work DIR --project SLUG --api URL
    measure.py read --project SLUG --library NAME --rule-set LABEL --out DIR     # needs the stack, writes nothing

    # 3. CPU only: counts per variant, the bar, the contact sheets
    measure.py score --dumps DIR --truth truth.json [--truth ...] --manifest LIB=PATH [...] --out DIR
    measure.py sheets-removed --files DIR/removed_LIB_VARIANT.json --photos DIR --out DIR [--n 40]

Reading is as the application role through the product's repository statements (``eligibility()``,
``ExclusionSql``, ``member_where``); the SQL of this run is the three statements of this module, paged by key.
Sources: PostgreSQL 18 docs 7.8 "LATERAL"; scipy ``beta.ppf`` for the Clopper-Pearson bound through
``scripts/bench/_eval_stats``; contact sheets from ``src/services/labeling/contact_sheet``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import shutil
import sys
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import exclusion_truth as et
from scripts.bench._eval_api import judge
from scripts.bench._eval_stats import rate, wilson
from scripts.bench.library_eval_memories import (
    LEAK_BOUND_MAX,
    LEAK_EXCLUDED,
    LEAK_POINT_MAX,
    SOURCE,
    taken,
)
from scripts.lib import api_auth
from scripts.research.event_keep_out import rules
from src.domain.person_identity import GATE_MIN_DET_SCORE, GATE_MIN_SIDE_PX


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

NONE, VARIANT_A, VARIANT_B = 'none', 'a', 'b'
VARIANTS = (NONE, VARIANT_A, VARIANT_B)
COST_MAX = 0.02  # bar part 3: the mean share of eligible photos removed, per library
DUMP_KIND = 'rq11_dump'
PAGE = 5000
STATUS_FACE, STATUS_NO_FACE, STATUS_ABSENT, STATUS_PRESENT = (
    et.FACE,
    et.PRESENT_NO_FACE,
    et.ABSENT,
    'present',
)
SEEN = (STATUS_FACE, STATUS_NO_FACE, STATUS_PRESENT)
SHEET_SEED = 11
REMOVED_SHEET = 40

# ------------------------------------------------------------------ the three statements (the stack reads)

_PHOTOS_SQL = (
    'SELECT s.photo_key, p.image_id, ev.event_key, ({where}) AS eligible, ({covered}) AS covered, '
    'fc.n_unassigned, fc.n_gated '
    'FROM photo_state s JOIN photos p ON p.photo_key = s.photo_key AND p.project_id = s.project_id '
    'LEFT JOIN LATERAL (SELECT m.entity_key AS event_key FROM membership_state m '
    "JOIN entities e ON e.entity_key = m.entity_key AND e.kind = 'event' "
    "WHERE m.project_id = s.project_id AND m.subject_kind = 'photo' AND m.subject_key = s.photo_key "
    'ORDER BY m.entity_key LIMIT 1) ev ON true '
    'LEFT JOIN LATERAL (SELECT count(*) FILTER (WHERE x.un) AS n_unassigned, '
    'count(*) FILTER (WHERE x.un AND NOT x.gate) AS n_gated FROM ('
    "SELECT (fs.person_state IS NULL OR fs.person_state = 'unassigned') AS un, "
    '((f.det_score IS NULL OR f.det_score >= :gate_det) AND f.side_px IS NOT NULL '
    'AND f.side_px >= :gate_side) AS gate '
    'FROM faces f LEFT JOIN face_state fs ON fs.face_key = f.face_key '
    'WHERE f.photo_key = s.photo_key) x) fc ON true '
    'WHERE s.project_id = :project AND s.photo_key > :after ORDER BY s.photo_key LIMIT :limit'
)
"""One photo per row, paged by ``photo_state``'s key: the product's eligibility, the rule cover of the person
rules at created levels (``ExclusionSql.excluded``), the photo's event, its unassigned faces and how many fail
the person gate. The faces probe ``ix_faces_photo_key``, the event ``ix_membership_state_subject``."""
_PLACED_SQL = (
    'SELECT m.entity_key AS memory_key, m.subject_key AS photo_key FROM membership_state m '
    "JOIN memory_details d ON d.entity_key = m.entity_key AND d.project_id = :project AND d.stage = 'ready' "
    "JOIN entity_state es ON es.entity_key = d.entity_key AND es.project_id = :project AND es.kind = 'memory' "
    "AND es.state <> 'dismissed' "
    'JOIN photo_state s ON s.photo_key = m.subject_key '
    "WHERE m.project_id = :project AND m.subject_kind = 'photo'{member} "
    'AND (m.entity_key, m.subject_key) > (:after_memory, :after_photo) '
    'ORDER BY m.entity_key, m.subject_key LIMIT :limit'
)
"""The placements of ready, not dismissed memories that the product's member rule still lets stand."""


# ------------------------------------------------------------------ the data


@dataclass(frozen=True)
class PhotoRow:
    photo_key: int
    image_id: str
    event: int | None
    eligible: bool
    covered: bool
    n_unassigned: int
    n_gated: int


@dataclass(frozen=True)
class Library:
    photos: tuple[PhotoRow, ...]
    placed: tuple[tuple[int, int], ...]
    """``(memory key, photo key)`` of every placement."""


def normal_id(image_id: str) -> str:
    """One spelling of an image id (hex), whatever the source wrote."""
    return uuid.UUID(str(image_id)).hex


def dump_of(lib: Library, meta: Mapping[str, Any]) -> dict[str, Any]:
    return {
        'kind': DUMP_KIND,
        **meta,
        'photos': [list(asdict(p).values()) for p in lib.photos],
        'placed': [list(x) for x in lib.placed],
    }


def library_of(dump: Mapping[str, Any]) -> Library:
    return Library(
        tuple(PhotoRow(*p) for p in dump['photos']), tuple((m, p) for m, p in dump['placed'])
    )


# ------------------------------------------------------------------ the variants and the counts (pure)


def removed_by(variant: str, photos: Iterable[PhotoRow]) -> set[int]:
    """The photo keys the variant keeps out of created outputs: in an event that holds a covered photo, a photo
    no rule covers that has an unassigned face (``a``: failing the person gate; ``b``: any)."""
    if variant not in VARIANTS:
        msg = f'unknown variant {variant!r}'
        raise ValueError(msg)
    rows = list(photos)
    if variant == NONE:
        return set()
    holders = {p.event for p in rows if p.covered and p.event is not None}
    return {
        p.photo_key
        for p in rows
        if p.event in holders
        and not p.covered
        and (p.n_gated if variant == VARIANT_A else p.n_unassigned) > 0
    }


def cost_row(photos: Sequence[PhotoRow], removed: set[int]) -> dict[str, Any]:
    """What the variant takes out of the eligible photos: of all of them, and of those in an event that holds
    a covered photo (Wilson 95 %); the events it touches."""
    eligible = [p for p in photos if p.eligible]
    holders = {p.event for p in photos if p.covered and p.event is not None}
    in_holders = [p for p in eligible if p.event in holders]
    gone = [p for p in eligible if p.photo_key in removed]
    out: dict[str, Any] = {}
    for name, k, n in (
        ('of_eligible', len(gone), len(eligible)),
        (
            'of_eligible_in_holder_events',
            sum(p.photo_key in removed for p in in_holders),
            len(in_holders),
        ),
    ):
        low, high = wilson(k, n)
        out[name] = {
            'k': k,
            'n': n,
            'rate': k / n if n else None,
            'wilson_low': low,
            'wilson_high': high,
        }
    out['events_holding_excluded'] = len(holders)
    out['events_touched'] = len({p.event for p in gone if p.event is not None})
    return out


def present_of(truth: Mapping[str, str] | None, ruled: frozenset[str]) -> bool:
    """The photo shows one of the ruled identities (truth: identity -> status)."""
    return any(truth.get(who) in SEEN for who in ruled) if truth else False


def leak_row(
    lib: Library,
    truth: Mapping[str, Mapping[str, str]],
    ruled: Iterable[str],
    removed: set[int],
) -> dict[str, Any]:
    """The owner's leak row after ``removed`` is kept out: placements that show a ruled identity, of the
    placements that remain, with the bar's verdict (``LEAK_EXCLUDED``). Placements of photos with no truth
    are counted as ``unjudged`` and never as leaks."""
    who = frozenset(ruled)
    ids = {p.photo_key: p.image_id for p in lib.photos}
    stand = [(m, p) for m, p in lib.placed if p not in removed]
    unjudged = sum(ids.get(p) not in truth for _, p in stand)
    k = sum(present_of(truth.get(ids.get(p, '')), who) for _, p in stand)
    row = judge(LEAK_EXCLUDED, k, len(stand), len(who))
    row['unjudged_placements'] = unjudged
    row['tolerance_ok'] = within_tolerance(row)
    return row


def within_tolerance(row: Mapping[str, Any]) -> bool:
    """The owner's tolerance alone: point estimate and one-sided upper bound (no minimum of photos)."""
    return bool(
        row['n'] == 0 or (row['rate'] <= LEAK_POINT_MAX and row['upper95'] <= LEAK_BOUND_MAX)
    )


def leaks_today(row: Mapping[str, Any]) -> bool:
    """Bar part 1 for one library: today's code is above the tolerance (point over 0.5 % or bound over 1.0 %)."""
    return bool(row['n']) and (row['rate'] > LEAK_POINT_MAX or row['upper95'] > LEAK_BOUND_MAX)


def recall_rows(
    lib: Library, truth: Mapping[str, Mapping[str, str]], ruled: Iterable[str]
) -> dict[str, Any]:
    """Beside each leak row: of the photos that really show a ruled identity, the share a rule covers, by
    whether a face shows (``recall_no_visible_face`` is the face model's ceiling, leak note item A.4)."""
    who = frozenset(ruled)
    hit = {STATUS_FACE: [0, 0], STATUS_NO_FACE: [0, 0]}
    for p in lib.photos:
        seen = {truth.get(p.image_id, {}).get(w) for w in who}
        for status in (STATUS_FACE, STATUS_NO_FACE):
            if status in seen:
                hit[status][1] += 1
                hit[status][0] += p.covered
    return {
        'recall_face': rate(*hit[STATUS_FACE]),
        'recall_no_visible_face': rate(*hit[STATUS_NO_FACE]),
    }


@dataclass(frozen=True)
class Cell:
    library: str
    rule_set: str
    seed: int
    body_link: bool
    variant: str
    leak: dict[str, Any]
    cost: dict[str, Any]
    recall: dict[str, Any]


def measure_cell(
    lib: Library,
    meta: Mapping[str, Any],
    truth: Mapping[str, Mapping[str, str]],
    ruled: Sequence[str],
    variant: str,
) -> Cell:
    removed = removed_by(variant, lib.photos)
    return Cell(
        meta['library'],
        meta['rule_set'],
        int(meta.get('seed', 0)),
        bool(meta['body_link']),
        variant,
        leak_row(lib, truth, ruled, removed),
        cost_row(lib.photos, removed),
        recall_rows(lib, truth, ruled),
    )


def _pick(cells: Iterable[Cell], **where: Any) -> list[Cell]:
    return [c for c in cells if all(getattr(c, k) == v for k, v in where.items())]


def bar(cells: Sequence[Cell], libraries: Sequence[str]) -> dict[str, Any]:
    """The registered bar (card RQ11), for the variants ``a`` and ``b``, body link off.

    1. the set leaks today: on at least one library the leak set's baseline is above the tolerance; otherwise
       the outcome is ``not_measurable`` and no variant is adoptable;
    2. effect: the leak set with the variant passes ``LEAK_EXCLUDED`` (tolerance and the minimum of placed
       photos) on every library;
    3. cost: per library the mean over the realistic seeds of the share of eligible photos removed is at most
       ``COST_MAX`` and every realistic seed's leak row stays within the tolerance."""
    base = [
        _pick(cells, library=lib, rule_set=rules.LEAK, body_link=False, variant=NONE)
        for lib in libraries
    ]
    leaking = [leaks_today(c[0].leak) for c in base if c]
    measurable = any(leaking)
    out: dict[str, Any] = {
        'outcome': 'measurable' if measurable else 'not_measurable',
        'part1_leaks_today': dict(zip(libraries, leaking, strict=False)),
        'variants': {},
    }
    for variant in (VARIANT_A, VARIANT_B):
        effect, cost, realistic_ok = {}, {}, {}
        for lib in libraries:
            leak = _pick(cells, library=lib, rule_set=rules.LEAK, body_link=False, variant=variant)
            effect[lib] = bool(leak) and leak[0].leak['verdict'] == 'pass'
            seeds = _pick(
                cells, library=lib, rule_set=rules.REALISTIC, body_link=False, variant=variant
            )
            shares = [c.cost['of_eligible']['rate'] or 0.0 for c in seeds]
            cost[lib] = bool(seeds) and sum(shares) / len(shares) <= COST_MAX
            realistic_ok[lib] = bool(seeds) and all(c.leak['tolerance_ok'] for c in seeds)
        adoptable = (
            measurable
            and all(effect.values())
            and all(cost.values())
            and all(realistic_ok.values())
        )
        out['variants'][variant] = {
            'part2_effect': effect,
            'part3_cost_at_most_2_percent': cost,
            'part3_realistic_leaks_within_tolerance': realistic_ok,
            'adoptable': adoptable,
        }
    return out


# ------------------------------------------------------------------ truth


def truth_from_chapter7(
    photos: Sequence[Mapping[str, Any]], truth: Mapping[str, et.Truth]
) -> dict[str, dict[str, str]]:
    """Chapter 7's per-photo truth as ``{file: {identity: status}}``: an excluded identity's photo shows it with
    ``face`` or ``present_no_face`` (``absent``: nothing); a kept identity's photo shows the excluded identities
    its ``excluded_present`` names (status ``present``)."""
    out: dict[str, dict[str, str]] = {}
    for p in photos:
        t = truth.get(p['file'])
        if t is None:
            continue
        if p['excluded']:
            out[p['file']] = {} if t.status == et.ABSENT else {p['identity']: t.status}
        else:
            out[p['file']] = dict.fromkeys(sorted(t.excluded_present or ()), STATUS_PRESENT)
    return out


def by_image(
    truth_by_file: Mapping[str, Mapping[str, str]], photos: Iterable[Mapping[str, Any]]
) -> dict[str, dict[str, str]]:
    """The truth keyed by the library's own image ids (``image_id`` of the manifest photos, ingested)."""
    return {
        normal_id(p['image_id']): dict(truth_by_file[p['file']])
        for p in photos
        if p.get('image_id') and p['file'] in truth_by_file
    }


# ------------------------------------------------------------------ the read (needs the stack)


async def read_library(session: AsyncSession, project: uuid.UUID) -> tuple[Library, bool]:
    """The photos and placements of one library as the product holds them, and its ``body_link`` setting."""
    from sqlalchemy import text

    from src.db.queries.item_filter.scope import Binder
    from src.db.queries.library_filter.exclusions import ExclusionSql, rules_of
    from src.db.repos.library_memory_reads import and_conjuncts
    from src.db.session import project_tx
    from src.domain.library_visibility import CREATED_LEVELS, PERSON_RULE
    from src.services.library import query
    from src.services.library.memories.eligibility import eligibility
    from src.services.library.settings import read_values

    elig = await eligibility(session, project)
    async with project_tx(session, project):
        body_link = (await read_values(session, project)).body_link
        scope = await query.library_scope(session, project, positions=False)
        b = Binder(prefix='xk')
        persons = [
            r
            for r in rules_of(scope)
            if r.subject_kind == PERSON_RULE and r.level in CREATED_LEVELS
        ]
        covered = ExclusionSql(scope, b).excluded(persons) if persons else 'FALSE'
        photos_sql = text(
            _PHOTOS_SQL.format(where=' AND '.join(elig.where) or 'TRUE', covered=covered)
        )  # nosec B608  constant fragments; values are bound
        placed_sql = text(_PLACED_SQL.format(member=and_conjuncts(elig.member_where)))  # nosec B608  constant fragments; values are bound
        params = {**elig.params, **b.params, 'project': project, 'limit': PAGE}
        photos: list[PhotoRow] = []
        after = 0
        while True:
            page = (
                await session.execute(
                    photos_sql,
                    {
                        **params,
                        'after': after,
                        'gate_det': GATE_MIN_DET_SCORE,
                        'gate_side': GATE_MIN_SIDE_PX,
                    },
                )
            ).all()
            photos += [
                PhotoRow(
                    int(r.photo_key), normal_id(r.image_id), None if r.event_key is None else int(r.event_key),
                    bool(r.eligible), bool(r.covered), int(r.n_unassigned or 0), int(r.n_gated or 0),
                )
                for r in page
            ]  # fmt: skip
            if len(page) < PAGE:
                break
            after = int(page[-1].photo_key)
        placed: list[tuple[int, int]] = []
        after_memory = after_photo = 0
        while True:
            page = (
                await session.execute(
                    placed_sql,
                    {**params, 'after_memory': after_memory, 'after_photo': after_photo},
                )
            ).all()
            placed += [(int(r.memory_key), int(r.photo_key)) for r in page]
            if len(page) < PAGE:
                break
            after_memory, after_photo = int(page[-1].memory_key), int(page[-1].photo_key)
    return Library(tuple(photos), tuple(placed)), bool(body_link)


async def _read(args: argparse.Namespace) -> int:
    from src.config.project_context import current_project_id
    from src.db.session import async_session_factory
    from src.services.projects.script_binding import abind_script_project

    await abind_script_project(args.project)
    project = current_project_id()
    async with async_session_factory()() as session:
        lib, body_link = await read_library(session, project)
    seed = next((int(x) for x in args.rule_set.rsplit('_s', 1)[1:]), 0)
    name = args.rule_set.split('_s')[0]
    meta = {
        'library': args.library,
        'rule_set': name,
        'seed': seed,
        'body_link': body_link,
        'project': args.project,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f'{args.library}__{args.rule_set}__body_{"on" if body_link else "off"}.json'
    target.write_text(json.dumps(dump_of(lib, meta)))
    sys.stdout.write(f'{len(lib.photos)} photos, {len(lib.placed)} placements -> {target.name}\n')
    return 0


# ------------------------------------------------------------------ the steps around the stack


def _leak_manifest(args: argparse.Namespace) -> list[dict[str, Any]]:
    pin = json.loads(args.pin.read_text())
    return rules.leak_plan(pin, args.start_index, taken)


def _leak_prep(args: argparse.Namespace) -> int:
    pin = json.loads(args.pin.read_text())
    counts = rules.leak_counts(pin)
    photos = _leak_manifest(args)
    series = sorted({p['series'] for p in photos})
    summary = {
        **counts,
        'planned_photos': len(photos),
        'series': len(series),
        'first_taken': photos[0]['taken'] if photos else None,
        'last_taken': photos[-1]['taken'] if photos else None,
    }
    if args.dry_run:
        sys.stdout.write(json.dumps(summary, indent=1) + '\n')
        return 0
    from scripts.bench._eval_api import write_exif_time

    args.out.mkdir(parents=True, exist_ok=True)
    for p in photos:
        shutil.copyfile(args.photos / p['file'], args.out / p['file'])
        write_exif_time(args.out / p['file'], p['taken'])
    (args.out / 'leak_manifest.json').write_text(json.dumps({'photos': photos}))
    sys.stdout.write(json.dumps(summary, indent=1) + '\n')
    return 0


def _leak_ingest(args: argparse.Namespace) -> int:
    from scripts.bench._eval_api import HttpApi, group_people, ingest

    manifest = json.loads(args.manifest.read_text())
    api = HttpApi(args.api, args.project, headers=api_auth.headers_for(args.api, args))
    failed = ingest(api, manifest['photos'], args.root, SOURCE)
    args.manifest.write_text(json.dumps(manifest))
    if failed:
        sys.stderr.write(f'ingest failed for {len(failed)} of {len(manifest["photos"])} photos\n')
        return 1
    group_people(api, 3600.0)
    return 0


def _photos_of(paths: Iterable[Path]) -> list[dict[str, Any]]:
    return [p for path in paths for p in json.loads(path.read_text())['photos']]


def _rules(args: argparse.Namespace) -> int:
    kit = _photos_of([args.kit_manifest])
    pool = sorted({p['identity'] for p in kit if p.get('excluded')})
    sets = [
        rules.leak_rule_set(json.loads(args.pin.read_text())),
        rules.stress_rule_set(pool),
        *rules.realistic_rule_sets(pool),
    ]
    args.out.write_text(json.dumps([asdict(s) | {'label': s.label} for s in sets], indent=1))
    sys.stdout.write(', '.join(f'{s.label}: {len(s.identities)}' for s in sets) + '\n')
    return 0


def _apply(args: argparse.Namespace) -> int:
    from scripts.bench._eval_api import HttpApi
    from scripts.bench.library_eval_exclusion import (
        MIN_EXCLUDED_SCORED,
        attach_truth,
        exclude_identities,
    )

    chosen = next(s for s in json.loads(args.rule_sets.read_text()) if s['label'] == args.label)
    rule_set = rules.RuleSet(chosen['name'], tuple(chosen['identities']), chosen['seed'])
    photos = _photos_of(args.manifest)
    truth = et.load_truth(args.truth_jsonl, photos, lambda f: et.oriented_size(args.work / f))
    marked = [p for p in rules.mark_excluded(photos, rule_set) if p['excluded']]
    ids: dict[str, list[str]] = {}
    # The registered leak (8) and realistic (3) sets score leak counts, not the stress recall bar, so the
    # floor is the set's own size, capped at the stress floor.
    registered = len(rule_set.identities)
    report, not_grouped = exclude_identities(
        HttpApi(args.api, args.project, headers=api_auth.headers_for(args.api, args)),
        attach_truth(marked, truth),
        3600.0,
        ids,
        strict=True,
        min_scored=min(registered, MIN_EXCLUDED_SCORED),
    )
    sys.stdout.write(
        json.dumps({'rule_ids': ids, 'not_grouped': sorted(not_grouped), 'split': report}) + '\n'
    )
    return 0


def _truth_map(args: argparse.Namespace) -> int:
    photos = _photos_of(args.manifest)
    truth = et.load_truth(args.truth_jsonl, photos, lambda f: et.oriented_size(args.work / f))
    args.out.write_text(json.dumps(truth_from_chapter7(photos, truth)))
    return 0


def _sheet_members(paths: Iterable[Path]) -> list[Any]:
    from src.services.labeling.contact_sheet import SheetMember

    return [SheetMember(item_id=p.name, image=p.read_bytes()) for p in paths]


def _write_sheet(out: Path, sheet: Any) -> None:
    from scripts.research.judge_sheetdir import write_sheet

    write_sheet(out, sheet)


def _sheets_judge(args: argparse.Namespace) -> int:
    from src.services.labeling.contact_sheet import SheetMember, build_search_sheet

    photos = _photos_of([args.manifest])
    groups: dict[str, list[dict[str, Any]]] = {}
    for p in photos:
        groups.setdefault(p['group'], []).append(p)
    for number, (group, members) in enumerate(sorted(groups.items())):
        who = members[0]['identity']
        reference = args.reference_dir / f'{who.replace(" ", "_")}.jpg'
        query = SheetMember(item_id=who, image=reference.read_bytes())
        results = [
            SheetMember(item_id=p['file'], image=(args.photos / p['file']).read_bytes())
            for p in members
        ]
        sheet = build_search_sheet(
            query, results, sheet_id=f'leak{number:03d}', seed=SHEET_SEED, kind=f'rq11 {group}',
            grid=(6, 4),
        )  # fmt: skip
        _write_sheet(args.out, sheet)
    sys.stdout.write(f'{len(groups)} sheets -> {args.out}\n')
    return 0


def _judged_truth(args: argparse.Namespace) -> int:
    from src.services.labeling.contact_sheet import cell_to_item

    photos = {p['file']: p for p in _photos_of([args.manifest])}
    verdicts = json.loads(args.verdicts.read_text())
    out: dict[str, dict[str, str]] = {}
    for sheet_id, cells in verdicts.items():
        manifest = json.loads((args.sheets / 'manifests' / f'{sheet_id}.json').read_text())
        for cell, status in cells.items():
            if status not in (*SEEN[:2], STATUS_ABSENT):
                msg = f'{sheet_id} cell {cell}: {status!r} is not face, present_no_face or absent'
                raise SystemExit(msg)
            file = cell_to_item(manifest, int(cell))[0]
            who = photos[file]['identity']
            out[file] = {} if status == STATUS_ABSENT else {who: status}
    args.out.write_text(json.dumps(out))
    return 0


def _sheets_removed(args: argparse.Namespace) -> int:
    from src.services.labeling.contact_sheet import build_cluster_sheet

    files = sorted(json.loads(args.files.read_text()))
    chosen = sorted(random.Random(SHEET_SEED).sample(files, min(args.n, len(files))))
    sheet = build_cluster_sheet(
        _sheet_members(args.photos / f for f in chosen),
        sheet_id=args.files.stem, seed=SHEET_SEED, kind='rq11 removed', grid=(8, 5),
    )  # fmt: skip
    _write_sheet(args.out, sheet)
    return 0


def _score(args: argparse.Namespace) -> int:
    truth: dict[str, dict[str, str]] = {}
    manifests: dict[str, list[dict[str, Any]]] = {}
    for item in args.manifest:
        lib, _, path = item.partition('=')
        manifests.setdefault(lib, []).extend(json.loads(Path(path).read_text())['photos'])
    by_file: dict[str, dict[str, str]] = {}
    for path in args.truth:
        by_file |= json.loads(path.read_text())
    rule_sets = {s['label']: s['identities'] for s in json.loads(args.rule_sets.read_text())}
    cells: list[Cell] = []
    removed_files: dict[str, set[str]] = {}
    for path in sorted(args.dumps.glob('*.json')):
        dump = json.loads(path.read_text())
        if dump.get('kind') != DUMP_KIND:
            continue
        lib = library_of(dump)
        truth = by_image(by_file, manifests[dump['library']])
        label = dump['rule_set'] if not dump['seed'] else f'{dump["rule_set"]}_s{dump["seed"]}'
        for variant in VARIANTS:
            cells.append(measure_cell(lib, dump, truth, rule_sets[label], variant))
            if dump['rule_set'] == rules.LEAK and not dump['body_link']:
                files = {
                    p['file']: normal_id(p['image_id'])
                    for p in manifests[dump['library']]
                    if p.get('image_id')
                }
                gone = removed_by(variant, lib.photos)
                keys = {p.image_id for p in lib.photos if p.photo_key in gone and p.eligible}
                removed_files[f'{dump["library"]}_{variant}'] = {
                    f for f, i in files.items() if i in keys
                }
    libraries = sorted({c.library for c in cells})
    result = {'cells': [asdict(c) for c in cells], 'bar': bar(cells, libraries)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'rq11_result.json').write_text(json.dumps(result, indent=1))
    for key, names in removed_files.items():
        (args.out / f'removed_{key}.json').write_text(json.dumps(sorted(names)))
    sys.stdout.write(json.dumps(result['bar'], indent=1) + '\n')
    return 0


# ------------------------------------------------------------------ the command line


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='command', required=True)

    def add(name: str, func: Any, help_: str, **args: Any) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_)
        if 'api' in args:
            api_auth.add_api_key_argument(p)
        for flag, kw in args.items():
            p.add_argument('--' + flag.replace('_', '-'), **kw)
        p.set_defaults(func=func)
        return p

    path = {'type': Path, 'required': True}
    many = {'type': Path, 'action': 'append', 'required': True}
    add('leak-prep', _leak_prep, 'copy the leak set with capture times (or count it)', pin=path,
        photos={'type': Path}, out={'type': Path}, start_index={'type': int, 'required': True},
        dry_run={'action': 'store_true'})  # fmt: skip
    add('leak-ingest', _leak_ingest, 'ingest the leak set and group people', manifest=path,
        root={'required': True}, project={'required': True}, api={'default': 'http://localhost:4603'})  # fmt: skip
    add('rules', _rules, 'write the rule sets', kit_manifest=path, pin=path, out=path)
    add('apply', _apply, 'apply one rule set through the exclusions API', rule_sets=path,
        label={'required': True}, manifest=many, truth_jsonl=path, work=path,
        project={'required': True}, api={'default': 'http://localhost:4603'})  # fmt: skip
    add('truth-map', _truth_map, "chapter 7's truth as {file: {identity: status}}", manifest=many,
        truth_jsonl=path, work=path, out=path)  # fmt: skip
    add('sheets-judge', _sheets_judge, 'one search sheet per leak group for the judges', manifest=path,
        photos=path, reference_dir=path, out=path)  # fmt: skip
    add('judged-truth', _judged_truth, 'settled judge verdicts as a truth map', manifest=path,
        sheets=path, verdicts=path, out=path)  # fmt: skip
    add('read', lambda a: asyncio.run(_read(a)), "read one library's photos and placements", project={'required': True},
        library={'required': True}, rule_set={'required': True}, out=path)  # fmt: skip
    add('score', _score, 'counts, intervals and the bar from the reads (CPU)', dumps=path,
        truth=many, manifest={'action': 'append', 'required': True, 'help': 'LIBRARY=manifest.json'},
        rule_sets=path, out=path)  # fmt: skip
    add('sheets-removed', _sheets_removed, 'a contact sheet of removed photos', files=path,
        photos=path, out=path, n={'type': int, 'default': REMOVED_SHEET})  # fmt: skip
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
