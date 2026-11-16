#!/usr/bin/env python3
"""Export the verified behaviour of the Python fold as JSON, for the Rust fold to be tested against.

The storage step 1 holds a verified fold (``src/domain/fold.py``), its claims, the claim matcher and
``apply()``. The Rust backend re-implements them; this script freezes what the Python code does, once,
as data a Rust test reads without Python. It reuses the step-1 tests' generators and helpers by
import and never copies their logic. Output is deterministic: sorted keys, fixed seeds, no clock.

    .venv/bin/python -m scripts.codegen.export_fold_oracle \\
        --out contracts/json/fold_oracle --full-out <dir for the full sequence set>

Encoding (also written into ``README.md`` beside the files):

* an object for every dataclass and payload; every field is always present; ``None`` is ``null``
  and "missing" never means anything
* an enum is its string value; a tuple, list, set and frozenset is an array (a set is sorted)
* a datetime is UTC, ``YYYY-MM-DDTHH:MM:SS.ffffffZ``; an id is the string or integer the wire carries
* an act is the array ``[name, arg, ...]`` of the differential test, a box is ``[x1, y1, x2, y2]``
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
from collections import Counter
from datetime import UTC, datetime
from enum import Enum
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from pydantic import BaseModel

from src.config.project_context import bind_project
from src.db.repos.results import (
    RANK_CHANGING_TABLES,
    RANK_NEUTRAL_TABLES,
    RESULT_SPECS,
    ResultWrite,
)
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import PAYLOAD_MODELS
from src.domain.claims import Claim, Subject
from src.domain.results import (
    ClassOpinion,
    DetectionResult,
    ItemInputs,
    ItemRow,
    MachineBox,
    MachineText,
    RegionResult,
    RegistrySnapshot,
)
from tests.conftest import DEFAULT_RECORD
from tests.domain import test_claim_match
from tests.domain.doc_world import DocWorld, RefusedError
from tests.domain.fold_support import REGISTRY, SETTINGS
from tests.domain.fold_world import FoldWorld
from tests.domain.test_fold_truth_table import ALPHABET, PREDICATES
from tests.domain.world_acts import Act, random_sequence
from tests.domain.world_compare import _as_pointed_at, _region_write, fold_predicates
from tests.storage import test_apply_offline as apply_tests


REPO_ROOT = Path(__file__).resolve().parents[2]
SEEDS = range(2000)  # tests/domain/test_fold_differential.py: SEEDS
SEQUENCE_LENGTH = 8  # world_compare.run_seed's default length
CLASSIFIERS = (None, 'van')  # tests/domain/test_fold_truth_table.py
MAX_FILE_BYTES = 9_000_000  # the repository's large-file cap is 10 MiB
MIN_COVER = 50
FROM_REVISION = '0009_ingest_retry_at'
TO_REVISION = '0010_storage_record'
SQL_NAME = '0010_storage_record.sql'

# ----- encoding ----------------------------------------------------------------------------------


def enc(value: Any) -> Any:
    """The JSON form of a value (rules in the module docstring)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return enc(value.value)
    if isinstance(value, datetime):
        return value.astimezone(UTC).strftime('%Y-%m-%dT%H:%M:%S.%fZ')
    if isinstance(value, BaseModel):
        return enc(value.model_dump(mode='json'))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: enc(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, (set, frozenset)):
        return sorted((enc(v) for v in value), key=lambda v: json.dumps(v, sort_keys=True))
    if isinstance(value, (list, tuple)):
        return [enc(v) for v in value]
    if isinstance(value, dict):
        return {str(k): enc(v) for k, v in value.items()}
    msg = f'no JSON form for {type(value).__name__}'
    raise TypeError(msg)


def dump_line(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def parse_time(text: str | None) -> datetime | None:
    return (
        None
        if text is None
        else datetime.strptime(text, '%Y-%m-%dT%H:%M:%S.%fZ').replace(tzinfo=UTC)
    )


def _box(value: list[float] | None) -> tuple[float, ...] | None:
    return None if value is None else tuple(value)


def decode_claim(d: dict[str, Any]) -> Claim:
    kind = ClaimKind(d['kind'])
    s = d['subject']
    subject = Subject(
        SubjectKind(s['kind']),
        s['photo_key'],
        s['crop_id'],
        s['box_id'],
        _box(s['bbox']),  # type: ignore[arg-type]
        _box(s['machine_bbox']),  # type: ignore[arg-type]
        s['frame'],
        s['pair_id'],
    )
    at = parse_time(d['at'])
    assert at is not None
    return Claim(
        d['claim_id'],
        at,
        ActorKind(d['actor_kind']),
        d['actor'],
        d['op_id'],
        kind,
        subject,
        PAYLOAD_MODELS[kind].model_validate(d['payload']),
        d['withdraws_claim_id'],
    )


def decode_inputs(d: dict[str, Any]) -> ItemInputs:
    """The inverse of :func:`enc` for ``ItemInputs``: what a Rust test's own decoder does."""
    at = parse_time

    def detection(x: dict[str, Any]) -> DetectionResult:
        return DetectionResult(**{**x, 'bbox': tuple(x['bbox']), 'created_at': at(x['created_at'])})

    def opinion(x: dict[str, Any]) -> ClassOpinion:
        return ClassOpinion(**{**x, 'created_at': at(x['created_at'])})

    def machine_box(x: dict[str, Any]) -> MachineBox:
        text = None if x['text'] is None else MachineText(**x['text'])
        return MachineBox(**{**x, 'bbox': tuple(x['bbox']), 'text': text})

    region = d['region']
    if region is not None:
        region = RegionResult(**{**region, 'detected_at': at(region['detected_at'])})
    return ItemInputs(
        item=ItemRow(**{**d['item'], 'created_at': at(d['item']['created_at'])}),
        frame=d['frame'],
        detections=tuple(detection(x) for x in d['detections']),
        opinions=tuple(opinion(x) for x in d['opinions']),
        region=region,
        boxes=tuple(machine_box(x) for x in d['boxes']),
        claims=tuple(decode_claim(x) for x in d['claims']),
    )


# ----- the fold's trace of one act sequence -------------------------------------------------------


def _step(fold_world: FoldWorld, *, predicates: bool) -> dict[str, Any]:
    folded = fold_world.fold()
    out: dict[str, Any] = {
        'inputs': enc(fold_world.inputs()),
        'state': enc(folded.state),
        'boxes': enc(folded.boxes),
        'conflicts': enc(folded.conflicts),
    }
    if predicates:
        out['predicates'] = enc(fold_predicates(fold_world))
    return out


def trace(classifier: str | None, acts: list[Act], *, predicates: bool = False) -> dict[str, Any]:
    """The acts and the fold after every one, driven exactly as ``world_compare.run_acts`` does."""
    doc, fold = DocWorld(classifier), FoldWorld(classifier)
    steps: list[dict[str, Any]] = []
    stopped = None
    for act in acts:
        shown_before = [b.bbox_norm for b in doc.boxes()]
        try:
            doc.apply(act) if act[0] != 'region_write' else _region_write(doc, fold, act)
            doc_refused = False
        except RefusedError:
            doc_refused = True
        applied = act
        try:
            if act[0] != 'region_write':
                applied = _as_pointed_at(act, shown_before, fold)
                fold.apply(applied)
            fold_refused = False
        except RefusedError:
            fold_refused = True
        step = {
            'act': enc(act),
            'applied_act': enc(applied),
            'refused': fold_refused,
            **_step(fold, predicates=predicates),
        }
        steps.append(step)
        if doc_refused != fold_refused:
            stopped = 'refusal_mismatch'
            break
    return {'classifier': classifier, 'steps': steps, 'stopped': stopped}


def sequence_record(seed: int) -> dict[str, Any]:
    classifier, acts = random_sequence(seed, SEQUENCE_LENGTH)
    return {'seed': seed, **trace(classifier, acts)}


def truth_histories() -> list[tuple[str | None, list[Act]]]:
    out: list[tuple[str | None, list[Act]]] = []
    for classifier in CLASSIFIERS:
        for length in (1, 2, 3):
            out += [(classifier, list(acts)) for acts in itertools.product(ALPHABET, repeat=length)]
    return out


def truth_record(n: int, classifier: str | None, acts: list[Act]) -> dict[str, Any]:
    """One row: a history, and the fold with every predicate after its last act. The rows of the
    shorter histories are the earlier steps of the longer ones, so each step is stored once."""
    traced = trace(classifier, acts, predicates=True)
    return {
        'row': n,
        'classifier': classifier,
        'acts': enc(acts),
        'stopped': traced['stopped'],
        'step': traced['steps'][-1],
    }


def claim_kinds_of(record: dict[str, Any]) -> Counter[str]:
    """Each claim of the sequence once: the claims of its last step."""
    if not record['steps']:
        return Counter()
    return Counter(c['kind'] for c in record['steps'][-1]['inputs']['claims'])


# ----- claim_match cases --------------------------------------------------------------------------


def claim_match_cases() -> list[dict[str, Any]]:
    """Every call the step-1 claim-match tests make, recorded while the tests themselves run."""
    cases: list[dict[str, Any]] = []
    current = {'name': ''}
    real_items, real_boxes = test_claim_match.match_items, test_claim_match.match_boxes
    real_resolve = RegistrySnapshot.resolve

    def items(frame: int, detections: Any, claims: Any) -> Any:
        detections, claims = list(detections), list(claims)
        result = real_items(frame, detections, claims)
        cases.append(
            {
                'function': 'match_items',
                'test': current['name'],
                'photo_frame': frame,
                'detections': enc(detections),
                'claims': enc(claims),
                'result': enc(result),
            }
        )
        return result

    def boxes(claimed: Any, machine: Any) -> Any:
        result = real_boxes(claimed, machine)
        cases.append(
            {
                'function': 'match_boxes',
                'test': current['name'],
                'claimed': enc(claimed),
                'machine': enc(machine),
                'result': enc(result),
            }
        )
        return result

    def resolve(self: RegistrySnapshot, name: str, hint: int | None = None) -> Any:
        result = real_resolve(self, name, hint)
        cases.append(
            {
                'function': 'registry_resolve',
                'test': current['name'],
                'registry': enc(self),
                'name': name,
                'hint': hint,
                'result': enc(result),
            }
        )
        return result

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(test_claim_match, 'match_items', items)
        mp.setattr(test_claim_match, 'match_boxes', boxes)
        mp.setattr(RegistrySnapshot, 'resolve', resolve)
        for name in sorted(n for n in dir(test_claim_match) if n.startswith('test_')):
            current['name'] = name
            getattr(test_claim_match, name)()
    for n, case in enumerate(cases):
        case['case'] = n
    return cases


# ----- result tables ------------------------------------------------------------------------------


def result_tables() -> list[dict[str, Any]]:
    out = []
    for position, (name, spec) in enumerate(RESULT_SPECS.items()):
        out.append(
            {
                'table': name,
                'order': position,
                'key': list(spec.key),
                'model': spec.model.__name__,
                'rank_changing': name in RANK_CHANGING_TABLES,
                'rank_neutral': name in RANK_NEUTRAL_TABLES,
            }
        )
    return out


# ----- apply() outcomes ---------------------------------------------------------------------------


def _outcome(rec: Any, out: Any, calls_from: int, locks_from: int) -> dict[str, Any]:
    return {
        'outcome': enc(out),
        'calls': list(rec.calls[calls_from:]),
        'locked_with': enc(rec.locked_with[locks_from:]),
        'state_ranks': {str(k): f.state.rank for k, f in sorted(rec.states.items())},
        'deleted': enc(rec.deleted),
    }


def apply_cases() -> list[dict[str, Any]]:
    """The calls of ``tests/storage/test_apply_offline.py`` as data: inputs and outcome fields."""
    t = apply_tests
    cases: list[dict[str, Any]] = []

    def scenario(name: str, make: Any, **recorder_kw: Any) -> None:
        with pytest.MonkeyPatch.context() as mp:
            rec = t.Recorder(mp, **recorder_kw)
            runs: list[dict[str, Any]] = []

            def go(**kw: Any) -> Any:
                before = (len(rec.calls), len(rec.locked_with))
                start = {
                    'existing_items': list(rec.existing),
                    'stored_ranks': enc(rec.ranks),
                    'loaded': enc({k: rec.loaded[k].inputs for k in sorted(rec.loaded)}),
                }
                out = t.run(**kw)
                runs.append(
                    {
                        **start,
                        'claims': enc(kw.get('claims', ())),
                        'results': enc(kw.get('results', ())),
                        'item_keys': list(kw['item_keys']),
                        'photo_scope': kw.get('photo_scope', False),
                        **_outcome(rec, out, *before),
                    }
                )

            make(rec, go)
            cases.append({'case': name, 'runs': runs})

    small = t.SMALL
    scenario(
        'steps_in_plan_order',
        (
            lambda _rec, go: go(
                claims=t._draft(),
                results=[ResultWrite('detections', [{'item_key': 1}])],
                item_keys=[2, 1],
            )
        ),
    )
    scenario(
        'opposite_key_orders',
        (lambda _rec, go: (go(item_keys=[2, 1]), go(item_keys=[1, 2, 2]))),
    )
    scenario('nothing_to_write', (lambda _rec, go: go(item_keys=[1])))
    scenario('every_item_of_the_photo_is_ranked', (lambda _rec, go: go(item_keys=[1])))
    scenario(
        'item_deleted_meanwhile',
        (lambda _rec, go: go(item_keys=[1, 2])),
        existing=(2,),
    )

    def vanished(rec: Any, go: Any) -> None:
        gone = t._loaded(1, small)
        rec.loaded[1] = t.LoadedItem(
            t.ItemInputs(item=gone.inputs.item, frame=1, detections=(), claims=()), {}
        )
        go(item_keys=[1])

    scenario('item_with_nothing_left', (vanished))

    def lost_import(rec: Any, go: Any) -> None:
        view = t.claim_builders.ItemView(f'{1:032x}', 7, 1, small, small)
        human = t.claim_builders.label(view, class_name='car', class_id_hint=1, op_id=t.OP)
        imported = t.ClaimDraft(
            t.ActorKind.IMPORT,
            f'import:{t.OP}',
            t.OP,
            t.ClaimKind.CLASS_SET,
            view.subject(),
            human[0].payload,
        )
        claims = tuple(
            t.commit(d, claim_id=n, at=t.T0) for n, d in enumerate([imported, human[0]], start=1)
        )
        rec.loaded[1] = t._loaded(1, small, claims=claims)
        go(item_keys=[1])

    scenario('lost_import_claim', (lost_import))

    def bulk(rec: Any, go: Any) -> None:
        keys, drafts = t._bulk(rec, 12, 4)
        go(claims=drafts, item_keys=list(reversed(keys)))

    scenario('plain_bulk_label', (bulk))
    scenario(
        'item_with_no_state_row',
        (lambda _rec, go: go(claims=t._draft(), item_keys=[1, 2])),
        ranks={1: 2},
    )
    view = t.claim_builders.ItemView(f'{1:032x}', 7, 1, small, small)
    for kind, make in {
        'exclude': lambda: t.claim_builders.exclude(view, reason='blurry', op_id=t.OP),
        'restore': lambda: t.claim_builders.restore(view, op_id=t.OP),
        'withdraw': lambda: [t.claim_builders.withdraw(5, view, op_id=t.OP)],
    }.items():
        scenario(
            f'rank_changing_claim_{kind}',
            (lambda _rec, go, make=make: go(claims=make(), item_keys=[1])),
            ranks={1: 2, 2: 1},
        )

    def scopes(_rec: Any, go: Any) -> None:
        go(results=[ResultWrite('detections', [{'item_key': 1}])], item_keys=[1])
        go(item_keys=[1], photo_scope=True)
        go(results=[ResultWrite('class_opinions', [{'item_key': 1}])], item_keys=[1])

    scenario('detection_or_photo_scope_requested', (scopes), ranks={1: 2, 2: 1})

    def named_vs_photo(rec: Any, go: Any) -> None:
        label = t.claim_builders.label(view, class_name='car', class_id_hint=1, op_id=t.OP)
        rec.loaded[1] = t._loaded(
            1, small, claims=tuple(t.commit(d, claim_id=n, at=t.T0) for n, d in enumerate(label, 1))
        )
        go(claims=label, item_keys=[1])
        go(claims=label, item_keys=[1], photo_scope=True)

    scenario('named_scope_equals_photo_scope', (named_vs_photo), ranks={1: 2, 2: 1})
    return cases


# ----- migration 0010 as SQL ---------------------------------------------------------------------


def migration_sql() -> str:
    """Revision 0010 rendered offline.

    ``src/db/migrations/env.py`` refuses ``alembic upgrade --sql`` ("offline (SQL script)
    migrations are not supported"), so the revision's own ``upgrade()`` runs against Alembic's
    offline ``MigrationContext`` (``as_sql=True``), the mode https://alembic.sqlalchemy.org/en/latest/offline.html
    describes, which is what the CLI does after env.py calls ``context.configure(as_sql=True)``.
    """
    import importlib

    module = importlib.import_module('src.db.migrations.versions.0010_storage_record')
    assert (module.down_revision, module.revision) == (FROM_REVISION, TO_REVISION)
    buffer = StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql',
        opts={'as_sql': True, 'output_buffer': buffer, 'transactional_ddl': True},
    )
    with Operations.context(context), context.begin_transaction():
        module.upgrade()
    # The offline renderer escapes every ``%`` for the driver's pyformat style; the revision writes
    # none doubled, so un-doubling restores the text PostgreSQL receives when the revision runs.
    sql = buffer.getvalue().replace('%%', '%')
    return f'-- alembic upgrade {FROM_REVISION}:{TO_REVISION} --sql (offline, postgresql)\n{sql.rstrip()}\n'


# ----- files --------------------------------------------------------------------------------------

SETTINGS_JSON = {
    'settings': {
        'primary_detector_name': SETTINGS.primary_detector_name,
        'precedence': list(SETTINGS.precedence),
        'human_detector_name': SETTINGS.human_detector_name,
        'human_detector_version': SETTINGS.human_detector_version,
        'confusables': enc(SETTINGS.confusables),
    },
    'registry': enc(REGISTRY),
}


def write_shards(
    directory: Path, stem: str, schema: str, records: list[dict[str, Any]], header: dict[str, Any]
) -> list[dict[str, Any]]:
    """``<stem>.json`` (or ``<stem>_NNN.json``): one object per file, one record per line."""
    lines = [dump_line(r) for r in records]
    shards: list[list[str]] = [[]]
    size = 0
    for line in lines:
        if size + len(line) > MAX_FILE_BYTES and shards[-1]:
            shards.append([])
            size = 0
        shards[-1].append(line)
        size += len(line) + 2
    written = []
    for n, shard in enumerate(shards):
        name = f'{stem}.json' if len(shards) == 1 else f'{stem}_{n:03d}.json'
        head = dump_line({'schema': schema, **header, 'part': n, 'parts': len(shards)})
        body = head[:-1] + ',"records":[\n' + ',\n'.join(shard) + '\n]}\n'
        (directory / name).write_text(body, encoding='utf-8')
        written.append({'file': name, 'records': len(shard)})
    return written


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def covering_subset(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Seeds, in order, until every claim kind and every act name has MIN_COVER occurrences (or all
    that exist). Counts are over the claims and acts of the chosen sequences."""
    available_kinds: Counter[str] = Counter()
    available_acts: Counter[str] = Counter()
    for r in records:
        available_kinds += claim_kinds_of(r)
        available_acts += Counter(s['act'][0] for s in r['steps'])
    need_kinds = {k: min(MIN_COVER, v) for k, v in available_kinds.items()}
    need_acts = {k: min(MIN_COVER, v) for k, v in available_acts.items()}
    chosen: list[dict[str, Any]] = []
    have_kinds: Counter[str] = Counter()
    have_acts: Counter[str] = Counter()
    for r in records:
        kinds, acts = claim_kinds_of(r), Counter(s['act'][0] for s in r['steps'])
        useful = any(have_kinds[k] < need for k, need in need_kinds.items() if kinds[k]) or any(
            have_acts[a] < need for a, need in need_acts.items() if acts[a]
        )
        if useful:
            chosen.append(r)
            have_kinds += kinds
            have_acts += acts
    return chosen


def export(out: Path, full_out: Path | None, *, commit: str) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    sequences = [sequence_record(seed) for seed in SEEDS]
    truth = [truth_record(n, c, a) for n, (c, a) in enumerate(truth_histories())]
    manifest: dict[str, Any] = {'files': {}, 'counts': {}}

    seq_schema = (
        'records[]: {seed: int, classifier: string|null, stopped: null|"refusal_mismatch", '
        'steps: [{act: [name, ...args], applied_act: [name, ...args] (the act as the fold was given it), '
        'refused: bool, inputs: ItemInputs, state: ItemState, boxes: [BoxState], conflicts: [Conflict]}]}'
    )
    full_bytes = sum(len(dump_line(r)) for r in sequences)
    subset = sequences if full_bytes <= MAX_FILE_BYTES * 3 else covering_subset(sequences)
    full = subset is sequences
    if full_out is not None:
        full_out.mkdir(parents=True, exist_ok=True)
        write_shards(
            full_out, 'sequences', seq_schema, sequences, {**SETTINGS_JSON, 'subset': False}
        )
    parts = write_shards(
        out, 'sequences', seq_schema, subset, {**SETTINGS_JSON, 'subset': not full}
    )
    manifest['counts']['sequences_full'] = len(sequences)
    manifest['counts']['sequences_committed'] = len(subset)
    manifest['counts']['steps_full'] = sum(len(r['steps']) for r in sequences)
    manifest['counts']['steps_committed'] = sum(len(r['steps']) for r in subset)
    manifest['counts']['claim_kinds_committed'] = dict(
        sorted(sum((claim_kinds_of(r) for r in subset), Counter()).items())
    )
    manifest['counts']['acts_committed'] = dict(
        sorted(Counter(s['act'][0] for r in subset for s in r['steps']).items())
    )
    manifest['sequence_files'] = parts

    truth_schema = (
        'records[]: {row: int, classifier: string|null, acts: [act] (the whole history), '
        'stopped: null|"refusal_mismatch" (the run ended early at the last step), '
        'step: sequence step after the last act + predicates: {p_*: bool, or [bool] per box}}'
    )
    truth_parts = write_shards(
        out, 'truth_table', truth_schema, truth, {**SETTINGS_JSON, 'predicates': list(PREDICATES)}
    )
    manifest['counts']['truth_table_rows'] = len(truth)
    manifest['truth_table_files'] = truth_parts

    matches = claim_match_cases()
    (out / 'claim_match.json').write_text(
        dump_line(
            {
                'schema': 'cases[]: {case, test, function: match_items|match_boxes|registry_resolve, '
                'inputs by function (see README.md), result}',
                'cases': matches,
            }
        )
        + '\n',
        encoding='utf-8',
    )
    manifest['counts']['claim_match_cases'] = Counter(c['function'] for c in matches)
    (out / 'result_tables.json').write_text(
        dump_line(
            {
                'schema': 'tables[]: {table, order, key, model, rank_changing, rank_neutral}',
                'tables': result_tables(),
            }
        )
        + '\n',
        encoding='utf-8',
    )
    applies = apply_cases()
    (out / 'apply_outcomes.json').write_text(
        dump_line(
            {
                'schema': 'cases[]: {case, runs[]: {existing_items, stored_ranks, loaded, claims, results, item_keys, photo_scope, outcome, calls, locked_with, state_ranks, deleted}}',
                'cases': applies,
            }
        )
        + '\n',
        encoding='utf-8',
    )
    manifest['counts']['apply_cases'] = len(applies)
    manifest['counts']['apply_runs'] = sum(len(c['runs']) for c in applies)
    (out / SQL_NAME).write_text(migration_sql(), encoding='utf-8')
    manifest['commit'] = commit
    manifest['complete'] = full
    manifest['counts'] = json.loads(dump_line(manifest['counts']))
    for path in sorted(out.iterdir()):
        if path.name not in ('manifest.json', 'README.md'):
            manifest['files'][path.name] = {'sha256': sha256(path), 'bytes': path.stat().st_size}
    (out / 'manifest.json').write_text(
        json.dumps(manifest, sort_keys=True, indent=1) + '\n', encoding='utf-8'
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out', type=Path, default=REPO_ROOT / 'contracts/json/fold_oracle')
    parser.add_argument('--full-out', type=Path, default=None)
    parser.add_argument('--commit', default='unknown', help='recorded in manifest.json')
    args = parser.parse_args()
    with bind_project(DEFAULT_RECORD):
        manifest = export(args.out, args.full_out, commit=args.commit)
    print(json.dumps(manifest['counts'], sort_keys=True, indent=1, default=dict))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
