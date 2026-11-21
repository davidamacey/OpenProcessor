"""The fold against its recorded cases (``contracts/json/fold_oracle/``).

Every step of every recorded act sequence and every truth-table row carries the complete inputs of the
fold and the state, boxes and conflicts the Python fold produced for them. The fold must still return
exactly that. A field the state gets later is not in the recorded dict and is not compared.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from src.domain.claim_kinds import GEOMETRY_KINDS, PINNING_KINDS
from src.domain.claim_layers import split_claims
from src.domain.fold import fold_item
from src.domain.fold_state import FoldSettings
from src.domain.results import RegistryClass, RegistrySnapshot
from tests.domain.fold_recorded import decode_inputs, enc, fold_predicates


ORACLE = Path(__file__).resolve().parents[2] / 'contracts' / 'json' / 'fold_oracle'


def _load(name: str) -> dict[str, Any]:
    return json.loads((ORACLE / name).read_text(encoding='utf-8'))


def _records(files: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    assert [e['file'] for e in files] == sorted(e['file'] for e in files)
    first = _load(files[0]['file'])
    records: list[dict[str, Any]] = []
    for entry in files:
        part = _load(entry['file'])
        assert len(part['records']) == entry['records'], entry['file']
        records += part['records']
    return first, records


def _fold(header: dict[str, Any], step: dict[str, Any]) -> Any:
    s = header['settings']
    settings = FoldSettings(
        s['primary_detector_name'],
        tuple(s['precedence']),
        s['human_detector_name'],
        s['human_detector_version'],
        tuple(tuple(p) for p in s['confusables']),
    )
    registry = RegistrySnapshot(tuple(RegistryClass(**c) for c in header['registry']['classes']))
    inputs = decode_inputs(step['inputs'])
    folded = fold_item(inputs, registry, settings)
    assert folded is not None
    return inputs, folded


def _differences(recorded: Any, got: Any, path: str) -> list[str]:
    """Where ``got`` differs from ``recorded``, over the keys ``recorded`` holds."""
    if isinstance(recorded, dict):
        if not isinstance(got, dict):
            return [f'{path}: not an object']
        out: list[str] = []
        for key, value in recorded.items():
            if key not in got:
                out.append(f'{path}.{key}: the field is gone')
            else:
                out += _differences(value, got[key], f'{path}.{key}')
        return out
    if isinstance(recorded, list):
        if not isinstance(got, list) or len(got) != len(recorded):
            return [f'{path}: {recorded!r} != {got!r}']
        return [
            d
            for i, (r, g) in enumerate(zip(recorded, got, strict=True))
            for d in _differences(r, g, f'{path}[{i}]')
        ]
    return [] if recorded == got else [f'{path}: recorded {recorded!r}, got {got!r}']


def _label_style_surplus(inputs: Any) -> int:
    """What the recorded ``geometry_revision`` counts that the rule of chapter 2 (GEOREV) does not: each
    pinning claim that is not a draw or a move, and each of those a withdraw names. The files are frozen
    (README), so the one field whose definition changed is corrected here, from the recorded inputs, not
    re-recorded: every other field is still compared as recorded."""
    split = split_claims(inputs.claims)
    surplus = [
        c
        for c in (*split.live, *split.withdrawn)
        if c.kind in PINNING_KINDS and c.kind not in GEOMETRY_KINDS
    ]
    return len(surplus) + sum(1 for c in surplus if c.claim_id in split.withdraw_of)


def _refold_differences(header: dict[str, Any], step: dict[str, Any]) -> list[str]:
    inputs, folded = _fold(header, step)
    recorded = {
        **step['state'],
        'geometry_revision': step['state']['geometry_revision'] - _label_style_surplus(inputs),
    }
    out = _differences(recorded, enc(folded.state), 'state')
    out += _differences(step['boxes'], enc(folded.boxes), 'boxes')
    if step['conflicts'] != enc(folded.conflicts):
        out.append(f'conflicts: recorded {step["conflicts"]!r}, got {enc(folded.conflicts)!r}')
    if 'predicates' in step:
        got = enc(fold_predicates(folded, inputs.claims))
        assert set(step['predicates']) == set(got)
        out += _differences(step['predicates'], got, 'predicates')
    return out


def test_the_files_are_the_ones_the_manifest_hashes() -> None:
    manifest = _load('manifest.json')
    on_disk = {p.name for p in ORACLE.iterdir()} - {'manifest.json', 'README.md'}
    assert on_disk == set(manifest['files'])
    for name, entry in manifest['files'].items():
        data = (ORACLE / name).read_bytes()
        assert len(data) == entry['bytes'], name
        assert hashlib.sha256(data).hexdigest() == entry['sha256'], name


def test_every_recorded_sequence_step_folds_to_its_recorded_answer() -> None:
    manifest = _load('manifest.json')
    header, records = _records(manifest['sequence_files'])
    assert len(records) == manifest['counts']['sequences_committed']
    steps = 0
    wrong: list[str] = []
    for record in records:
        for n, step in enumerate(record['steps']):
            steps += 1
            wrong += [
                f'seed {record["seed"]} step {n} {d}' for d in _refold_differences(header, step)
            ]
    assert wrong[:5] == []
    assert steps == manifest['counts']['steps_committed'] == 3087


def test_every_truth_table_row_folds_to_its_recorded_answer_and_predicates() -> None:
    manifest = _load('manifest.json')
    header, rows = _records(manifest['truth_table_files'])
    assert len(rows) == manifest['counts']['truth_table_rows'] == 7230
    wrong: list[str] = []
    for n, row in enumerate(rows):
        assert row['row'] == n
        assert set(row['step']['predicates']) == set(header['predicates'])
        wrong += [f'row {n} {d}' for d in _refold_differences(header, row['step'])]
    assert wrong[:5] == []


def test_a_field_missing_from_the_fold_or_a_changed_value_is_found() -> None:
    assert _differences({'a': 1}, {'a': 1, 'b': 2}, 'x') == []
    assert _differences({'a': 1}, {'a': 2}, 'x') == ['x.a: recorded 1, got 2']
    assert _differences({'a': 1}, {}, 'x') == ['x.a: the field is gone']
    assert _differences([{'a': 1}], [], 'x') != []


@pytest.mark.parametrize('name', ['0010_storage_record.sql'])
def test_the_recorded_migration_sql_is_the_offline_rendering(name: str) -> None:
    sql = (ORACLE / name).read_text(encoding='utf-8')
    assert sql.startswith('-- alembic upgrade 0009_ingest_retry_at:0010_storage_record --sql')
    assert sql.count('CREATE TABLE') == 35
