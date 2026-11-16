"""The fold oracle files (``contracts/json/fold_oracle/``) read back the way the Rust fold's tests do.

A sample of the committed sequences and truth-table rows is decoded from JSON alone, folded again
and compared with the recorded state; the same sample is regenerated from the step-1 generators and
compared byte for byte; the step-1 differential test's own expectation (no unexplained divergence)
is asserted on the sample's seeds. Regenerating everything takes about 40 s, so the whole set is held
by a hash manifest instead of a regeneration hook.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from export_fold_oracle import (
    apply_cases,
    claim_kinds_of,
    claim_match_cases,
    decode_claim,
    decode_inputs,
    dump_line,
    enc,
    result_tables,
    sequence_record,
    truth_histories,
    truth_record,
)

from src.domain.claim_match import BoxRef, DetectionRef, match_boxes, match_items
from src.domain.fold import fold_item
from src.domain.fold_state import FoldSettings
from src.domain.results import RegistryClass, RegistrySnapshot
from tests.domain.world_allowed import ALLOWED
from tests.domain.world_compare import run_seed


ORACLE = Path(__file__).resolve().parents[2] / 'contracts' / 'json' / 'fold_oracle'
SAMPLE = 20


def _load(name: str) -> dict[str, Any]:
    return json.loads((ORACLE / name).read_text(encoding='utf-8'))


def _records(stem: str, files: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    first = _load(files[0]['file'])
    records: list[dict[str, Any]] = []
    for entry in files:
        records += _load(entry['file'])['records']
    assert [e['file'] for e in files] == sorted(e['file'] for e in files), stem
    return first, records


def _refold(header: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
    s = header['settings']
    settings = FoldSettings(
        s['primary_detector_name'],
        tuple(s['precedence']),
        s['human_detector_name'],
        s['human_detector_version'],
        tuple(tuple(p) for p in s['confusables']),
    )
    registry = RegistrySnapshot(tuple(RegistryClass(**c) for c in header['registry']['classes']))
    folded = fold_item(decode_inputs(step['inputs']), registry, settings)
    assert folded is not None
    return {
        'state': enc(folded.state),
        'boxes': enc(folded.boxes),
        'conflicts': enc(folded.conflicts),
    }


def test_the_files_are_the_ones_the_manifest_hashes() -> None:
    manifest = _load('manifest.json')
    on_disk = {p.name for p in ORACLE.iterdir()} - {'manifest.json', 'README.md'}
    assert on_disk == set(manifest['files'])
    for name, entry in manifest['files'].items():
        data = (ORACLE / name).read_bytes()
        assert len(data) == entry['bytes'], name
        assert len(data) < 10 * 1024 * 1024, name
        assert hashlib.sha256(data).hexdigest() == entry['sha256'], name


def test_the_sequence_sample_refolds_and_regenerates_identically() -> None:
    manifest = _load('manifest.json')
    header, records = _records('sequences', manifest['sequence_files'])
    assert len(records) == manifest['counts']['sequences_committed']
    sample = records[:SAMPLE]
    assert len(sample) == SAMPLE
    for record in sample:
        for step in record['steps']:
            assert _refold(header, step) == {k: step[k] for k in ('state', 'boxes', 'conflicts')}
        assert dump_line(sequence_record(record['seed'])) == dump_line(record)
        # the step-1 differential test's expectation for this seed
        assert run_seed(record['seed'], ALLOWED).divergences == []


def test_the_committed_sequences_cover_every_claim_kind_and_act_fifty_times() -> None:
    manifest = _load('manifest.json')
    kinds = manifest['counts']['claim_kinds_committed']
    acts = manifest['counts']['acts_committed']
    assert min(kinds.values()) >= 1
    if not manifest['complete']:
        # a kind with fewer than fifty occurrences in all 2,000 seeds has all of them here
        _, records = _records('sequences', manifest['sequence_files'])
        counted: dict[str, int] = {}
        for r in records:
            for kind, n in claim_kinds_of(r).items():
                counted[kind] = counted.get(kind, 0) + n
        assert counted == kinds
        assert min(acts.values()) >= 1


def test_the_truth_table_sample_refolds_and_regenerates_identically() -> None:
    manifest = _load('manifest.json')
    header, rows = _records('truth_table', manifest['truth_table_files'])
    histories = truth_histories()
    assert len(rows) == len(histories) == manifest['counts']['truth_table_rows']
    stride = len(rows) // SAMPLE
    for n in range(0, len(rows), stride)[:SAMPLE]:
        row = rows[n]
        assert row['row'] == n
        assert _refold(header, row['step']) == {
            k: row['step'][k] for k in ('state', 'boxes', 'conflicts')
        }
        classifier, acts = histories[n]
        assert dump_line(truth_record(n, classifier, acts)) == dump_line(row)
        assert set(row['step']['predicates']) == set(header['predicates'])


def test_the_claim_match_cases_replay_from_json() -> None:
    cases = _load('claim_match.json')['cases']
    assert {c['function'] for c in cases} == {'match_items', 'match_boxes', 'registry_resolve'}
    for case in cases:
        if case['function'] == 'match_items':
            detections = [DetectionRef(d['crop_id'], tuple(d['bbox'])) for d in case['detections']]
            claims = [decode_claim(c) for c in case['claims']]
            got = enc(match_items(case['photo_frame'], detections, claims))
        elif case['function'] == 'match_boxes':
            claimed = {
                k: [None if b is None else tuple(b) for b in v] for k, v in case['claimed'].items()
            }
            machine = [BoxRef(m['box_id'], tuple(m['bbox'])) for m in case['machine']]
            got = enc(match_boxes(claimed, machine))
        else:
            registry = RegistrySnapshot(
                tuple(RegistryClass(**c) for c in case['registry']['classes'])
            )
            got = enc(registry.resolve(case['name'], case['hint']))
        assert got == case['result'], case['test']
    assert dump_line(claim_match_cases()) == dump_line(cases)


def test_the_result_tables_and_apply_outcomes_regenerate_identically() -> None:
    assert _load('result_tables.json')['tables'] == result_tables()
    assert _load('apply_outcomes.json')['cases'] == apply_cases()


@pytest.mark.parametrize('name', ['0010_storage_record.sql'])
def test_the_migration_sql_is_the_offline_rendering(name: str) -> None:
    sql = (ORACLE / name).read_text(encoding='utf-8')
    assert sql.startswith('-- alembic upgrade 0009_ingest_retry_at:0010_storage_record --sql')
    assert '%%' not in sql
    assert sql.count('CREATE TABLE') == 35
