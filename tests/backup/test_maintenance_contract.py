"""``contracts/json/maintenance_file.json`` is what the Rust front embeds: it must say what the domain says."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from src.domain import maintenance as domain


ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / 'contracts' / 'json' / 'maintenance_file.json'
GENERATOR = ROOT / 'scripts' / 'codegen' / 'maintenance_contract.py'


def _generator() -> Any:
    sys.path.insert(0, str(GENERATOR.parent))
    try:
        spec = importlib.util.spec_from_file_location('maintenance_contract_under_test', GENERATOR)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def _committed() -> dict[str, Any]:
    document: dict[str, Any] = json.loads(CONTRACT.read_text(encoding='utf-8'))
    return document


def test_the_committed_file_is_what_the_domain_module_renders() -> None:
    assert CONTRACT.read_text(encoding='utf-8') == _generator().render()


def test_the_allow_lists_are_the_domains() -> None:
    document = _committed()
    assert document['read_only']['allowed_methods'] == list(domain.READ_METHODS)
    assert document['offline']['allowed'] == [
        {'path': a.path, 'methods': list(a.methods), 'below': a.below}
        for a in domain.OFFLINE_ALLOWED
    ]


def test_the_refusal_and_the_unreadable_state_carry_the_words_so_rust_holds_none() -> None:
    document = _committed()
    assert document['refusal'] == {'status': 503, 'error': 'maintenance', 'retry_after_s': 5}
    assert document['unreadable'] == domain.unreadable_state().model_dump(mode='json')
    assert document['unreadable']['level'] == 'offline'
    assert document['unreadable']['message']


def test_the_file_schema_names_the_state_and_the_journal() -> None:
    schema = _committed()['schema']
    assert set(schema['properties']) == {'state', 'journal'}
    assert schema['additionalProperties'] is False
    assert set(schema['$defs']['RestoreJournal']['properties']) == {
        'run_id',
        'target_id',
        'stamp',
        'step',
        'restore_db',
        'before_db',
        'updated_at',
        'error',
        'paused_jobs',
    }
