"""Every keyset-paged list is paged by ``cursor`` and answers ``next_cursor``, an opaque token."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.services.curation.assist_loop import views as loop_views
from src.services.curation.label_ops import views as label_views
from src.services.curation.list_cursor import CursorError, encode_cursor


CONTRACTS = Path(__file__).resolve().parents[2] / 'contracts' / 'openapi'
OP_ID = '0b9c1d2e-3f40-4a51-8b62-73849a5b6c7d'


def test_no_get_route_pages_by_after_and_no_page_answers_next_after() -> None:
    spec = json.loads((CONTRACTS / 'curation.json').read_text())
    named = [
        path
        for path, ops in spec['paths'].items()
        for op in ops.values()
        if isinstance(op, dict) and any(p['name'] == 'after' for p in op.get('parameters', []))
    ]
    assert named == []
    for name in ('curation.json', 'library_models.json'):
        assert 'next_after' not in (CONTRACTS / name).read_text()


def test_a_label_op_cursor_round_trips_and_a_raw_id_is_refused() -> None:
    token = label_views._token(OP_ID)
    assert label_views._after(token) == OP_ID
    assert label_views._after(None) is None
    with pytest.raises(CursorError):
        label_views._after(OP_ID)
    with pytest.raises(CursorError):
        label_views._after(encode_cursor(label_views.CURSOR_SORT, ['not an op id']))


def test_a_node_cursor_is_not_a_member_cursor() -> None:
    token = loop_views._token(loop_views.NODES_SORT, 'r1.0')
    assert loop_views._node_after(token) == loop_views._order('r1.0')
    with pytest.raises(CursorError):
        loop_views._member_after(token)
    with pytest.raises(CursorError):
        loop_views._node_after(encode_cursor(loop_views.NODES_SORT, ['x.y']))
