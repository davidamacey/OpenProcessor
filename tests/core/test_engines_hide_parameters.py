"""Every database engine hides statement parameters (privacy of plate text, sink S7/S8).

SQLAlchemy ``create_engine(hide_parameters=True)``: "SQL statement parameters will not be displayed in
INFO logging nor will they be formatted into the string representation of StatementError objects"
(https://docs.sqlalchemy.org/en/21/core/engines.html#sqlalchemy.create_engine.params.hide_parameters).
Without it a failed write of a reading puts the reading into the job's error and the log's traceback.
No server is needed: an engine is lazy and nothing here connects.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import StatementError

from src.db import engine as db_engine


ROOT = Path(__file__).resolve().parents[2]
BUILDERS = {'create_engine', 'create_async_engine'}


def _name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    return func.attr if isinstance(func, ast.Attribute) else None


def _sources_naming_a_builder() -> list[tuple[Path, str]]:
    """The files that spell a builder's name: parsing is the cost of this scan at collection, and a call of
    ``create_engine`` cannot exist in a file whose text lacks the name."""
    found = []
    for folder in ('src', 'scripts'):
        for path in sorted((ROOT / folder).rglob('*.py')):
            text = path.read_text(encoding='utf-8')
            if any(name in text for name in BUILDERS):
                found.append((path, text))
    return found


def _builder_calls() -> list[tuple[str, int, ast.Call]]:
    return [
        (str(path.relative_to(ROOT)), node.lineno, node)
        for path, text in _sources_naming_a_builder()
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.Call) and _name(node.func) in BUILDERS
    ]


def _hides(call: ast.Call) -> bool:
    for keyword in call.keywords:
        if keyword.arg == 'hide_parameters':
            return not (isinstance(keyword.value, ast.Constant) and keyword.value.value is False)
        if (
            keyword.arg is None
            and isinstance(keyword.value, ast.Call)
            and _name(keyword.value.func) == '_pool_options'
        ):
            return True
    return False


def test_the_scan_finds_the_engine_factories() -> None:
    assert len(_builder_calls()) >= 9


@pytest.mark.parametrize(('path', 'line', 'call'), _builder_calls())
def test_every_engine_is_built_with_hidden_parameters(path: str, line: int, call: ast.Call) -> None:
    assert _hides(call), f'{path}:{line} builds an engine that shows statement parameters'


def test_the_shared_options_hide_the_parameters() -> None:
    assert db_engine.HIDE_PARAMETERS is True
    assert db_engine._pool_options(1)['hide_parameters'] is True


def test_a_statement_error_of_a_hiding_engine_holds_no_parameter() -> None:
    marker = 'AB12CDE-secret'
    shown = create_engine('sqlite://')
    hidden = create_engine('sqlite://', hide_parameters=True)
    texts = {}
    for name, engine in (('shown', shown), ('hidden', hidden)):
        with engine.connect() as conn:
            with pytest.raises(StatementError) as caught:
                conn.exec_driver_sql('SELECT * FROM nowhere WHERE x = ?', (marker,))
            texts[name] = str(caught.value)
    assert marker in texts['shown']
    assert marker not in texts['hidden']
