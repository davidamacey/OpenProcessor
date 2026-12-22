"""The live harness reads PostgreSQL through ``_compose.psql``: its count helpers, with a fake psql."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.live import _ingest_support as support, test_live_derived_files as derived


class _FakePsql:
    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.statements: list[str] = []

    def __call__(self, sql: str) -> str:
        self.statements.append(sql)
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


def test_count_rows_builds_one_statement_with_the_slug_as_a_literal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakePsql('412')
    monkeypatch.setattr(support, 'psql', fake)
    assert support.count_rows('default', 'items') == 412
    assert fake.statements == [
        "SELECT count(*) FROM items WHERE project_id = (SELECT id FROM projects WHERE slug = 'default')"
    ]


def test_a_quote_in_the_slug_cannot_end_the_literal() -> None:
    sql = support.count_statement("x' OR '1'='1", 'items')
    assert "slug = 'x'' OR ''1''=''1')" in sql


@pytest.mark.parametrize('table', ['items; DROP TABLE x', 'Items', '', 'a b'])
def test_a_table_name_that_is_not_an_identifier_is_refused(table: str) -> None:
    with pytest.raises(ValueError, match='not a table name'):
        support.count_statement('default', table)


def test_wait_for_rows_returns_the_count_once_it_is_high_enough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakePsql('0', '120', '401')
    monkeypatch.setattr(support, 'psql', fake)
    assert support.wait_for_rows('default', 'items', 400, 5.0, interval_s=0.001) == 401
    assert len(fake.statements) == 3


def test_wait_for_rows_times_out_with_the_table_and_the_last_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(support, 'psql', _FakePsql('7'))
    with pytest.raises(AssertionError) as caught:
        support.wait_for_rows('default', 'items', 400, 0.05, interval_s=0.01)
    message = str(caught.value)
    assert 'items' in message
    assert 'holds 7 rows' in message
    assert 'at least 400' in message


def test_a_file_removed_while_the_store_is_listed_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(derived, 'STORE', tmp_path)
    monkeypatch.setattr(derived, 'overlays_named', lambda: False)
    monkeypatch.setattr(derived, 'project_prefix', lambda slug: f'projects/{slug}/')
    files = derived._ProjectFiles('p')
    folder = tmp_path / files.prefix
    folder.mkdir(parents=True)
    (folder / 'kept.jpg').write_bytes(b'k')
    gone = folder / 'gone.jpg'
    gone.write_bytes(b'g')
    real = Path.stat

    def vanishing(self: Path, **kwargs: Any) -> object:
        result = real(self, **kwargs)
        if self == gone:
            gone.unlink()  # the next stat of it finds nothing
        return result

    monkeypatch.setattr(Path, 'stat', vanishing)
    assert list(files.files()) == ['kept.jpg']
