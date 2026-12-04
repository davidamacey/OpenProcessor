"""What the print kit's rows leave behind, and refuse to run over: the person rule of the eligibility row, the
cases whose file is older than their document, and the rules of an earlier run (lane c12-kit12)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import _print_eval_rows_eligibility as rows_eligibility
from tests.scripts.prints_eval_fakes import _kit, needs_font


if TYPE_CHECKING:
    from pathlib import Path


# ------------------------------------------------------------------ the eligibility row cleans up after itself


@needs_font
def test_the_eligibility_row_leaves_neither_its_rule_nor_its_case(tmp_path: Path) -> None:
    k, api = _kit(tmp_path)
    rows_eligibility.row_eligibility(k)
    assert api.rules == {}
    assert [c.row for c in k.cases.all()] == []


@needs_font
def test_the_eligibility_row_removes_its_rule_when_a_step_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    k, api = _kit(tmp_path)
    post = api.post

    def failing(path: str, body: dict[str, Any]) -> Any:
        if path.endswith('/relayout'):
            raise RuntimeError('the relayout route is down')
        return post(path, body)

    monkeypatch.setattr(api, 'post', failing)
    with pytest.raises(RuntimeError):
        rows_eligibility.row_eligibility(k)
    assert api.rules == {}
    assert [c.row for c in k.cases.all()] == []
