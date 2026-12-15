"""The item filter model lives in the domain layer, so the database layer can import it."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import typing

import pytest
from pydantic import ValidationError

from src.domain.item_filter import ItemFilter
from src.domain.region_text import TextMatch


def test_domain_import_loads_no_service_module() -> None:
    root = pathlib.Path(__file__).resolve().parents[2]
    code = (
        'import sys\n'
        'sys.path.insert(0, sys.argv[1])\n'
        'import src.domain.item_filter\n'
        'print("\\n".join(m for m in sys.modules if m.startswith("src.services")))\n'
    )
    done = subprocess.run(
        [sys.executable, '-I', '-c', code, str(root)],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert done.stdout.strip() == ''


def test_empty_filter_and_constrained_filter() -> None:
    assert ItemFilter().is_empty() is True
    assert ItemFilter(class_names=['a']).is_empty() is False


def test_text_match_values() -> None:
    assert typing.get_args(TextMatch) == ('exact', 'fuzzy', 'fragment')


def test_filter_forbids_extra_fields() -> None:
    extra: dict[str, typing.Any] = {'extra_field': 1}
    with pytest.raises(ValidationError):
        ItemFilter(**extra)
