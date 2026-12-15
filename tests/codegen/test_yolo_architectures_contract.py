"""yolo_architectures_contract.py: the served-family list the Rust engine reads is rendered, never typed."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import yolo_architectures_contract as gen

from src.domain.model_families import SERVED_ARCHITECTURES


if TYPE_CHECKING:
    from pathlib import Path


def test_the_committed_file_is_what_the_generator_renders() -> None:
    assert gen.OUT.read_text(encoding='utf-8') == gen.render()
    assert gen.main(['--check']) == 0


def test_the_file_lists_the_source_constant_in_order() -> None:
    document = json.loads(gen.OUT.read_text(encoding='utf-8'))
    assert document['architectures'] == list(SERVED_ARCHITECTURES)
    assert document['source'] == 'src/domain/model_families.py'


def test_a_stale_file_fails_the_check(tmp_path: Path) -> None:
    stale = tmp_path / 'yolo_architectures.json'
    stale.write_text(gen.render().replace('"yolo26"', '"yolo99"'), encoding='utf-8')
    assert gen.main(['--check', '--out', str(stale)]) == 1


def test_a_missing_file_fails_the_check(tmp_path: Path) -> None:
    assert gen.main(['--check', '--out', str(tmp_path / 'absent.json')]) == 1
