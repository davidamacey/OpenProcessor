"""The 0.8.0 upgrade converts a 0.7.0 uploaded or promoted detector again, in the folder it is in.

``export/convert_legacy.py``: the real converter on a tiny synthetic model. The version folder keeps its
number and its old engine file; ``config.pbtxt`` and ``labels.txt`` are not rewritten; a model that cannot be
converted is named with what to do and left as it was. The database lookup of a promoted model is in
``tests/db/test_promoted_source.py`` (pending the wave run).
"""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from yolo_tiny import save, synthetic


if TYPE_CHECKING:
    from collections.abc import Callable

EXPORT_DIR = Path(__file__).resolve().parents[2] / 'export'
if str(EXPORT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPORT_DIR))

legacy = importlib.import_module('convert_legacy')


@pytest.fixture(scope='module')
def tiny_pt(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save(synthetic('yolo26n.yaml'), tmp_path_factory.mktemp('tiny') / 'tiny.pt')


def _old_model(
    models: Path, name: str = 'car', *, versions: int = 1, labels: str = '0\n1\n'
) -> Path:
    """What 0.7.0 left: ``config.pbtxt``, ``labels.txt`` and, per version, only a ``model.plan``."""
    model_dir = models / name
    for number in range(1, versions + 1):
        (model_dir / str(number)).mkdir(parents=True)
        (model_dir / str(number) / 'model.plan').write_bytes(b'engine-0.7.0')
    (model_dir / 'config.pbtxt').write_text('name: "car"\n')
    (model_dir / 'labels.txt').write_text(labels)
    return model_dir


def _no_promotion(_name: str) -> object:
    async def none() -> None:
        return None

    return none()


def _convert(
    models: Path,
    names: list[str],
    *,
    uploaded: Callable[[str], Path | None] = lambda _n: None,
    promoted: Callable[[str], object] = _no_promotion,
) -> dict[str, tuple[str, str]]:
    return asyncio.run(legacy.convert_all(models, names, uploaded=uploaded, promoted=promoted))


def test_an_uploaded_model_is_converted_in_its_own_version_and_nothing_else_changes(
    tiny_pt: Path, tmp_path: Path
) -> None:
    models = tmp_path / 'models'
    model_dir = _old_model(models, versions=2)
    stored = tmp_path / 'car.pt'
    stored.write_bytes(tiny_pt.read_bytes())

    done = _convert(models, ['car'], uploaded=lambda _n: stored)

    assert done == {'car': ('converted', '2')}
    served = model_dir / '2'
    assert json.loads((served / 'model.json').read_text())['verification']['passed'] is True
    assert (served / 'model.safetensors').is_file()
    assert (served / 'model.plan').read_bytes() == b'engine-0.7.0'
    assert not (model_dir / '1' / 'model.json').exists()
    assert (model_dir / 'config.pbtxt').read_text() == 'name: "car"\n'
    assert (model_dir / 'labels.txt').read_text() == '0\n1\n'
    assert stored.read_bytes() == tiny_pt.read_bytes()


def test_a_promoted_model_is_converted_from_the_checkpoint_of_its_run(
    tiny_pt: Path, tmp_path: Path
) -> None:
    models = tmp_path / 'models'
    model_dir = _old_model(models)
    asked: list[str] = []

    async def checkpoint(name: str) -> Path:
        asked.append(name)
        return tiny_pt

    done = _convert(models, ['car'], promoted=checkpoint)

    assert done == {'car': ('converted', '1')}
    assert asked == ['car']
    assert (model_dir / '1' / 'model.json').is_file()


def test_a_model_with_no_source_is_named_with_the_two_ways_to_fix_it_and_left_as_it_was(
    tmp_path: Path,
) -> None:
    models = tmp_path / 'models'
    model_dir = _old_model(models)

    status, why = _convert(models, ['car'])['car']

    assert status == 'skipped'
    assert 'POST /models/upload' in why
    assert '"overwrite": true' in why
    assert [p.name for p in (model_dir / '1').iterdir()] == ['model.plan']


def test_weights_with_another_class_count_than_labels_txt_are_refused_and_left_as_they_were(
    tiny_pt: Path, tmp_path: Path
) -> None:
    models = tmp_path / 'models'
    model_dir = _old_model(models, labels='car\nbus\ntruck\n')

    status, why = _convert(models, ['car'], uploaded=lambda _n: tiny_pt)['car']

    assert status == 'failed'
    assert '2 classes but labels.txt has 3' in why
    assert [p.name for p in (model_dir / '1').iterdir()] == ['model.plan']


def test_a_checkpoint_the_converter_refuses_leaves_the_folder_as_it_was(tmp_path: Path) -> None:
    models = tmp_path / 'models'
    model_dir = _old_model(models)
    junk = tmp_path / 'car.onnx'
    junk.write_bytes(b'not an onnx graph' * 100)

    status, why = _convert(models, ['car'], uploaded=lambda _n: junk)['car']

    assert status == 'failed'
    assert 'refused' in why
    assert [p.name for p in (model_dir / '1').iterdir()] == ['model.plan']


def test_a_model_that_is_already_converted_is_not_converted_again(
    tiny_pt: Path, tmp_path: Path
) -> None:
    models = tmp_path / 'models'
    _old_model(models)
    assert _convert(models, ['car'], uploaded=lambda _n: tiny_pt)['car'][0] == 'converted'
    before = (models / 'car' / '1' / 'model.safetensors').read_bytes()

    def never(_name: str) -> Path:
        raise AssertionError('converted a model that is already converted')

    assert _convert(models, ['car'], uploaded=never) == {'car': ('converted', '1')}
    assert (models / 'car' / '1' / 'model.safetensors').read_bytes() == before


def test_a_name_that_leaves_the_model_repository_or_has_no_folder_is_refused(
    tmp_path: Path,
) -> None:
    models = tmp_path / 'models'
    models.mkdir()
    done = _convert(models, ['../etc', 'ghost'])
    assert done['../etc'] == ('failed', 'not a model name')
    assert done['ghost'][0] == 'failed'


def test_an_unreadable_database_fails_the_promoted_model_with_the_reason(
    tmp_path: Path,
) -> None:
    from sqlalchemy.exc import OperationalError

    models = tmp_path / 'models'
    _old_model(models)

    async def down(_name: str) -> Path:
        raise OperationalError('select 1', {}, OSError('connection refused'))

    status, why = _convert(models, ['car'], promoted=down)['car']
    assert status == 'failed'
    assert 'database could not be read' in why


def test_a_promotion_whose_run_lost_its_checkpoint_fails_naming_the_run_and_the_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.training import model_registry

    async def promotion(_name: str) -> model_registry.PromotedSource:
        return model_registry.PromotedSource(1, str(tmp_path / 'gone' / 'best.pt'), 'cars', 'run-7')

    monkeypatch.setattr(model_registry, 'promoted_source', promotion)
    models = tmp_path / 'models'
    _old_model(models)

    status, why = _convert(models, ['car'], promoted=legacy.promoted_checkpoint)['car']

    assert status == 'failed'
    assert 'run-7' in why
    assert '"overwrite": true' in why
    assert [p.name for p in (models / 'car' / '1').iterdir()] == ['model.plan']


def test_a_name_nobody_promoted_has_no_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.training import model_registry

    async def nobody(_name: str) -> None:
        return None

    monkeypatch.setattr(model_registry, 'promoted_source', nobody)
    models = tmp_path / 'models'
    _old_model(models)

    status, _why = _convert(models, ['car'], promoted=legacy.promoted_checkpoint)['car']

    assert status == 'skipped'
