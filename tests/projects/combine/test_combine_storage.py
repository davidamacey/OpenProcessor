"""Where a combined photo's bytes go: the three key kinds, the counters, the refusals, and the
hard-link-or-copy of a dataset-import file (no database, no front: a fake answers ``keep``)."""

from __future__ import annotations

import dataclasses
import os
from typing import TYPE_CHECKING, Any

import pytest

from src.clients.photo_path import KeptFile
from src.clients.photo_path_errors import PhotoPathError
from src.config.curation_accessors import base_curation_config
from src.config.project_context import ProjectHasNoKeyError
from src.config.projects import ProjectRecord, new_project_record
from src.services.projects.combine import storage
from src.services.projects.combine.storage import KeyPlan, link_or_copy, place_files, target_key


if TYPE_CHECKING:
    from pathlib import Path

SHA = 'ab' * 32
KEPT = f'store/projects/7/originals/ab/{SHA}'


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import src.config.curation_accessors as accessors

    monkeypatch.setenv('OP_STATE_DIR', str(tmp_path / 'state'))
    monkeypatch.setattr(accessors, '_default_curation_config', None)
    return tmp_path / 'state'


def _record(slug: str, lock_key: int | None) -> ProjectRecord:
    record = new_project_record(slug, base_curation_config())
    return dataclasses.replace(record, lock_key=lock_key)


def _upload(record: ProjectRecord, *rest: str, data: bytes = b'jpeg') -> Path:
    path = record.resources.upload_root.joinpath(*rest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class FakeFront:
    def __init__(self, answers: list[KeptFile | PhotoPathError]) -> None:
        self.answers = answers
        self.calls: list[tuple[int, list[str]]] = []

    async def keep(self, project_key: int, keys: list[str]) -> list[KeptFile | PhotoPathError]:
        self.calls.append((project_key, list(keys)))
        return self.answers


def test_a_kept_original_is_kept_into_the_target(state: Path) -> None:
    plan = target_key(KEPT, source=_record('src', 7), target=_record('tgt', 9))
    assert plan == KeyPlan('kept', KEPT, None)


def test_a_dataset_import_file_lands_under_combined_not_under_datasets(state: Path) -> None:
    source, target = _record('src', 7), _record('tgt', 9)
    key = 'source/project_state/src/uploads/datasets/0123456789abcdef/img.jpg'
    plan = target_key(key, source=source, target=target)
    assert plan.kind == 'copied'
    assert plan.path == state / 'projects/src/uploads/datasets/0123456789abcdef/img.jpg'
    assert plan.dest == (
        state / 'projects/tgt/uploads/combined/src/datasets/0123456789abcdef/img.jpg'
    )
    assert plan.target_key == (
        'source/project_state/tgt/uploads/combined/src/datasets/0123456789abcdef/img.jpg'
    )


@pytest.mark.parametrize(
    'key',
    [
        'source/archive/a/b.jpg',  # a deployment root
        'source/project_state/third/uploads/datasets/x/img.jpg',  # another project's folder
        'source/project_state/src/exports/x.jpg',  # not the source's uploads
    ],
)
def test_any_other_key_is_shared_as_it_is(state: Path, key: str) -> None:
    plan = target_key(key, source=_record('src', 7), target=_record('tgt', 9))
    assert plan == KeyPlan('shared', key, key)


def test_a_key_that_climbs_out_is_refused(state: Path) -> None:
    key = 'source/project_state/src/uploads/../../tgt/uploads/x.jpg'
    with pytest.raises(ValueError, match='unsafe storage key part'):
        target_key(key, source=_record('src', 7), target=_record('tgt', 9))


@pytest.mark.asyncio
async def test_place_files_counts_each_kind(state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, target = _record('src', 7), _record('tgt', 9)
    _upload(source, 'datasets', 'd1', 'a.jpg', data=b'a')
    _upload(source, 'datasets', 'd1', 'b.jpg', data=b'b')
    other = f'store/projects/7/originals/cd/{"cd" * 32}'
    front = FakeFront(
        [KeptFile(f'store/projects/9/originals/ab/{SHA}', 5, True), KeptFile('k2', 5, False)]
    )
    monkeypatch.setattr(storage, 'get_photo_path_client', lambda: front)
    keys = [
        KEPT,
        other,
        'source/project_state/src/uploads/datasets/d1/a.jpg',
        'source/project_state/src/uploads/datasets/d1/b.jpg',
        'source/archive/x.jpg',
    ]
    plans = [target_key(k, source=source, target=target) for k in keys]
    # b.jpg is already in the target (a replayed page)
    plans[3].dest.parent.mkdir(parents=True)  # type: ignore[union-attr]
    plans[3].dest.write_bytes(b'b')  # type: ignore[union-attr]

    placed, counts = await place_files(target, plans)

    assert front.calls == [(9, [KEPT, other])]  # one keep for the page
    assert dict(counts) == {'files_kept': 1, 'files_exists': 2, 'files_linked': 1}
    assert placed[KEPT] == f'store/projects/9/originals/ab/{SHA}'
    assert placed[other] == 'k2'
    assert placed[keys[2]] == plans[2].target_key
    assert placed['source/archive/x.jpg'] == 'source/archive/x.jpg'
    assert plans[2].dest.read_bytes() == b'a'  # type: ignore[union-attr]
    assert plans[2].path.read_bytes() == b'a'  # type: ignore[union-attr]  # the source is untouched


@pytest.mark.asyncio
async def test_a_keep_error_names_the_key_and_the_reason(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    front = FakeFront([PhotoPathError(KEPT, 'not_found', 'no such file')])
    monkeypatch.setattr(storage, 'get_photo_path_client', lambda: front)
    plan = target_key(KEPT, source=_record('src', 7), target=_record('tgt', 9))
    with pytest.raises(RuntimeError, match=f'combine could not place {KEPT}: not_found'):
        await place_files(_record('tgt', 9), [plan])


@pytest.mark.asyncio
async def test_a_missing_import_file_fails_the_page(state: Path) -> None:
    source, target = _record('src', 7), _record('tgt', 9)
    key = 'source/project_state/src/uploads/datasets/d1/gone.jpg'
    plan = target_key(key, source=source, target=target)
    with pytest.raises(RuntimeError, match=f'combine could not place {key}'):
        await place_files(target, [plan])


@pytest.mark.asyncio
async def test_a_kept_original_needs_the_target_key(state: Path) -> None:
    plan = target_key(KEPT, source=_record('src', 7), target=_record('tgt', None))
    with pytest.raises(ProjectHasNoKeyError):
        await place_files(_record('tgt', None), [plan])


def test_link_or_copy_links_then_finds_it_there(tmp_path: Path) -> None:
    source = tmp_path / 'a' / 'x.jpg'
    source.parent.mkdir()
    source.write_bytes(b'x')
    dest = tmp_path / 'b' / 'c' / 'x.jpg'
    assert link_or_copy(source, dest) == 'linked'
    assert source.stat().st_ino == dest.stat().st_ino
    assert link_or_copy(source, dest) == 'exists'


def test_link_or_copy_copies_when_it_cannot_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / 'x.jpg'
    source.write_bytes(b'x')

    def refuse(*_args: Any) -> None:
        raise OSError('cross-device link')

    monkeypatch.setattr(os, 'link', refuse)
    dest = tmp_path / 'out' / 'x.jpg'
    assert link_or_copy(source, dest) == 'copied'
    assert dest.read_bytes() == b'x'


def _imported(state: Path) -> KeyPlan:
    """The plan of a dataset-import file of ``src`` whose bytes exist."""
    source, target = _record('src', 7), _record('tgt', 9)
    _upload(source, 'datasets', 'd1', 'x.jpg')
    key = 'source/project_state/src/uploads/datasets/d1/x.jpg'
    plan = target_key(key, source=source, target=target)
    assert plan.kind == 'copied'
    assert plan.path is not None
    assert plan.path.exists()
    return plan


def test_a_kept_original_and_a_shared_key_cost_as_the_copy_step_does(state: Path) -> None:
    assert storage.byte_cost(KeyPlan('kept', KEPT, None)) == 'link'
    assert storage.byte_cost(KeyPlan('shared', 'archive/x.jpg', 'archive/x.jpg')) == 'none'


def test_an_import_file_costs_a_link_on_one_device_and_a_copy_on_another(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _imported(state)
    assert storage.byte_cost(plan) == 'link'  # one tmp tree: one device
    devices = iter([1, 2])
    monkeypatch.setattr(storage, '_nearest_dev', lambda _path: next(devices))
    assert storage.byte_cost(plan) == 'copy'


def test_an_import_file_already_in_the_target_costs_nothing(state: Path) -> None:
    plan = _imported(state)
    assert plan.dest is not None
    plan.dest.parent.mkdir(parents=True)
    plan.dest.write_bytes(b'jpeg')
    assert storage.byte_cost(plan) == 'none'
