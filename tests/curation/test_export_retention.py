"""ST-4: keep-last retention for auto-named export directories.

Before this module existed, ``export_dataset`` had no retention at all --
every timestamped export accumulated forever. These tests lock down the
planning logic on folder names, and the listing and deletion on both a folder store and a bucket
(an in-memory one behind the real store classes).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fixtures.fake_bucket import FakeBucketClient, use_bucket_store

from src.services.curation import export_retention
from src.services.curation.export_current import flip_current
from src.services.curation.export_retention import (
    apply_export_prune,
    collect_export_pins,
    plan_export_prune,
    prune_exports_after_write,
)
from src.services.curation.export_support import export_path, export_store, exports_key
from tests._export_source_fake import FakeExportSource


if TYPE_CHECKING:
    from pathlib import Path


def _timestamped_names(n: int) -> list[str]:
    # Strictly increasing YYYYMMDDTHHMMSSZ names, oldest first.
    return [f'202601{(i // 24) + 1:02d}T{i % 24:02d}0000Z' for i in range(n)]


class TestPlanExportPrune:
    def test_keeps_last_n_skips_pinned_never_touches_custom_or_current(self) -> None:
        names = _timestamped_names(8)
        sorted_desc = sorted(names, reverse=True)
        # `current` points at the 3rd-newest; two older ones are pinned by a run and a bake-off.
        pins = {sorted_desc[2], sorted_desc[5], sorted_desc[6]}

        keep_last = 3
        plan = plan_export_prune([*names, 'custom_named_export'], keep_last, pins)

        assert 'custom_named_export' not in plan
        assert not pins & set(plan)
        assert not (set(sorted_desc[:keep_last]) & set(plan))
        assert set(plan) == set(sorted_desc[keep_last:]) - pins
        assert plan == sorted(plan, reverse=True)

    def test_keep_last_zero_keeps_everything(self) -> None:
        assert plan_export_prune(_timestamped_names(5), 0, set()) == []

    def test_missing_export_root_is_a_noop(self) -> None:
        assert plan_export_prune([], 5, set()) == []


class TestCollectExportPins:
    def test_collects_run_and_bakeoff_dataset_pins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        current, run, bakeoff, quantize = _timestamped_names(4)
        export_path(exports_key(current), write=True).mkdir(parents=True)
        flip_current(export_store(), exports_key('current'), current)
        monkeypatch.setattr(export_retention, '_run_export_dirs', lambda: {f'/any/root/{run}'})
        monkeypatch.setattr(
            export_retention,
            'active_bakeoff_specs',
            lambda: [
                {
                    'datasets': [{'path': f'/elsewhere/{bakeoff}/'}],
                    'quantize': {'calib_dataset': f'/elsewhere/{quantize}'},
                }
            ],
        )

        assert collect_export_pins() == {current, run, bakeoff, quantize}

    def test_a_runs_export_survives_a_prune_that_removes_the_unreferenced_ones(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A run's export row and its photo list are what protects a trained model's photos, so
        the directory a run references is kept however old it is."""
        used_by_run, unreferenced, newest = _timestamped_names(3)
        for name in (used_by_run, unreferenced, newest):
            export_path(exports_key(name), write=True).mkdir(parents=True)
        monkeypatch.setattr(export_retention, '_run_export_dirs', lambda: {used_by_run})
        monkeypatch.setattr(export_retention, 'active_bakeoff_specs', list)

        folders = export_store().list_folders(exports_key())
        plan = plan_export_prune(folders, 1, collect_export_pins())

        assert plan == [unreferenced]

    def test_no_runs_and_no_bakeoffs_pin_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(export_retention, '_run_export_dirs', set)
        monkeypatch.setattr(export_retention, 'active_bakeoff_specs', list)

        assert collect_export_pins() == set()


class TestApplyExportPrune:
    def test_removes_planned_dirs_and_reports_bytes(self) -> None:
        name = '20260101T000000Z'
        folder = export_path(exports_key(name), write=True)
        (folder / 'images').mkdir(parents=True)
        (folder / 'manifest.json').write_text('{}')
        (folder / 'images' / 'a.jpg').write_bytes(b'x' * 1000)

        result = apply_export_prune([name])
        assert result['removed'] == 1
        assert result['removed_bytes'] >= 1000
        assert not folder.exists()


@pytest.fixture(params=['local', 'bucket'])
def backend(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> FakeBucketClient | None:
    """The exports of the bound project on a folder store, then on a bucket."""
    if request.param == 'local':
        request.getfixturevalue('export_store')
        return None
    client, _scratch = use_bucket_store(monkeypatch, tmp_path)
    return client


def _seed_exports(backend: FakeBucketClient | None, names: list[str]) -> None:
    for name in names:
        manifest_key = exports_key(name, 'manifest.json')
        if backend is None:
            path = export_path(exports_key(name), write=True)
            path.mkdir(parents=True)
            (path / 'manifest.json').write_text('{}')
            (path / 'images').mkdir()
            (path / 'images' / 'a.jpg').write_bytes(b'x')
        else:
            backend.objects[manifest_key.removeprefix('store/')] = b'{}'
            backend.objects[exports_key(name, 'images', 'a.jpg').removeprefix('store/')] = b'x'


def test_five_exports_keep_two_and_the_pinned_one_on_either_store(
    backend: FakeBucketClient | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = _timestamped_names(5)
    _seed_exports(backend, names)
    pinned = names[1]
    flip_current(export_store(), exports_key('current'), names[4])
    monkeypatch.setattr(export_retention, '_run_export_dirs', lambda: {pinned})
    monkeypatch.setattr(export_retention, 'active_bakeoff_specs', list)
    monkeypatch.setattr(export_retention, '_forget_export', lambda _id: None)

    prune_exports_after_write(2)

    assert export_store().list_folders(exports_key()) == [names[1], names[3], names[4]]
    if backend is not None:
        assert not any(names[0] in key or names[2] in key for key in backend.objects)
        assert backend.names('delete')  # removed by prefix, object by object in batches
        assert export_store().exists(exports_key('current.json'))


pytestmark = pytest.mark.usefixtures('export_store')


@pytest.mark.asyncio
async def test_the_export_service_prunes_with_the_keep_count_the_route_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The keep count is the server setting ``exports.keep_last`` the route passes in, never ``OP_EXPORT_KEEP_LAST``."""
    from src.services.curation import export as export_module
    from src.services.curation.export import GenericYoloExportService

    seen: list[int] = []
    monkeypatch.setattr(export_module, 'prune_exports_after_write', seen.append)
    monkeypatch.setenv('OP_EXPORT_KEEP_LAST', '9')
    service = GenericYoloExportService(FakeExportSource(), keep_last=3)
    await service._prune_old_exports()
    assert seen == [3]
    assert GenericYoloExportService(FakeExportSource())._keep_last == 0, (
        'no setting: keep every export'
    )
