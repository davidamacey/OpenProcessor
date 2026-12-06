"""An engine is rebuilt when the config it is served with now allows a larger batch than it was stamped for.

The plate detector's shipped max_batch_size went 32 -> 8 -> (any later change): an upgrade now
refreshes the shipped config (export/sync_model_seed.py), so the engine stamp must notice a served
batch the engine was not built for. A lower served batch is served by the same engine and is no
reason to rebuild.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from test_engine_stamps import ENGINES, _good_stamps, _installed
from test_model_setup import LIB


if TYPE_CHECKING:
    from pathlib import Path

GROUP = 'faces'
MODEL = 'scrfd_10g_bnkps'


def _config(tmp_path: Path, model: str, batch: int) -> None:
    cfg = tmp_path / 'models' / model / 'config.pbtxt'
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(f'name: "{model}"\nmax_batch_size: {batch}\n')


def _stamp_with_batch(tmp_path: Path, batch: int | None) -> dict[str, str]:
    stamps = _good_stamps(GROUP)
    if batch is not None:
        stamps[MODEL] = (
            stamps[MODEL].rstrip('\n').replace('target=default', f'batch={batch} target=default')
            + '\n'
        )
    return stamps


def _stale(tmp_path: Path, bash, stamp_batch: int | None, served: int) -> str:
    prelude = _installed(tmp_path, GROUP, _stamp_with_batch(tmp_path, stamp_batch))
    _config(tmp_path, MODEL, served)
    return bash(prelude + f'model_setup_run_group {GROUP}').stdout


def test_a_served_batch_above_the_stamped_one_rebuilds_the_engine(tmp_path: Path, bash) -> None:
    out = _stale(tmp_path, bash, stamp_batch=8, served=32)
    assert 'skipped' not in out
    assert (
        'engine stamp is stale (served max batch 32 is above the 8 the engine was built for' in out
    )


def test_a_served_batch_at_or_below_the_stamped_one_keeps_the_engine(tmp_path: Path, bash) -> None:
    assert 'up to date, skipped' in _stale(tmp_path, bash, stamp_batch=8, served=8)


def test_a_lowered_served_batch_keeps_the_engine(tmp_path: Path, bash) -> None:
    assert 'up to date, skipped' in _stale(tmp_path, bash, stamp_batch=32, served=8)


def test_a_stamp_without_a_batch_token_is_not_judged(tmp_path: Path, bash) -> None:
    assert 'up to date, skipped' in _stale(tmp_path, bash, stamp_batch=None, served=32)


def test_a_build_stamps_the_served_batch_of_its_config(tmp_path: Path, bash) -> None:
    from test_engine_stamps import _put_onnx

    _put_onnx(tmp_path, GROUP)
    (tmp_path / '.install').mkdir()
    for model in ENGINES[GROUP]:
        _config(tmp_path, model, 16)
    out = bash(
        f'source {LIB}; OP_DIR="{tmp_path}"; sleep() {{ :; }}; '
        '_ms_compute_cap() { echo 8.6; }; _ms_trt_version() { echo v110100; }; '
        'triton_load_and_wait() { return 0; }; dc() { return 0; }; '
        f'model_setup_run_group {GROUP}; echo "rc=$?"'
    )
    assert 'rc=0' in out.stdout
    rows = [ln.split('\t') for ln in (tmp_path / '.install/precision.tsv').read_text().splitlines()]
    assert rows
    assert all(' batch=16 ' in f' {row[6]} ' for row in rows)
