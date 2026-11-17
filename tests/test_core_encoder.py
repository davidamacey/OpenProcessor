"""The core encoder choice: the setting, the two rows, the recipe words."""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from src.clients.pe_encoder import served_encoder_for
from src.config.settings import TritonModelConfig
from src.domain import frame_engine_wire as wire
from src.domain.embedding_spaces import Target
from src.services import core_encoder as ce


if TYPE_CHECKING:
    from collections.abc import Callable

PE_CROP_336 = 'pe_core_l14_crop336_v1'


@pytest.fixture
def choose(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    def _set(key: str) -> None:
        monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', key)

    return _set


def test_setting_unset_is_pe_and_a_bad_value_names_the_variable() -> None:
    code = (
        'import os; from src.config.settings import TritonModelConfig as T; print(T.CORE_ENCODER)'
    )
    env = {'PATH': '/usr/bin', 'OP_CORE_ENCODER': ''}
    ok = subprocess.run(
        [sys.executable, '-c', code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert ok.stdout.strip() == 'pe'
    bad = subprocess.run(
        [sys.executable, '-c', code],
        env={**env, 'OP_CORE_ENCODER': 'clip'},
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert bad.returncode != 0
    assert "OP_CORE_ENCODER='clip'" in bad.stderr
    assert 'pe, mobileclip' in bad.stderr


def test_the_pe_row(choose: Callable[[str], None]) -> None:
    choose('pe')
    enc = ce.core_encoder()
    assert enc.key == 'pe'
    assert (enc.frame.model, enc.frame.size, enc.frame.recipe, enc.frame.fill, enc.frame.width) == (
        TritonModelConfig.PE_IMAGE_MODEL,
        336,
        'whole_frame',
        0,
        1024,
    )
    assert enc.frame.space == 'pe_core_l14_336_v1'
    assert enc.crop.model == TritonModelConfig.PE_CROP_MODEL
    assert (enc.crop.recipe, enc.crop.fill, enc.crop.width) == ('letterbox', 128, 1024)
    assert enc.crop.size == TritonModelConfig.PE_CROP_SIZE
    assert enc.text_model == TritonModelConfig.PE_TEXT_MODEL
    assert ce.core_space('frame') == 'pe_core_l14_336_v1@core:global_embedding'
    assert ce.core_space('crop').endswith('_v1@core:embedding')


def test_the_pe_crop_row_follows_the_crop_size(
    choose: Callable[[str], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    choose('pe')
    monkeypatch.setattr(TritonModelConfig, 'PE_CROP_SIZE', 336)
    crop = ce.core_encoder().crop
    assert (crop.size, crop.space) == (336, PE_CROP_336)


def test_the_mobileclip_row(choose: Callable[[str], None]) -> None:
    choose('mobileclip')
    enc = ce.core_encoder()
    assert enc.key == 'mobileclip'
    assert enc.frame.model == enc.crop.model == TritonModelConfig.CLIP_IMAGE_MODEL
    assert (enc.frame.size, enc.frame.recipe, enc.frame.fill, enc.frame.width) == (
        256,
        'whole_frame_bilinear',
        0,
        512,
    )
    assert (enc.crop.size, enc.crop.recipe, enc.crop.fill, enc.crop.width) == (
        256,
        'center_crop_bilinear',
        0,
        512,
    )
    assert enc.frame.space == enc.crop.space
    assert enc.frame.space.startswith('mobileclip2_s2_v')
    assert enc.text_model == TritonModelConfig.CLIP_TEXT_MODEL


@pytest.mark.parametrize('key', ['pe', 'mobileclip'])
def test_every_recipe_a_row_gives_is_in_the_wire(choose: Callable[[str], None], key: str) -> None:
    choose(key)
    enc = ce.core_encoder()
    assert enc.frame.recipe in wire.FRAME_RECIPES
    assert enc.crop.recipe in wire.CROP_RECIPES


def test_engine_recipe_maps_the_four_pairs_and_refuses_the_rest() -> None:
    assert ce.engine_recipe('short_edge_center_crop', 'pil_bilinear', 'frame') == 'whole_frame'
    assert ce.engine_recipe('letterbox', 'pil_bilinear', 'crop') == 'letterbox'
    assert ce.engine_recipe('short_edge_center_crop', 'bilinear', 'frame') == 'whole_frame_bilinear'
    assert ce.engine_recipe('short_edge_center_crop', 'bilinear', 'crop') == 'center_crop_bilinear'
    for pair, target in [
        (('stretch', 'bilinear'), 'frame'),
        (('letterbox', 'pil_bilinear'), 'frame'),
        (('short_edge_center_crop', 'pil_bilinear'), 'crop'),
        (('letterbox', 'area'), 'crop'),
    ]:
        with pytest.raises(ce.CoreEncoderError):
            ce.engine_recipe(*pair, target)  # type: ignore[arg-type]


def test_a_model_with_no_available_row_is_an_error() -> None:
    with pytest.raises(ce.CoreEncoderError, match='no available row for nope_model'):
        ce._row('nope_model')


@pytest.mark.parametrize('key', ['pe', 'mobileclip'])
def test_curation_keeps_the_pe_encoder_under_both_values(
    choose: Callable[[str], None], key: str
) -> None:
    choose(key)
    assert served_encoder_for(Target.FRAME).model == TritonModelConfig.PE_IMAGE_MODEL
    assert served_encoder_for(Target.ITEM).model == TritonModelConfig.PE_CROP_MODEL
