"""The crop encoder's input is cut by ONE rule, the letterbox, and every path uses it.

A crop is the whole box scaled to fit the encoder's square and padded with the plan's fill. The
centre-crop rule it replaced (shorter edge to the size, centre square) lost about half of a wide
box and is gone from every path that prepares a crop: the engine's kernels
(``engine/crates/frame_engine/src/branches/embed.rs``) and the callers of them. These tests fail if it
comes back.

One centre crop exists, and it is not the retired one: MobileCLIP's own rule for the core routes
(``OP_CORE_ENCODER=mobileclip``). It is the engine recipe ``center_crop_bilinear``, chosen by the
catalogue row of ``mobileclip2_s2`` through ``src/services/core_encoder.py``; the engine holds the
rule and no Python file cuts with it. The retired centre crop of the PE crop encoder stays retired.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.config.settings import ServedModels
from src.domain import frame_engine_wire as wire
from src.services.core_encoder import install_encoder


ROOT = Path(__file__).resolve().parent.parent
#: The trees that ship: nothing here may cut a crop square the old way.
PRODUCT = ('src', 'docker', 'scripts/curation')
ENGINE_SRC = ROOT / 'engine' / 'crates' / 'frame_engine' / 'src'


def _python_files() -> list[Path]:
    return [p for d in PRODUCT for p in sorted((ROOT / d).rglob('*.py'))]


def test_the_centre_crop_helper_and_recipe_are_gone() -> None:
    assert wire.CROP_RECIPES == ('letterbox', 'center_crop_bilinear', 'center_crop_antialias')
    assert wire.FRAME_RECIPES == ('whole_frame', 'whole_frame_bilinear')
    with pytest.raises(wire.EnginePlanError):
        wire.parse_plan(
            '{"version":1,"branches":["embed_frame","embed_crops"],"embed":{"model":"a","size":336},'
            '"crop_embed":{"model":"b","size":224,"batch":8,"crop_recipe":"resize_crop"}}',
            has_boxes=True,
        )


@pytest.mark.parametrize(
    ('key', 'recipe'), [('pe', 'letterbox'), ('mobileclip', 'center_crop_bilinear')]
)
def test_only_the_mobileclip_core_encoder_cuts_crops_by_centre(
    monkeypatch: pytest.MonkeyPatch, key: str, recipe: str
) -> None:
    """The PE crop encoder (the core default) is a letterbox; the centre crop is MobileCLIP's alone."""
    monkeypatch.setattr(ServedModels, 'CORE_ENCODER', key)
    assert install_encoder().crop.recipe == recipe


def test_the_mobileclip_crop_recipe_word_is_named_in_two_product_files_only() -> None:
    """The engine holds the rule; Python names the word in the wire vocabulary and in the row
    that picks it, nowhere else."""
    named = {
        str(p.relative_to(ROOT))
        for p in _python_files()
        if re.search(r'\bcenter_crop_bilinear\b', p.read_text())
    }
    assert named == {'src/domain/frame_engine_wire.py', 'src/services/core_encoder.py'}


def test_no_product_file_names_the_retired_helper_or_recipe() -> None:
    offenders = [
        str(p.relative_to(ROOT))
        for p in _python_files()
        if re.search(r'\bresize_crop(_rgb)?\b', p.read_text())
    ]
    assert offenders == []


def test_the_centre_square_geometry_serves_the_frame_and_mobileclip_only() -> None:
    """``whole_square_geometry`` cuts the frame and MobileCLIP's ``center_crop_bilinear``; the
    ``letterbox`` recipe of the PE crop encoder never calls it."""
    callers = {
        str(p.relative_to(ENGINE_SRC))
        for p in sorted(ENGINE_SRC.rglob('*.rs'))
        if re.search(r'(?<!fn )\bwhole_square_geometry\(', p.read_text().split('#[cfg(test)]')[0])
        and not p.name.endswith('tests.rs')
    }
    assert callers == {'branches/embed.rs'}, callers
    source = (ENGINE_SRC / 'branches/embed.rs').read_text().split('#[cfg(test)]')[0]
    assert '"letterbox" => Ok(Self::Letterbox)' in source
    letterbox_arm, _, rest = source.partition('Self::Letterbox =>')[2].partition(
        'Self::CenterCrop =>'
    )
    centre_arm = rest.partition('};')[0]
    assert 'letterbox_geometry(' in letterbox_arm
    assert 'whole_square_geometry(' not in letterbox_arm
    assert 'whole_square_geometry(' in centre_arm
    assert 'whole_square_geometry(' in source.partition('pub fn frame_square')[2]
    assert len(re.findall(r'(?<!fn )\bwhole_square_geometry\(', source)) == 2
