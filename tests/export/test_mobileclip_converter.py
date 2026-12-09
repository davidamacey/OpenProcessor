"""export/weights/mobileclip.py, pe_text.py, clip_text.py, mci_forward.py: the CLIP-family converters.

The models are small synthetic ones (the real ``FastViT`` and ``TextTransformer`` of ml-mobileclip and PE's own
``TextTransformer``, random weights and norm statistics, never a real checkpoint; builders in
``engine/crates/vit_rs/tests/fixtures/tiny_clip.py``). What is checked: the tensors the converter reads from the
reparameterised model are exactly the architecture's names and shapes; the forward built only from the written
tensors reproduces the *unfolded* source model at every stage (so the structural reparameterisation, the batch
norm folds and the layer-scale folds are exact); the verifier fails closed on a planted wrong tensor, a wrong
shape and a missing or an extra tensor; forms the engine does not build are refused by name; the manifest matches
the schema. ``mobileclip`` and ``timm`` are importable or a directory that holds them is named by
``MOBILECLIP_PATH``; PE's text tower needs ``PERCEPTION_MODELS_PATH``; without them the tests skip, saying so.
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Any

import jsonschema_rs
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / 'engine' / 'crates' / 'vit_rs' / 'tests' / 'fixtures'
for _dir in (ROOT / 'export', ROOT, FIXTURES):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

from weights import clip_text, common, mci_forward, mobileclip, pe, pe_text, reference


SCHEMA = ROOT / 'contracts' / 'json' / 'model_manifest_v1.json'
URL = 'https://example.test/tiny.pt'
SOURCE = common.SourceEntry(name='tiny.pt', url=URL, sha256='0' * 64)
MOBILECLIP = Path(os.environ['MOBILECLIP_PATH']) if 'MOBILECLIP_PATH' in os.environ else None
PERCEPTION = (
    Path(os.environ['PERCEPTION_MODELS_PATH']) if 'PERCEPTION_MODELS_PATH' in os.environ else None
)


def _tiny() -> Any:
    try:
        mobileclip.import_mobileclip(MOBILECLIP)
        import tiny_clip
    except ModuleNotFoundError as exc:
        pytest.skip(f'mobileclip is not importable ({exc}); set MOBILECLIP_PATH')
    return tiny_clip


def _images(count: int = 2) -> dict[str, np.ndarray]:
    size = _tiny().IMAGE_SIZE
    rng = np.random.default_rng(1)
    return {f'img{i}': rng.integers(0, 256, (3, size, size), dtype=np.uint8) for i in range(count)}


@pytest.fixture(scope='module')
def image() -> mobileclip.ImageLoaded:
    return mobileclip.image_from_model(_tiny().tiny_image(0), SOURCE, 'tiny', _tiny().IMAGE_SIZE)


@pytest.fixture(scope='module')
def mc_text() -> clip_text.TextLoaded:
    return mobileclip.text_from_model(_tiny().tiny_mobileclip_text(0), SOURCE, 'tiny')


@pytest.fixture(scope='module')
def pe_text_src() -> clip_text.TextLoaded:
    try:
        module = pe.import_pe(PERCEPTION)
    except ModuleNotFoundError as exc:
        pytest.skip(f'perception_models is not importable ({exc}); set PERCEPTION_MODELS_PATH')
    return pe_text.from_model(_tiny().tiny_pe_text(module, 0), SOURCE, 'tiny')


def _verify_image(src: mobileclip.ImageLoaded, folder: Path) -> common.ModelManifest:
    mobileclip.convert_image(src, folder, 'tiny-image', 1)
    return mobileclip.verify_image(folder, src, 'tiny-image', 1, _images())


def _verify_text(src: clip_text.TextLoaded, folder: Path) -> common.ModelManifest:
    clip_text.convert(src, folder, 'tiny-text', 'test', {}, 1)
    return clip_text.verify(folder, src, 'tiny-text', 1)


# ------------------------------------------------------------------------------------ image tower


def test_image_tower_converts_and_verifies(image: mobileclip.ImageLoaded, tmp_path: Path) -> None:
    done = _verify_image(image, tmp_path)
    assert done.verification.passed
    assert (done.architecture, done.scale, done.num_classes) == ('mobileclip', 'tiny', 0)
    assert done.input_shape == [3, 96, 96]
    assert done.spec['token_mixers'] == ['repmixer'] * 3 + ['attention']
    assert done.spec['se_downsamples'] == [False, False, True, True]
    assert set(done.tensors) == set(mci_forward.expected_shapes(done.spec, image.se_widths))
    assert common.require_loadable(tmp_path) == done
    # stem, 4 stages, 3 downsamplings, the position encoding, the head, pooled and projected, on two images.
    assert len(done.verification.modules) == 2 * (1 + 4 + 3 + 1 + 1 + 2)


def test_image_manifest_matches_the_schema(image: mobileclip.ImageLoaded, tmp_path: Path) -> None:
    _verify_image(image, tmp_path)
    text = (tmp_path / common.MANIFEST_FILE).read_text(encoding='utf-8')
    jsonschema_rs.validator_for(json.loads(SCHEMA.read_text(encoding='utf-8'))).validate(
        json.loads(text)
    )


def test_folded_forward_reproduces_the_unfolded_model_per_stage(
    image: mobileclip.ImageLoaded,
) -> None:
    for pixels in _images().values():
        mine = mci_forward.forward(image.spec, image.tensors, pixels)
        ref = mobileclip._source_stages(image.model, pixels)
        for key in [*mci_forward.stage_names(image.spec), 'pooled', 'projected', 'embedding']:
            assert reference.relative_error(ref[key], mine[key]) < reference.RTOL, key


@pytest.mark.parametrize(
    'name',
    [
        'stem.0.weight',
        'stages.2.1.fc2.weight',  # carries the layer scale
        'stages.3.0.qkv.weight',  # carries the batch norm
        'stages.3.0.proj.bias',
        'downs.2.se.expand.weight',
        'cpe3.weight',
        'head.proj',
    ],
)
def test_planted_wrong_image_tensor_fails_the_numeric_check(
    image: mobileclip.ImageLoaded, tmp_path: Path, name: str
) -> None:
    bad = {**image.tensors, name: image.tensors[name] * np.float32(1.5)}
    with pytest.raises(common.VerificationError, match='above rtol'):
        _verify_image(dataclasses.replace(image, tensors=bad), tmp_path)
    assert not common.load_manifest(tmp_path).verification.passed


def test_planted_wrong_image_shape_fails_the_structure_check(
    image: mobileclip.ImageLoaded, tmp_path: Path
) -> None:
    bad = {**image.tensors, 'head.proj': image.tensors['head.proj'][:, :-1].copy()}
    with pytest.raises(common.VerificationError, match=r'tensor head\.proj: shape'):
        _verify_image(dataclasses.replace(image, tensors=bad), tmp_path)


def test_missing_and_extra_image_tensors_fail_the_structure_check(
    image: mobileclip.ImageLoaded, tmp_path: Path
) -> None:
    fewer = {k: v for k, v in image.tensors.items() if k != 'stem.2.bias'}
    with pytest.raises(common.VerificationError, match=r'tensor stem\.2\.bias: missing'):
        _verify_image(dataclasses.replace(image, tensors=fewer), tmp_path / 'a')
    more = {**image.tensors, 'extra': np.zeros(1, np.float32)}
    with pytest.raises(common.VerificationError, match='tensor extra: not expected'):
        _verify_image(dataclasses.replace(image, tensors=more), tmp_path / 'b')


def test_an_image_tower_with_a_batch_norm_in_the_squeeze_excite_is_refused() -> None:
    model = _tiny().tiny_image(0)
    bn = model.network[3].proj[0].se
    bn.bn = __import__('torch').nn.BatchNorm2d(bn.fc1.out_channels)
    with pytest.raises(common.ConversionError, match='squeeze-excite'):
        mobileclip.image_from_model(model, SOURCE, 'tiny', _tiny().IMAGE_SIZE)


# ------------------------------------------------------------------------------------- text towers


@pytest.mark.parametrize('which', ['mc_text', 'pe_text_src'])
def test_text_tower_converts_and_verifies(
    which: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    src: clip_text.TextLoaded = request.getfixturevalue(which)
    done = _verify_text(src, tmp_path)
    assert done.verification.passed
    assert done.architecture == 'clip_text'
    assert done.input_shape == [16]
    assert set(done.tensors) == set(clip_text.expected_shapes(done.spec))
    assert len(done.verification.modules) == 2 * (1 + 2 + 1 + 1)
    assert common.require_loadable(tmp_path) == done


def test_the_text_tower_of_a_full_clip_is_converted_without_the_image_tower(
    tmp_path: Path,
) -> None:
    """The real PE-Core checkpoint is a ``CLIP`` (the text tower and the image tower in one class): the file
    holds the text tower only, and the check reaches the text forward (``CLIP.forward`` takes an image)."""
    import torch

    module = pe.import_pe(PERCEPTION)
    from core.vision_encoder.config import PEConfig, PETextConfig

    text = _tiny().TEXT
    vision = PEConfig(
        patch_size=4, width=32, layers=1, heads=1, mlp_ratio=2.0, output_dim=text['out'],
        image_size=16, use_cls_token=True, pool_type='attn', attn_pooler_heads=1,
    )  # fmt: skip
    towers = PETextConfig(
        context_length=text['context'], width=text['dim'], heads=text['heads'],
        layers=text['layers'], output_dim=text['out'], vocab_size=text['vocab'],
    )  # fmt: skip
    clip = module.CLIP(vision, towers)
    gen = torch.Generator().manual_seed(3)
    for name, p in clip.named_parameters():
        if name.startswith('visual.') or name == 'logit_scale':
            continue
        noise = torch.randn(p.shape, generator=gen)
        if p.ndim == 1:
            p.data = (1.0 if 'ln' in name and name.endswith('weight') else 0.0) + 0.1 * noise
        elif 'embedding' in name:
            p.data = 0.5 * noise
        else:
            p.data = noise * p.shape[0] ** -0.5
    src = pe_text.from_model(clip, SOURCE, 'tiny')
    assert not [n for n in src.tensors if n.startswith('visual.') or n == 'logit_scale']
    done = _verify_text(src, tmp_path)
    assert done.verification.passed
    assert set(done.tensors) == set(clip_text.expected_shapes(done.spec))


def test_the_two_towers_differ_where_the_products_do(
    mc_text: clip_text.TextLoaded, pe_text_src: clip_text.TextLoaded
) -> None:
    assert (mc_text.spec['causal'], mc_text.spec['fixed_length']) == (False, True)
    assert (pe_text_src.spec['causal'], pe_text_src.spec['fixed_length']) == (True, False)


@pytest.mark.parametrize('which', ['mc_text', 'pe_text_src'])
@pytest.mark.parametrize(
    'name',
    [
        'token_embedding.weight',
        'positional_embedding',
        'transformer.resblocks.1.attn.in_proj_weight',
        'transformer.resblocks.0.mlp.c_proj.bias',
        'text_projection',
    ],
)
def test_planted_wrong_text_tensor_fails_the_numeric_check(
    which: str, name: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    src: clip_text.TextLoaded = request.getfixturevalue(which)
    bad = {**src.tensors, name: src.tensors[name] * np.float32(1.5)}
    with pytest.raises(common.VerificationError, match='above rtol'):
        _verify_text(dataclasses.replace(src, tensors=bad), tmp_path)


def test_text_forward_refuses_a_row_longer_than_the_context_or_not_the_fixed_length(
    mc_text: clip_text.TextLoaded, pe_text_src: clip_text.TextLoaded
) -> None:
    with pytest.raises(common.ConversionError, match='fixed length'):
        clip_text.forward(mc_text.spec, mc_text.tensors, np.ones(5, np.int64))
    with pytest.raises(common.ConversionError, match='context of 16'):
        clip_text.forward(pe_text_src.spec, pe_text_src.tensors, np.ones(17, np.int64))


def test_a_causal_mobileclip_text_tower_is_refused() -> None:
    model = _tiny().tiny_mobileclip_text(0)
    model.causal_masking = True
    with pytest.raises(common.ConversionError, match='non-causal'):
        mobileclip.text_from_model(model, SOURCE, 'tiny')


def test_pe_text_forms_the_engine_does_not_build_are_refused() -> None:
    try:
        module = pe.import_pe(PERCEPTION)
    except ModuleNotFoundError as exc:
        pytest.skip(f'perception_models is not importable ({exc}); set PERCEPTION_MODELS_PATH')
    model = _tiny().tiny_pe_text(module, 0)
    model.pool_type = 'first'
    with pytest.raises(common.ConversionError, match='pool type'):
        pe_text.from_model(model, SOURCE, 'tiny')
