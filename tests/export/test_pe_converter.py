"""export/weights/pe.py: the PE-Core image encoder converts to verified FP32 safetensors.

The model is a small synthetic one (the real ``VisionTransformer`` of ``perception_models``, random weights,
two blocks of one head of 64, patch 4, two shape buckets), never the real checkpoint. What is checked: the
architecture and tensors are read from the live module, the NumPy forward built only from the written file
(the shipped query/key channel permutation and the half-split rotary embedding) reproduces PyTorch at every
stage in both buckets, the verifier fails closed on a planted wrong tensor, a wrong shape and a missing or an
extra tensor, a form of the model the engine does not build is refused by name, and the resampling of the
position embedding and the rotary tables are PyTorch's. ``perception_models`` is a checkout (set
``PERCEPTION_MODELS_PATH``) or the installed package of the export image. The tests that build the model carry the
``export`` marker: they run in the export image (``pytest -m export tests/export``), where a missing package is a failure.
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
import torch
import torch.nn.functional as torch_f


ROOT = Path(__file__).resolve().parents[2]
for _dir in (ROOT / 'export', ROOT):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

from weights import common, pe, pe_numpy, reference


SCHEMA = ROOT / 'contracts' / 'json' / 'model_manifest_v1.json'
URL = 'https://example.test/tiny-pe.pt'
CHECKOUT = (
    Path(os.environ['PERCEPTION_MODELS_PATH']) if 'PERCEPTION_MODELS_PATH' in os.environ else None
)
BUCKETS = ((24, 24), (16, 16))
RECT_BUCKETS = ((24, 24), (16, 32))
FIXTURES = ROOT / 'engine' / 'crates' / 'vit_rs' / 'tests' / 'fixtures'


def _pe_module() -> Any:
    return pe.import_pe(CHECKOUT)


def _synthetic(seed: int = 0, **overrides: Any) -> Any:
    """A tiny PE vision tower with random weights, norms and biases away from the identity."""
    torch.manual_seed(seed)
    config: dict[str, Any] = {
        'patch_size': 4, 'width': 64, 'layers': 2, 'heads': 1, 'mlp_ratio': 2.0, 'output_dim': 48,
        'attn_pooler_heads': 2, 'image_size': 24, 'use_cls_token': True, 'pool_type': 'attn',
    }  # fmt: skip
    model = _pe_module().VisionTransformer(**{**config, **overrides})
    gen = torch.Generator().manual_seed(seed)
    for name, p in model.named_parameters():
        noise = torch.randn(p.shape, generator=gen)
        if p.ndim >= 2 and 'embedding' not in name and 'probe' not in name:
            p.data = noise * (1.0 / p.shape[-1]) ** 0.5
        elif 'ln' in name and name.endswith('weight'):
            p.data = 1.0 + 0.1 * noise
        else:
            p.data = 0.2 * noise
    return model


def _source(model: Any, buckets: tuple[pe.Bucket, ...] = BUCKETS) -> pe.Loaded:
    source = common.SourceEntry(name='tiny-pe.pt', url=URL, sha256='0' * 64)
    return pe.from_model(model, source, 'tiny', buckets)


def _images(
    buckets: tuple[pe.Bucket, ...] = BUCKETS,
) -> dict[int | pe.Bucket, dict[str, np.ndarray]]:
    rng = np.random.default_rng(1)
    return {
        (h, w): {f'img{i}': rng.integers(0, 256, (3, h, w), dtype=np.uint8) for i in range(2)}
        for h, w in buckets
    }


@pytest.fixture(scope='module')
def src() -> pe.Loaded:
    return _source(_synthetic())


def _convert_and_verify(loaded: pe.Loaded, folder: Path) -> common.ModelManifest:
    pe.convert(loaded, folder, 'tiny-pe', 1)
    return pe.verify(folder, loaded, 'tiny-pe', 1, _images())


@pytest.mark.export
def test_converts_and_verifies(src: pe.Loaded, tmp_path: Path) -> None:
    done = _convert_and_verify(src, tmp_path)
    assert done.verification.passed
    assert (done.architecture, done.scale, done.num_classes, done.class_names) == (
        'pe',
        'tiny',
        0,
        [],
    )
    assert done.input_shape == [3, 24, 24]
    assert done.spec['buckets'] == [24, 16]
    assert (done.spec['width'], done.spec['mlp_ratio']) == (64, 2.0)
    assert done.spec['pool_mlp_ratio'] == 4.0
    assert set(done.tensors) == set(pe_numpy.expected_shapes(done.spec))
    assert common.require_loadable(tmp_path) == done
    # Every stage of both buckets was compared: embedded, two blocks, norm, pooling head.
    assert len(done.verification.modules) == 2 * 5
    assert len(done.verification.outputs) == 4


@pytest.mark.export
def test_manifest_matches_the_schema(
    src: pe.Loaded, tmp_path: Path
) -> None:  # smoke: the schema validator raises on a manifest that does not match
    _convert_and_verify(src, tmp_path)
    text = (tmp_path / common.MANIFEST_FILE).read_text(encoding='utf-8')
    jsonschema_rs.validator_for(json.loads(SCHEMA.read_text(encoding='utf-8'))).validate(
        json.loads(text)
    )


@pytest.mark.export
def test_numpy_forward_reproduces_pytorch_per_stage(src: pe.Loaded, tmp_path: Path) -> None:
    pe.convert(src, tmp_path, 'tiny-pe', 1)
    modules, outputs = pe.numeric_checks(tmp_path, src, _images())
    assert max([*modules.values(), *outputs.values()]) < reference.RTOL


@pytest.mark.export
def test_the_numeric_check_judges_against_a_float64_reference(
    src: pe.Loaded, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PyTorch's float32 forward carries about 1e-3 of its own noise at the final norm of the real ViT-L
    (the check failed the real checkpoint on it), so the reference is the same weights run in float64."""
    pe.convert(src, tmp_path, 'tiny-pe', 1)
    seen: list[torch.dtype] = []
    real = pe._torch_reference

    def spy(model: Any, image: np.ndarray) -> dict[str, np.ndarray]:
        seen.append(next(model.parameters()).dtype)
        return real(model, image)

    monkeypatch.setattr(pe, '_torch_reference', spy)
    pe.numeric_checks(tmp_path, src, _images())
    assert seen
    assert set(seen) == {torch.float64}
    assert next(src.model.parameters()).dtype == torch.float32  # the live model is not converted


@pytest.mark.export
def test_the_float64_reference_is_a_copy_of_the_same_weights(src: pe.Loaded) -> None:
    exact = pe.reference_model(src.model)
    assert exact is not src.model
    for (name, mine), (_, theirs) in zip(
        exact.state_dict().items(), src.model.state_dict().items(), strict=True
    ):
        if theirs.is_floating_point():
            assert torch.equal(mine, theirs.double()), name


@pytest.mark.export
@pytest.mark.parametrize(
    'name',
    [
        'conv1.weight',
        'transformer.resblocks.1.attn.in_proj_weight',
        'transformer.resblocks.0.mlp.c_fc.weight',
        'attn_pool.probe',
    ],
)
def test_planted_wrong_tensor_fails_the_numeric_check(
    src: pe.Loaded, tmp_path: Path, name: str
) -> None:
    bad = {**src.tensors, name: src.tensors[name] * np.float32(1.5)}
    with pytest.raises(common.VerificationError, match='above rtol'):
        _convert_and_verify(dataclasses.replace(src, tensors=bad), tmp_path)
    assert not common.load_manifest(tmp_path).verification.passed


@pytest.mark.export
def test_planted_wrong_shape_fails_the_structure_check(src: pe.Loaded, tmp_path: Path) -> None:
    name = 'proj'
    bad = {**src.tensors, name: src.tensors[name][:, :-1].copy()}
    with pytest.raises(common.VerificationError, match=f'tensor {name}: shape'):
        _convert_and_verify(dataclasses.replace(src, tensors=bad), tmp_path)


@pytest.mark.export
def test_missing_and_extra_tensors_fail_the_structure_check(src: pe.Loaded, tmp_path: Path) -> None:
    fewer = {k: v for k, v in src.tensors.items() if k != 'ln_post.bias'}
    with pytest.raises(
        common.VerificationError, match=r'tensor ln_post\.bias: missing from the file'
    ):
        _convert_and_verify(dataclasses.replace(src, tensors=fewer), tmp_path / 'a')
    more = {**src.tensors, 'text_projection': np.zeros(1, np.float32)}
    with pytest.raises(common.VerificationError, match=r'tensor text_projection: not expected'):
        _convert_and_verify(dataclasses.replace(src, tensors=more), tmp_path / 'b')


@pytest.mark.export
def test_a_bucket_that_is_not_whole_patches_is_refused() -> None:
    with pytest.raises(common.ConversionError, match='whole numbers of patches'):
        _source(_synthetic(), ((24, 24), (18, 18)))


@pytest.mark.export
@pytest.mark.parametrize(
    ('overrides', 'match'),
    [
        ({'pool_type': 'tok'}, 'pool type'),
        ({'use_cls_token': False}, 'class token'),
        ({'ls_init_value': 1e-5}, 'layer scale'),
    ],
)
def test_forms_the_engine_does_not_build_are_refused_by_name(
    overrides: dict[str, Any], match: str
) -> None:
    with pytest.raises(common.ConversionError, match=match):
        _source(_synthetic(**overrides))


def test_the_default_buckets_are_the_pretrain_size_and_the_crop_size() -> None:
    assert pe.default_buckets(336, 14) == ((336, 336), (224, 224))
    assert pe.default_buckets(224, 14) == ((224, 224),)
    assert pe.default_buckets(24, 4) == ((24, 24), (224, 224))


@pytest.mark.parametrize(
    ('g_in', 'g_out'),
    [
        (8, (6, 6)),
        (8, (5, 5)),
        (8, (8, 8)),
        (6, (9, 9)),
        (24, (16, 16)),
        (8, (6, 12)),
        (8, (12, 5)),
    ],
)
def test_position_embedding_resampling_is_pytorchs(g_in: int, g_out: tuple[int, int]) -> None:
    rng = np.random.default_rng(g_in * 100 + sum(g_out))
    table = rng.standard_normal((g_in * g_in, 5)).astype(np.float32)
    want = torch_f.interpolate(
        torch.from_numpy(table).reshape(1, g_in, g_in, 5).permute(0, 3, 1, 2),
        size=g_out, mode='bilinear', align_corners=False,
    ).permute(0, 2, 3, 1).reshape(-1, 5).numpy()  # fmt: skip
    np.testing.assert_allclose(pe_numpy.interpolate_grid(table, g_out), want, atol=1e-6)


@pytest.mark.export
@pytest.mark.parametrize('grid', [(4, 4), (6, 6), (16, 16), (4, 12), (12, 4)])
def test_rotary_tables_are_pytorchs_in_the_shipped_channel_order(grid: tuple[int, int]) -> None:
    model = _synthetic()
    model.rope.update_grid('cpu', *grid)
    angles = model.rope.freq[0]
    order = pe_numpy.head_permutation(64)
    spec = {'width': 64, 'heads': 1, 'rope_theta': pe._ROPE_THETA}
    cos, sin = pe_numpy.rope_tables(spec, grid)
    np.testing.assert_allclose(cos, angles.cos()[:, order].numpy(), atol=1e-5)
    np.testing.assert_allclose(sin, angles.sin()[:, order].numpy(), atol=1e-5)


# ----------------------------------------------------------------------------- rectangular buckets


def _tiny_fixture() -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """The committed tiny PE model of ``vit_rs``'s tests: its ``spec``, its tensors and the PyTorch goldens at
    rectangular inputs (``make_rect_fixtures.py`` computed them out of tree from ``perception_models``)."""
    from safetensors.numpy import load_file

    folder = FIXTURES / 'tiny_pe'
    spec = json.loads((folder / 'model.json').read_text(encoding='utf-8'))['spec']
    return (
        spec,
        load_file(str(folder / 'model.safetensors')),
        load_file(str(folder / 'golden_rect.safetensors')),
    )


@pytest.mark.parametrize('size', [(24, 32), (32, 24)])
def test_the_tables_of_a_rectangular_grid_are_pytorchs(size: tuple[int, int]) -> None:
    spec, tensors, golden = _tiny_fixture()
    grid = (size[0] // spec['patch_size'], size[1] // spec['patch_size'])
    key = f'r{size[0]}x{size[1]}'
    posemb = pe_numpy.interpolate_grid(tensors['positional_embedding'][1:], grid)
    np.testing.assert_allclose(posemb, golden[f'{key}/posemb'][1:], atol=1e-5)
    # The golden holds PyTorch's interleaved angles; the shipped tables are the same angles in the half-split order.
    order = pe_numpy.head_permutation(spec['width'] // spec['heads'])
    cos, sin = pe_numpy.rope_tables(spec, grid)
    np.testing.assert_allclose(cos, golden[f'{key}/rope_cos'][:, order], atol=1e-5)
    np.testing.assert_allclose(sin, golden[f'{key}/rope_sin'][:, order], atol=1e-5)


@pytest.mark.parametrize('size', [(24, 32), (32, 24)])
def test_the_numpy_forward_of_a_rectangle_equals_the_pytorch_tower_at_every_stage(
    size: tuple[int, int],
) -> None:
    spec, tensors, golden = _tiny_fixture()
    key = f'r{size[0]}x{size[1]}'
    net = pe_numpy.PeNumpy(spec, tensors)
    for k in range(2):
        got = net.run(golden[f'{key}/{k}/image'])
        for stage, value in got.items():
            want = golden[f'{key}/{k}/{stage}']
            assert reference.relative_error(want, value) < reference.RTOL, (key, k, stage)


def test_the_numpy_forward_of_a_long_rectangle_equals_the_pytorch_tower() -> None:
    """192 x 256 pixels is a 48 x 64 patch grid (3073 tokens), the long-sequence case."""
    spec, tensors, golden = _tiny_fixture()
    got = pe_numpy.PeNumpy(spec, tensors).run(golden['r192x256/0/image'])
    for stage in ('pooled', 'embedding'):
        assert reference.relative_error(golden[f'r192x256/0/{stage}'], got[stage]) < reference.RTOL


def test_a_square_only_manifest_is_byte_identical_and_a_rectangle_is_height_and_width() -> None:
    """The committed square manifest's buckets are what ``bucket_forms`` writes for its shapes; a rectangle is
    written as ``[height, width]`` and read back by ``vit_rs`` (``tiny_pe_rect/model.json``, its own test)."""
    spec = json.loads((FIXTURES / 'tiny_pe' / 'model.json').read_text(encoding='utf-8'))['spec']
    shapes = pe.bucket_shapes(spec['buckets'])
    assert pe.bucket_forms(shapes) == spec['buckets'] == [32, 24]
    rect = json.loads((FIXTURES / 'tiny_pe_rect' / 'model.json').read_text(encoding='utf-8'))
    assert rect['spec']['buckets'] == pe.bucket_forms(((32, 32), (24, 32), (32, 24), (192, 256)))
    assert {k: v for k, v in rect['spec'].items() if k != 'buckets'} == {
        k: v for k, v in spec.items() if k != 'buckets'
    }


@pytest.mark.export
def test_a_rectangular_bucket_converts_and_verifies_beside_a_square(tmp_path: Path) -> None:
    loaded = _source(_synthetic(), RECT_BUCKETS)
    assert loaded.spec['buckets'] == [24, [16, 32]]
    pe.convert(loaded, tmp_path, 'tiny-pe', 1)
    done = pe.verify(tmp_path, loaded, 'tiny-pe', 1, _images(RECT_BUCKETS))
    assert done.verification.passed
    assert done.spec['buckets'] == [24, [16, 32]]
    assert {k.split('.')[0] for k in done.verification.modules} == {'s24', 's16x32'}
    assert set(done.tensors) == set(pe_numpy.expected_shapes(done.spec))
