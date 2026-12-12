"""The light PE-Core variants (B16, S16, T16) and the L14 crop encoder at smaller sizes: pins, recipes, configs.

What is checked is what this repository decides: each variant's checkpoint is pinned to a commit and a SHA-256,
each recipe names its pinned source and the converter arguments that pick the variant, and the committed
``config.pbtxt`` of every new model names the input size and the output width of the tower it serves. The
numbers of the towers themselves are the converter tests' (``test_pe_converter.py``) and the engine's.
"""

from __future__ import annotations

import importlib
import os
import re
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
for _dir in (ROOT / 'export', ROOT):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

download_pe_weights = importlib.import_module('download_pe_weights')


CHECKOUT = (
    Path(os.environ['PERCEPTION_MODELS_PATH']) if 'PERCEPTION_MODELS_PATH' in os.environ else None
)
COMMIT = re.compile(r'[0-9a-f]{40}')
SHA256 = re.compile(r'[0-9a-f]{64}')

# Recorded from the Hub API (/api/models/facebook/<variant>) and the X-Linked-ETag header of the file.
LIGHT_VARIANTS = ('PE-Core-B16-224', 'PE-Core-S16-384', 'PE-Core-T16-384')


@pytest.mark.parametrize('variant', LIGHT_VARIANTS)
def test_every_light_variant_is_pinned_to_a_commit_and_a_checksum(variant: str) -> None:
    pin = download_pe_weights.PINS[variant]
    assert (pin.repo_id, pin.filename) == (f'facebook/{variant}', f'{variant}.pt')
    assert pin.revision is not None
    assert COMMIT.fullmatch(pin.revision)
    assert pin.sha256 is not None
    assert SHA256.fullmatch(pin.sha256)
    assert pin.size_bytes is not None
    assert pin.size_bytes > 0
    assert pin.url.endswith(f'/resolve/{pin.revision}/{variant}.pt')


def test_the_variants_have_different_checkpoints() -> None:
    pins = [download_pe_weights.PINS[v] for v in ('PE-Core-L14-336', *LIGHT_VARIANTS)]
    assert len({p.sha256 for p in pins}) == len(pins)
    assert len({p.revision for p in pins}) == len(pins)


def test_a_variant_without_a_pin_still_has_no_checksum() -> None:
    pin = download_pe_weights.pin_for('PE-Core-G14-448')
    assert (pin.revision, pin.sha256) == (None, None)


def test_a_converted_model_records_the_url_of_its_own_variants_pin() -> None:
    from weights import common, pe

    for variant in ('PE-Core-L14-336', *LIGHT_VARIANTS):
        assert pe.source_url_of(variant) == download_pe_weights.PINS[variant].url
    with pytest.raises(common.ConversionError, match='PE-Core-G14-448'):
        pe.source_url_of('PE-Core-G14-448')


def test_the_converters_take_the_variant_and_the_buckets_from_the_command_line() -> None:
    from weights import common, pe, pe_text

    args = pe._parser().parse_args(
        [
            *('convert', 'x.pt', '--out', 'o', '--name', 'n'),
            *('--variant', 'PE-Core-S16-384', '--buckets', '384,256,224'),
        ]
    )
    assert (args.variant, args.buckets, args.source_url) == (
        'PE-Core-S16-384',
        (384, 256, 224),
        None,
    )
    assert pe._parser().parse_args(['convert', 'x.pt', '--out', 'o', '--name', 'n']).buckets is None
    text = pe_text._parser().parse_args(['convert', 'x.pt', '--out', 'o', '--name', 'n'])
    assert text.source_url is None
    for bad in ('', '224,', '0,224', '224,224', 'a'):
        with pytest.raises(common.ConversionError):
            pe.parse_buckets(bad)


def test_the_engine_build_exports_the_variant_the_manifest_was_converted_from() -> None:
    from trt.sources import pe as pe_source
    from weights import common

    def manifest(name: str) -> common.SourceEntry:
        return common.SourceEntry(name=name, url='https://example.test/x', sha256='0' * 64)

    for variant in ('PE-Core-L14-336', *LIGHT_VARIANTS):
        assert pe_source.variant_of(manifest(f'{variant}.pt')) == variant
    for bad in ('PE-Core-G14-448.pt', 'tower.pt', 'PE-Core-B16-224'):
        with pytest.raises(pe_source.CutError):
            pe_source.variant_of(manifest(bad))


# (variant, width, layers, heads, output width, patch size, buckets of the recipe)
TOWERS = [
    ('PE-Core-L14-336', 1024, 24, 16, 1024, 14, (336, 224, 168, 112)),
    ('PE-Core-B16-224', 768, 12, 12, 1024, 16, (224,)),
    ('PE-Core-S16-384', 384, 12, 6, 512, 16, (384, 256, 224)),
    ('PE-Core-T16-384', 192, 12, 3, 512, 16, (384, 256, 224)),
]


@pytest.mark.parametrize(
    ('variant', 'width', 'layers', 'heads', 'output', 'patch', 'buckets'), TOWERS
)
def test_the_upstream_tower_of_each_variant_describes_as_a_pe_model(
    variant: str,
    width: int,
    layers: int,
    heads: int,
    output: int,
    patch: int,
    buckets: tuple[int, ...],
) -> None:
    """The live ``VisionTransformer`` of ``perception_models`` built from its own config for ``variant``: what
    the converter writes into ``model.json`` is the architecture the engine builds, at each bucket the recipe
    names (random weights, no checkpoint). Skipped without ``perception_models`` (``PERCEPTION_MODELS_PATH``)."""
    from weights import pe

    try:
        module = pe.import_pe(CHECKOUT)
    except ModuleNotFoundError as exc:
        pytest.skip(f'perception_models is not importable ({exc}); set PERCEPTION_MODELS_PATH')
    model = module.VisionTransformer.from_config(variant, pretrained=False)
    spec, tensors = pe.describe_model(model, buckets)
    assert (spec['width'], spec['layers'], spec['heads'], spec['output_dim']) == (
        width,
        layers,
        heads,
        output,
    )
    assert (spec['patch_size'], spec['buckets']) == (patch, list(buckets))
    assert spec['width'] // spec['heads'] == 64
    assert tensors['proj'].shape == (width, output)
