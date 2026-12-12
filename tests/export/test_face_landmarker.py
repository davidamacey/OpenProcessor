"""export/weights/face_landmarker.py: the MediaPipe Face Landmarker converts to verified FP32 safetensors.

The models are tiny synthetic stand-ins with the published members' operators, options, float16 weights and
tensor names (``landmarker_tiny``: random weights, built through LiteRT's own schema object API), zipped as
the bundle is. What is checked: every operator and tensor is read from the flatbuffer with the float16 weights
widened exactly and the pixel scale folded; the NumPy forward built only from the written file reproduces a
recorded LiteRT output on a committed tiny input; the written folder verifies against LiteRT at every tensor;
the 52 blendshape names are the model's in MediaPipe's order; the verifier fails closed on a missing or an extra
tensor; a graph with an output name other than the pinned ones or an unknown builtin operator is refused by
name; and the bundle is refused unless its SHA-256 (and each member's) is the pinned one. The real bundle is
also converted when it is on this machine (``FACE_LANDMARKER_TASK``); without it that test skips.
"""

# ruff: noqa: E402
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file


ROOT = Path(__file__).resolve().parents[2]
for _dir in (ROOT / 'export', ROOT, Path(__file__).resolve().parent):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import landmarker_tiny as tiny
from weights import common, face_landmarker as fl, reference
from weights.face_landmarker_numpy import GraphNumpy


URL = 'https://example.test/face_landmarker.task'
REAL_TASK = Path(os.environ.get('FACE_LANDMARKER_TASK', ROOT / 'pytorch_models' / fl.BUNDLE))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bundle(tmp_path: Path, members: dict[str, bytes] | None = None) -> tuple[Path, fl.Pins]:
    data = tiny.bundle(members)
    path = tmp_path / fl.BUNDLE
    path.write_bytes(data)
    with zipfile.ZipFile(path) as z:
        hashes = {n: _sha(z.read(n)) for n in (tiny.LANDMARKER, tiny.BLENDSHAPES)}
    return path, fl.Pins(sha256=_sha(data), members=hashes, mirror={})


def _converted(tmp_path: Path, model: str) -> tuple[fl.Loaded, Path]:
    path, pins = _bundle(tmp_path)
    src = fl.load_source(path, model, URL, pins)
    out = tmp_path / model
    fl.convert(src, out, model)
    return src, out


def _members(**changed: bytes) -> dict[str, bytes]:
    members = {tiny.LANDMARKER: tiny.landmarker(), tiny.BLENDSHAPES: tiny.blendshapes()}
    for model, data in changed.items():
        members[fl.KINDS[model].member] = data
    return members


# ----------------------------------------------------------------------------------------- structure


@pytest.mark.parametrize('model', ['landmarker', 'blendshapes'])
def test_every_operator_and_tensor_is_read_from_the_flatbuffer(tmp_path: Path, model: str) -> None:
    src, out = _converted(tmp_path, model)
    kind = fl.KINDS[model]
    spec = common.load_manifest(out).spec
    assert spec['ops'] == src.spec['ops']
    assert {op['op'] for op in spec['ops']} <= kind.ops
    file = load_file(str(out / common.MODEL_FILE))
    assert set(file) == {r[2:] for op in spec['ops'] for r in op['inputs'] if r.startswith('w:')}
    assert all(a.dtype == np.float32 for a in file.values())
    assert common.structure_problems(out, fl.model_spec(src, model, 1)) == []


def test_float16_weights_are_widened_exactly_and_the_pixel_scale_is_folded(tmp_path: Path) -> None:
    src, out = _converted(tmp_path, 'landmarker')
    file = load_file(str(out / common.MODEL_FILE))
    rng = np.random.default_rng(1)  # the stand-in's seed: its stem is the first two constants drawn
    stem_filter = (rng.standard_normal([8, 3, 3, 3]) * 0.3).astype('<f2').astype(np.float32)
    stem_bias = (rng.standard_normal([8]) * 0.1).astype('<f2').astype(np.float32)
    folded = src.spec['normalize']
    assert folded == {
        'scale': fl.PIXEL_SCALE,
        'folded_into': 'op000.filter',
        'input_range': [0, 255],
    }
    np.testing.assert_array_equal(
        file['op000.filter'], (stem_filter.astype(np.float64) / 255.0).astype(np.float32)
    )
    np.testing.assert_array_equal(file['op000.bias'], stem_bias)


def test_the_cut_tongue_head_leaves_no_operator_or_weight(tmp_path: Path) -> None:
    src, _ = _converted(tmp_path, 'landmarker')
    assert [o['name'] for o in src.spec['outputs']] == ['face_landmarks', 'presence']
    assert {op['op'] for op in src.spec['ops']} == {
        'CONV_2D', 'DEPTHWISE_CONV_2D', 'PRELU', 'ADD', 'MAX_POOL_2D', 'PAD'
    }  # fmt: skip
    assert src.spec['outputs'][0]['points'] == fl.LANDMARK_POINTS
    assert src.spec['outputs'][1]['apply'] == 'sigmoid'


def test_the_52_blendshape_names_are_in_model_order(tmp_path: Path) -> None:
    names = fl.BLENDSHAPE_NAMES
    assert len(names) == 52
    assert len(set(names)) == 52
    positions = {n: names.index(n) for n in ('_neutral', 'eyeBlinkLeft', 'eyeBlinkRight')}
    assert positions == {'_neutral': 0, 'eyeBlinkLeft': 9, 'eyeBlinkRight': 10}
    assert names.index('mouthSmileLeft') == 44
    assert names.index('mouthSmileRight') == 45
    assert names[-1] == 'noseSneerRight'
    subset = fl.LANDMARK_SUBSET
    assert len(subset) == 146
    assert list(subset) == sorted(set(subset))
    assert subset[-1] < fl.LANDMARK_POINTS
    _, out = _converted(tmp_path, 'blendshapes')
    manifest = common.load_manifest(out)
    assert manifest.class_names == list(names)
    assert manifest.num_classes == 52
    assert manifest.spec['landmark_subset'] == list(subset)
    assert manifest.input_shape == [146, 2]


def test_a_blendshape_count_other_than_the_names_is_refused(tmp_path: Path) -> None:
    path, pins = _bundle(tmp_path, _members(blendshapes=tiny.blendshapes(scores=51)))
    with pytest.raises(common.ConversionError, match='51 blendshape scores, 52 names'):
        fl.load_source(path, 'blendshapes', URL, pins)


@pytest.mark.parametrize('change', ['missing', 'extra'])
def test_a_missing_or_an_extra_tensor_fails_closed(tmp_path: Path, change: str) -> None:
    src, out = _converted(tmp_path, 'blendshapes')
    file = load_file(str(out / common.MODEL_FILE))
    if change == 'missing':
        file.pop(sorted(file)[0])
    else:
        file['op999.extra'] = np.zeros(3, dtype=np.float32)
    save_file(file, str(out / common.MODEL_FILE))
    with pytest.raises(common.VerificationError) as err:
        fl.verify(out, src, 'blendshapes', 1, fl.model_inputs(src))
    want = 'missing from the file' if change == 'missing' else 'not expected'
    assert any(want in p for p in err.value.problems), err.value.problems
    assert common.load_manifest(out).verification.passed is False


@pytest.mark.parametrize(
    ('model', 'member', 'name'),
    [
        (
            'landmarker',
            tiny.landmarker(output_names=('Identity', 'Presence', 'Identity_2')),
            'Identity_1',
        ),
        ('blendshapes', tiny.blendshapes(output_name='scores'), 'StatefulPartitionedCall:0'),
    ],
    ids=['landmarker', 'blendshapes'],
)
def test_an_output_name_other_than_the_pinned_ones_is_refused_by_name(
    tmp_path: Path, model: str, member: bytes, name: str
) -> None:
    path, pins = _bundle(tmp_path, _members(**{model: member}))
    with pytest.raises(common.ConversionError, match=rf"missing \['{re.escape(name)}'\]"):
        fl.load_source(path, model, URL, pins)


def test_an_unknown_builtin_operator_is_refused_by_name(tmp_path: Path) -> None:
    path, pins = _bundle(tmp_path, _members(landmarker=tiny.landmarker(extra_op='TANH')))
    with pytest.raises(common.ConversionError, match=r"does not know: \['TANH'\]"):
        fl.load_source(path, 'landmarker', URL, pins)


# ----------------------------------------------------------------------------------------- the pins


def test_the_bundle_is_refused_unless_its_sha256_is_the_pin(tmp_path: Path) -> None:
    path, pins = _bundle(tmp_path)
    wrong = fl.Pins(sha256='0' * 64, members=pins.members, mirror={})
    with pytest.raises(common.ConversionError) as err:
        fl.read_bundle(path, wrong)
    assert pins.sha256 in str(err.value)
    assert '0' * 64 in str(err.value)
    with pytest.raises(common.ConversionError, match='the pinned bundle is'):
        fl.read_bundle(path)  # the real pin: a stand-in is never the published bundle


def test_a_member_is_refused_unless_its_sha256_is_the_pin(tmp_path: Path) -> None:
    path, pins = _bundle(tmp_path)
    members = {**pins.members, tiny.BLENDSHAPES: 'f' * 64}
    with pytest.raises(
        common.ConversionError, match=f'{tiny.BLENDSHAPES}: SHA-256 .* member is f{{64}}'
    ):
        fl.read_bundle(path, fl.Pins(sha256=pins.sha256, members=members, mirror={}))


def test_a_pin_that_disagrees_with_the_mirror_card_is_refused(tmp_path: Path) -> None:
    path, pins = _bundle(tmp_path)
    mirror = {tiny.LANDMARKER: '0123456789abcdef'}
    with pytest.raises(common.ConversionError, match='mirror card, which lists 0123456789abcdef'):
        fl.read_bundle(path, fl.Pins(sha256=pins.sha256, members=pins.members, mirror=mirror))


def test_the_pins_agree_with_each_other_and_the_attribution() -> None:
    assert fl.MIRROR_PREFIXES[fl.BUNDLE] == fl.BUNDLE_SHA256
    for member, digest in fl.MEMBER_SHA256.items():
        assert digest.startswith(fl.MIRROR_PREFIXES[member]), member
    attribution = (ROOT / 'ATTRIBUTION.md').read_text(encoding='utf-8')
    assert fl.BUNDLE_SHA256 in attribution
    assert fl.BUNDLE_URL in attribution
    for digest in fl.MEMBER_SHA256.values():
        assert digest in attribution


# ----------------------------------------------------------------------------------------- numbers


@pytest.mark.parametrize(
    ('model', 'outputs'),
    [
        ('landmarker', {'face_landmarks': 'Identity', 'presence': 'Identity_1'}),
        ('blendshapes', {'blendshapes': 'StatefulPartitionedCall:0'}),
    ],
)
def test_the_numpy_forward_reproduces_the_recorded_litert_output(
    tmp_path: Path, model: str, outputs: dict[str, str]
) -> None:
    src, out = _converted(tmp_path, model)
    record = json.loads(tiny.RECORDED.read_text(encoding='utf-8'))[model]
    net = GraphNumpy(src.spec, load_file(str(out / common.MODEL_FILE)))
    got = net.outputs(tiny.inputs()[model])
    for ours, theirs in outputs.items():
        want = np.asarray(record['outputs'][theirs], dtype=np.float32)
        assert reference.relative_error(want, got[ours]) <= reference.RTOL, ours


def test_litert_still_gives_the_recorded_output() -> None:
    """Guard: the record matches what LiteRT computes on the stand-ins today."""
    record = json.loads(tiny.RECORDED.read_text(encoding='utf-8'))
    x = tiny.inputs()
    for key, member, feed in (
        ('landmarker', tiny.landmarker(), x['landmarker'] / np.float32(255.0)),  # as recorded
        ('blendshapes', tiny.blendshapes(), x['blendshapes']),
    ):
        got = fl.litert_tensors(member, feed)
        from ai_edge_litert import schema_py_generated as s

        graph = s.ModelT.InitFromPackedBuf(member, 0).subgraphs[0]
        for index in graph.outputs:
            name = graph.tensors[index].name.decode()
            want = np.asarray(record[key]['outputs'][name], dtype=np.float32)
            np.testing.assert_allclose(got[int(index)], want, rtol=1e-6, atol=0)


@pytest.mark.parametrize('model', ['landmarker', 'blendshapes'])
def test_the_written_folder_verifies_against_litert_at_every_tensor(
    tmp_path: Path, model: str
) -> None:
    src, out = _converted(tmp_path, model)
    done = fl.verify(out, src, model, 1, fl.model_inputs(src))
    assert done.verification.passed
    assert set(done.verification.modules) == {op['op'] for op in src.spec['ops']}
    assert set(done.verification.outputs) == {
        f'{image}.{o["name"]}' for image in ('left', 'right') for o in src.spec['outputs']
    }
    common.require_loadable(out)


@pytest.mark.skipif(not REAL_TASK.is_file(), reason='the published bundle is not on this machine')
@pytest.mark.parametrize('model', ['landmarker', 'blendshapes'])
def test_the_published_bundle_converts_and_verifies(tmp_path: Path, model: str) -> None:
    src = fl.load_source(REAL_TASK, model, fl.BUNDLE_URL)
    out = tmp_path / model
    fl.convert(src, out, fl.KINDS[model].architecture)
    done = fl.verify(out, src, fl.KINDS[model].architecture, 1, fl.model_inputs(src))
    assert done.verification.passed
    assert done.source.sha256 == fl.BUNDLE_SHA256


def test_the_install_recipes_read_the_pinned_bundle(tmp_path: Path) -> None:
    import model_sources

    for model, kind in (('facemesh_v2', 'landmarker'), ('blendshape_v2', 'blendshapes')):
        recipe = model_sources.recipe_of(model)
        assert recipe is not None, model
        (source,) = recipe.sources
        assert source.urls == (fl.BUNDLE_URL,)
        assert source.sha256 == fl.BUNDLE_SHA256
        assert source.size_bytes == fl.BUNDLE_BYTES
        args = recipe.command({source.name: tmp_path / fl.BUNDLE}, tmp_path / 'out', model)
        assert args[:3] == ['weights.face_landmarker', 'convert', kind]
        assert args[args.index('--source-url') + 1] == fl.BUNDLE_URL
        assert fl.KINDS[kind].architecture == model
