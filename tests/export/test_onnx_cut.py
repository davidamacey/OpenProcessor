"""export/trt: the ONNX cut, the ``uint8`` prefix and the identity proof (plan 09 sections 3.2 and 4.1).

The generic parts run on a tiny graph made with ``onnx.helper``; the YOLO part exports the tiny synthetic
detectors of ``yolo_tiny`` with Ultralytics, cuts them at the head's convolutions and holds the cut to the
NumPy forward of the converter. Nothing here needs TensorRT, a GPU or a real checkpoint.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper
from ultralytics.nn.tasks import ClassificationModel, OBBModel, PoseModel, SegmentationModel

from src.utils.http_download import sha256_file


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'export'))

from trt import onnx_cut, uint8_input
from trt.sources import yolo as yolo_source
from weights import common, yolo
from yolo_tiny import SIZE, save as _save, synthetic as _synthetic


def _run(path: Path, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    return session.run(None, feed)


def _trunk_and_tail(tmp_path: Path) -> Path:
    """``x -> trunk/scale -> trunk/shift -> tail/topk``: a trunk of two operators and a tail that selects rows."""
    graph = helper.make_graph(
        [
            helper.make_node('Mul', ['x', 'two'], ['scaled'], name='trunk/scale'),
            helper.make_node('Add', ['scaled', 'one'], ['maps'], name='trunk/shift'),
            helper.make_node('Flatten', ['maps'], ['flat'], name='tail/flatten', axis=1),
            helper.make_node('TopK', ['flat', 'k'], ['values', 'index'], name='tail/topk', axis=1),
        ],
        'tiny',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [-1, 3, 4, 4])],
        [
            helper.make_tensor_value_info('values', TensorProto.FLOAT, [-1, 2]),
            helper.make_tensor_value_info('index', TensorProto.INT64, [-1, 2]),
        ],
        [
            numpy_helper.from_array(np.array(2.0, np.float32), 'two'),
            numpy_helper.from_array(np.array(1.0, np.float32), 'one'),
            numpy_helper.from_array(np.array([2], np.int64), 'k'),
        ],
    )
    path = tmp_path / 'tiny.onnx'
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)]), path)
    return path


def test_the_tensor_leaving_a_module_is_the_one_a_later_node_reads(tmp_path: Path) -> None:
    model = onnx.load(str(_trunk_and_tail(tmp_path)))
    assert onnx_cut.tensors_leaving(model, 'trunk/') == ['maps']
    assert onnx_cut.the_tensor_leaving(model, 'trunk/') == 'maps'
    with pytest.raises(onnx_cut.CutError, match='expected one'):
        onnx_cut.the_tensor_leaving(model, 'tail/')  # values and index both leave
    with pytest.raises(onnx_cut.CutError, match='expected one'):
        onnx_cut.the_tensor_leaving(model, 'nothing/')


def test_the_cut_graph_is_the_trunk_and_computes_what_the_full_graph_did_before_the_tail(
    tmp_path: Path,
) -> None:
    full = _trunk_and_tail(tmp_path)
    cut = onnx_cut.extract_cut(full, tmp_path / 'cut.onnx', 'x', ['maps'])
    assert {n.op_type for n in cut.graph.node} == {'Mul', 'Add'}
    x = np.random.default_rng(1).random((2, 3, 4, 4), dtype=np.float32)
    (maps,) = _run(tmp_path / 'cut.onnx', {'x': x})
    np.testing.assert_array_equal(maps, x * np.float32(2) + np.float32(1))
    assert onnx_cut.output_description(cut, 'maps') == ('float32', (-1, 3, 4, 4))


def test_a_cut_that_keeps_the_tail_or_names_a_tensor_twice_or_misses_is_refused(
    tmp_path: Path,
) -> None:
    full = _trunk_and_tail(tmp_path)
    with pytest.raises(onnx_cut.CutError, match='TopK'):
        onnx_cut.extract_cut(full, tmp_path / 'late.onnx', 'x', ['values'])
    with pytest.raises(onnx_cut.CutError, match='twice'):
        onnx_cut.extract_cut(full, tmp_path / 'twice.onnx', 'x', ['maps', 'maps'])
    with pytest.raises(onnx_cut.CutError, match='cannot cut'):
        onnx_cut.extract_cut(full, tmp_path / 'none.onnx', 'x', ['no_such_tensor'])


def _two_levels(tmp_path: Path) -> Path:
    """Four outputs of one image: ``big`` and ``cbig`` are 4x4 maps, ``small`` and ``csmall`` 2x2, all of three
    channels, so a reader cannot tell them apart by size."""
    graph = helper.make_graph(
        [
            helper.make_node('Mul', ['x', 'two'], ['big'], name='big'),
            helper.make_node('Add', ['x', 'one'], ['cbig'], name='cbig'),
            helper.make_node(
                'AveragePool', ['big'], ['small'], name='small', kernel_shape=[2, 2], strides=[2, 2]
            ),
            helper.make_node(
                'AveragePool',
                ['cbig'],
                ['csmall'],
                name='csmall',
                kernel_shape=[2, 2],
                strides=[2, 2],
            ),
        ],
        'two_levels',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [-1, 3, 4, 4])],
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, [-1, 3, size, size])
            for name, size in (('big', 4), ('small', 2), ('cbig', 4), ('csmall', 2))
        ],
        [
            numpy_helper.from_array(np.array(2.0, np.float32), 'two'),
            numpy_helper.from_array(np.array(1.0, np.float32), 'one'),
        ],
    )
    path = tmp_path / 'two_levels.onnx'
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)]), path)
    return path


def _maps(order: tuple[str, ...] = ('big', 'small', 'cbig', 'csmall')) -> list[onnx_cut.CutTensor]:
    kinds = {'big': ('box', 8), 'small': ('box', 16), 'cbig': ('cls', 8), 'csmall': ('cls', 16)}
    return [
        onnx_cut.CutTensor(
            name,
            name,
            (-1, 3, -1, -1),
            'float32',
            role=kinds[name][0],
            levels=(kinds[name][1],),
        )
        for name in order
    ]


def _x() -> np.ndarray:
    return np.random.default_rng(3).random((2, 3, 4, 4), dtype=np.float32)


def _rows_of(tmp_path: Path, maps: list[onnx_cut.CutTensor], **kw: Any) -> tuple[Any, Path]:
    out = tmp_path / 'rows.onnx'
    return onnx_cut.outputs_to_rows(_two_levels(tmp_path), out, maps, **kw), out


def test_the_maps_of_a_role_become_one_flat_buffer_of_rows_level_after_level(
    tmp_path: Path,
) -> None:
    rows, path = _rows_of(tmp_path, _maps())
    assert [(r.tensor, r.buffer, r.layout, r.shape, r.role) for r in rows] == [
        ('box_rows', 'box', 'nrc', (-1, -1, 3), 'box'),
        ('cls_rows', 'cls', 'nrc', (-1, -1, 3), 'cls'),
    ]
    assert [(r.levels, r.sources) for r in rows] == [
        ((8, 16), ('big', 'small')),
        ((8, 16), ('cbig', 'csmall')),
    ]
    x = _x()
    box, cls = _run(path, {'x': x})
    big, small = x * 2, (x * 2).reshape(2, 3, 2, 2, 2, 2).mean(axis=(3, 5))
    cbig, csmall = x + 1, (x + 1).reshape(2, 3, 2, 2, 2, 2).mean(axis=(3, 5))
    assert box.shape == (2, 16 + 4, 3)
    # [batch][H * W][C]: y * W + x within a level, the first level's rows first
    np.testing.assert_allclose(box[:, 4 * 2 + 3], big[:, :, 2, 3], rtol=1e-6)
    np.testing.assert_allclose(box[:, 16 + 1 * 2 + 1], small[:, :, 1, 1], rtol=1e-6)
    np.testing.assert_allclose(cls[:, 4 * 3 + 1], cbig[:, :, 3, 1], rtol=1e-6)
    np.testing.assert_allclose(cls[:, 16 + 1], csmall[:, :, 0, 1], rtol=1e-6)


def test_a_role_in_sigmoid_roles_ends_in_a_sigmoid_and_the_others_stay_raw(tmp_path: Path) -> None:
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    _, plain = _rows_of(tmp_path / 'a', _maps())
    _, with_sigmoid = _rows_of(tmp_path / 'b', _maps(), sigmoid_roles=frozenset({'cls'}))
    x = _x()
    box_a, cls_a = _run(plain, {'x': x})
    box_b, cls_b = _run(with_sigmoid, {'x': x})
    np.testing.assert_array_equal(box_a, box_b)
    np.testing.assert_allclose(cls_b, 1 / (1 + np.exp(-cls_a)), rtol=1e-6)


def test_the_order_of_the_maps_is_the_order_of_the_levels_and_is_recorded(tmp_path: Path) -> None:
    rows, path = _rows_of(tmp_path, _maps(('small', 'big', 'cbig', 'csmall')))
    assert (rows[0].levels, rows[0].sources) == ((16, 8), ('small', 'big'))
    x = _x()
    (box, _) = _run(path, {'x': x})
    np.testing.assert_allclose(
        box[:, 0], (x * 2).reshape(2, 3, 2, 2, 2, 2).mean(axis=(3, 5))[:, :, 0, 0], rtol=1e-6
    )


def test_a_map_that_cannot_be_grouped_into_rows_is_refused(tmp_path: Path) -> None:
    source = _two_levels(tmp_path)
    good = _maps()[0]
    for bad in (
        dataclasses.replace(good, shape=(-1, 3)),
        dataclasses.replace(good, tensor='absent'),
        dataclasses.replace(good, layout='nrc'),
        dataclasses.replace(good, role=''),
        dataclasses.replace(good, layout='nc'),
    ):
        with pytest.raises(onnx_cut.CutError, match='not a four-dimensional nchw or nc output'):
            onnx_cut.outputs_to_rows(source, tmp_path / 'bad.onnx', [bad])
    mixed = [good, dataclasses.replace(_maps()[1], shape=(-1, 5, -1, -1))]
    with pytest.raises(onnx_cut.CutError, match='differ in channels'):
        onnx_cut.outputs_to_rows(source, tmp_path / 'bad.onnx', mixed)


# ------------------------------------------------------------------------------------ uint8 prefix


def test_the_uint8_prefix_equals_the_float_graph_on_pixels_over_255(tmp_path: Path) -> None:
    full = _trunk_and_tail(tmp_path)
    cut_path = tmp_path / 'cut.onnx'
    onnx_cut.extract_cut(full, cut_path, 'x', ['maps'])
    prefixed = uint8_input.add_prefix(cut_path, tmp_path / 'cut.u8.onnx')
    pixels = np.random.default_rng(2).integers(0, 256, (2, 3, 4, 4), dtype=np.uint8)
    (got,) = _run(prefixed, {uint8_input.INPUT_NAME: pixels})
    (want,) = _run(cut_path, {'x': pixels.astype(np.float32) / np.float32(255.0)})
    np.testing.assert_array_equal(got, want)


def test_a_graph_that_is_not_float_in_or_not_named_images_out_is_refused(tmp_path: Path) -> None:
    cut_path = tmp_path / 'cut.onnx'
    onnx_cut.extract_cut(_trunk_and_tail(tmp_path), cut_path, 'x', ['maps'])
    once = uint8_input.add_prefix(cut_path, tmp_path / 'once.onnx')
    with pytest.raises(ValueError, match='one float32 image input'):
        uint8_input.add_prefix(once, tmp_path / 'twice.onnx')
    with pytest.raises(ValueError, match='one uint8 input named images'):
        uint8_input.check_input(cut_path)


# ------------------------------------------------------------------------------------------- YOLO


def _images() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(5)
    blocks = {i: rng.random((1, 3, 8, 8), dtype=np.float32) ** i for i in (1, 2)}
    return {
        f'img{i}': np.kron(b, np.ones((1, 1, SIZE // 8, SIZE // 8), np.float32))
        for i, b in blocks.items()
    }


@pytest.fixture(scope='module', params=['yolo26n', 'yolo11n'])
def converted(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp(request.param)
    pt = _save(_synthetic(f'{request.param}.yaml'), root / f'{request.param}.pt')
    src = yolo.load_pt(pt, 'https://example.test/synthetic.pt')
    folder = root / 'model'
    yolo.convert(src, folder, 'tiny', 1)
    yolo.verify(folder, src, 'tiny', 1, _images())
    return pt, folder, request.param


def test_a_detector_is_cut_at_the_head_convolutions_and_proved_to_carry_the_weights(
    converted, tmp_path: Path
) -> None:
    pt, folder, name = converted
    prepared = yolo_source.prepare(folder, pt, tmp_path, [(SIZE, SIZE)])
    spec = common.load_manifest(folder).spec
    attrs = spec['layers'][-1]['attrs']
    # one flat row buffer per role, the levels' rows one after another, the sources named in level order
    assert [(c.tensor, c.buffer, c.role, c.layout) for c in prepared.cut] == [
        ('box_rows', 'box', 'box', 'nrc'),
        ('cls_rows', 'cls', 'cls', 'nrc'),
    ]
    assert [c.shape for c in prepared.cut] == [
        (-1, -1, 4 * attrs['reg_max']),
        (-1, -1, attrs['nc']),
    ]
    assert all(c.levels == tuple(attrs['strides'][: attrs['nl']]) for c in prepared.cut)
    assert all(len(c.sources) == attrs['nl'] == 3 for c in prepared.cut)
    assert prepared.size == SIZE
    cut = onnx.load(str(prepared.onnx_path))
    assert [o.name for o in cut.graph.output] == [c.tensor for c in prepared.cut]
    assert not {n.op_type for n in cut.graph.node} & onnx_cut.TAIL_OPERATORS
    assert all(onnx_cut.output_description(cut, c.tensor)[0] == 'float32' for c in prepared.cut)
    # the one-to-one head of YOLO26 is the branch the graph runs
    assert (name == 'yolo26n') == any(
        'one2one_cv2' in src for c in prepared.cut for src in c.sources
    )
    assert prepared.onnx_sha256 == sha256_file(prepared.onnx_path)


def test_a_cut_graph_with_one_changed_weight_is_refused_by_the_identity_proof(
    converted, tmp_path: Path
) -> None:
    pt, folder, _ = converted
    prepared = yolo_source.prepare(folder, pt, tmp_path / 'good', [(SIZE, SIZE)])
    model = onnx.load(str(prepared.onnx_path))
    target = next(i for i in model.graph.initializer if i.name.endswith('model.0.conv.weight'))
    changed = numpy_helper.to_array(target) * np.float32(1.5)
    target.CopyFrom(numpy_helper.from_array(changed, target.name))
    bad = tmp_path / 'bad.onnx'
    onnx.save(model, bad)
    spec = common.load_manifest(folder).spec
    with pytest.raises(yolo_source.IdentityError, match='not the weights'):
        yolo_source.prove_identity(bad, list(prepared.cut), folder, spec, prepared.size)


def test_a_head_that_is_not_a_detection_head_has_no_cut(converted, tmp_path: Path) -> None:
    pt, folder, _ = converted
    prepared = yolo_source.prepare(folder, pt, tmp_path, [(SIZE, SIZE)])
    model = onnx.load(str(prepared.onnx_path))
    spec = {'layers': [{'index': 22, 'type': 'DetectV5', 'attrs': {}}]}
    with pytest.raises(onnx_cut.CutError, match='no product route'):
        yolo_source.cut_map(spec, model)


def test_a_tampered_safetensors_is_refused_by_the_identity_proof(converted, tmp_path: Path) -> None:
    pt, folder, _ = converted
    prepared = yolo_source.prepare(folder, pt, tmp_path / 'good', [(SIZE, SIZE)])
    other = tmp_path / 'other'
    other.mkdir()
    from safetensors.numpy import load_file, save_file

    tensors = load_file(str(folder / common.MODEL_FILE))
    name = 'model.0.conv.weight'
    tensors[name] = tensors[name] * np.float32(1.5)
    save_file(tensors, str(other / common.MODEL_FILE))
    spec = common.load_manifest(folder).spec
    with pytest.raises(yolo_source.IdentityError):
        yolo_source.prove_identity(
            prepared.onnx_path, list(prepared.cut), other, spec, prepared.size
        )


def _maps_of(prepared: Any, attrs: dict[str, Any]) -> list[onnx_cut.CutTensor]:
    """The per-level maps the prepared rows were made from."""
    return [
        onnx_cut.CutTensor(
            source,
            source,
            (-1, row.shape[2], -1, -1),
            'float32',
            role=row.role,
            levels=(stride,),
        )
        for row in prepared.cut
        for source, stride in zip(row.sources, row.levels, strict=True)
    ]


@pytest.mark.parametrize('defect', ['levels_swapped', 'transpose_missing', 'sigmoid_missing'])
def test_a_cut_graph_with_the_rows_laid_out_wrongly_is_refused_by_the_identity_proof(
    converted, tmp_path: Path, defect: str
) -> None:
    """Sizes cannot catch these: every variant has the same output shapes as the good graph."""
    pt, folder, _ = converted
    prepared = yolo_source.prepare(folder, pt, tmp_path / 'good', [(SIZE, SIZE)])
    spec = common.load_manifest(folder).spec
    maps = _maps_of(prepared, spec['layers'][-1]['attrs'])
    if defect == 'levels_swapped':
        maps = [m for m in maps if m.role == 'box'][::-1] + [m for m in maps if m.role == 'cls']
    sigmoid = frozenset() if defect == 'sigmoid_missing' else yolo_source.SIGMOID_ROLES
    bad = tmp_path / 'bad.onnx'
    rows = onnx_cut.outputs_to_rows(
        tmp_path / 'good' / 'maps.onnx', bad, maps, sigmoid_roles=sigmoid
    )
    if defect == 'transpose_missing':
        model = onnx.load(str(bad))
        for node in model.graph.node:
            if node.name.endswith('/nhwc/Transpose'):
                node.attribute[0].ints[:] = [0, 1, 2, 3]
        onnx.save(model, bad)
    with pytest.raises(yolo_source.IdentityError, match='not the weights'):
        yolo_source.prove_identity(bad, rows, folder, spec, prepared.size)


@pytest.fixture(scope='module')
def finds_nothing(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, onnx_cut.Prepared]:
    """A detector whose best score on the public photos is under 1e-3, as one trained for two epochs has on a photo
    without its class: the class biases of a synthetic model, 14 lower."""
    root = tmp_path_factory.mktemp('finds_nothing')
    model = _synthetic('yolo26n.yaml')
    head = model.model[-1]
    for branch in (*head.cv3, *head.one2one_cv3):
        branch[-1].bias.data -= 14.0
    pt = _save(model, root / 'weak.pt')
    folder = root / 'model'
    src = yolo.load_pt(pt, 'https://example.test/weak.pt')
    yolo.convert(src, folder, 'weak', 1)
    yolo.verify(folder, src, 'weak', 1, _images())
    return pt, folder, yolo_source.prepare(folder, pt, root / 'work', [(SIZE, SIZE)])


def test_a_detector_that_finds_nothing_on_the_photos_is_proved_by_its_raw_scores(
    finds_nothing: tuple[Path, Path, onnx_cut.Prepared],
) -> None:
    """Found in the release test: a promoted model got no engine because ONNX Runtime's sigmoid rounding (about 1e-7)
    was divided by a best score of about 6e-4, which read as a difference of 2.3e-4."""
    _pt, folder, prepared = finds_nothing
    (rows,) = [c.tensor for c in prepared.cut if c.role == 'cls']
    session = ort.InferenceSession(str(prepared.onnx_path), providers=['CPUExecutionProvider'])
    best = [
        float(session.run([rows], {prepared.input_name: image})[0].max())
        for image in yolo.public_images(SIZE).values()
    ]
    assert max(best) < 1e-3, 'the case under test'
    errors = yolo_source.prove_identity(
        prepared.onnx_path,
        list(prepared.cut),
        folder,
        common.load_manifest(folder).spec,
        prepared.size,
    )
    assert max(errors.values()) < 1e-5


def test_changed_class_weights_are_refused_even_when_the_detector_finds_nothing(
    finds_nothing: tuple[Path, Path, onnx_cut.Prepared], tmp_path: Path
) -> None:
    """Every probability moves by less than 1e-5 here, so a bar on the probabilities themselves would pass this."""
    _pt, folder, prepared = finds_nothing
    model = onnx.load(str(prepared.onnx_path))
    biases = [
        i for i in model.graph.initializer if 'one2one_cv3' in i.name and i.name.endswith('.2.bias')
    ]
    assert biases
    for bias in biases:
        moved = numpy_helper.to_array(bias) + np.float32(0.01)
        bias.CopyFrom(numpy_helper.from_array(moved, bias.name))
    bad = tmp_path / 'bad.onnx'
    onnx.save(model, bad)
    with pytest.raises(yolo_source.IdentityError, match='not the weights'):
        yolo_source.prove_identity(
            bad, list(prepared.cut), folder, common.load_manifest(folder).spec, prepared.size
        )


# The one test that shows an Ultralytics pose export holds the nodes ``cut_map`` names; the roles themselves are
# held without an export by ``test_trt_yolo_roles.py``.
@pytest.mark.export
@pytest.mark.parametrize(
    ('name', 'kpt_shape'), [('yolo26n-pose', (5, 3)), ('yolo11n-pose', (4, 2))]
)
def test_a_pose_export_is_cut_at_box_class_and_keypoint_maps_and_proved(
    tmp_path: Path, name: str, kpt_shape: tuple[int, int]
) -> None:
    model = _synthetic(f'{name}.yaml', kind=PoseModel, task='pose', data_kpt_shape=kpt_shape)
    pt = _save(model, tmp_path / f'{name}.pt')
    src = yolo.load_pt(pt, 'https://example.test/synthetic.pt')
    folder = tmp_path / 'model'
    yolo.convert(src, folder, 'tiny', 1)
    yolo.verify(folder, src, 'tiny', 1, _images())

    prepared = yolo_source.prepare(folder, pt, tmp_path / 'work', [(SIZE, SIZE)])

    assert [(c.tensor, c.role) for c in prepared.cut] == [
        ('box_rows', 'box'),
        ('cls_rows', 'cls'),
        ('kpt_rows', 'kpt'),
    ]
    assert prepared.cut[2].shape == (-1, -1, kpt_shape[0] * kpt_shape[1])
    last = 'one2one_cv4_kpts' if name == 'yolo26n-pose' else 'cv4'
    assert len(prepared.cut[2].sources) == 3
    assert all(f'/{last}.' in source for source in prepared.cut[2].sources)


@pytest.mark.export
@pytest.mark.parametrize('name', ['yolo26n-obb', 'yolo11n-obb'])
def test_an_oriented_export_is_cut_at_box_class_and_angle_maps_and_proved(
    tmp_path: Path, name: str
) -> None:
    model = _synthetic(f'{name}.yaml', kind=OBBModel, task='obb')
    pt = _save(model, tmp_path / f'{name}.pt')
    src = yolo.load_pt(pt, 'https://example.test/synthetic.pt')
    folder = tmp_path / 'model'
    yolo.convert(src, folder, 'tiny', 1)
    yolo.verify(folder, src, 'tiny', 1, _images())

    prepared = yolo_source.prepare(folder, pt, tmp_path / 'work', [(SIZE, SIZE)])

    assert [(c.tensor, c.role) for c in prepared.cut] == [
        ('box_rows', 'box'),
        ('cls_rows', 'cls'),
        ('angle_rows', 'angle'),
    ]
    assert prepared.cut[2].shape == (-1, -1, 1)
    last = 'one2one_cv4' if name == 'yolo26n-obb' else 'cv4'
    assert len(prepared.cut[2].sources) == 3
    assert all(f'/{last}.' in source for source in prepared.cut[2].sources)


@pytest.mark.export
@pytest.mark.parametrize('name', ['yolo26n-seg', 'yolo11n-seg'])
def test_a_segment_export_is_cut_at_its_maps_and_prototypes_and_proved(
    tmp_path: Path, name: str
) -> None:
    model = _synthetic(f'{name}.yaml', kind=SegmentationModel, task='segment')
    pt = _save(model, tmp_path / f'{name}.pt')
    src = yolo.load_pt(pt, 'https://example.test/synthetic.pt')
    folder = tmp_path / 'model'
    yolo.convert(src, folder, 'tiny', 1)
    yolo.verify(folder, src, 'tiny', 1, _images())

    prepared = yolo_source.prepare(folder, pt, tmp_path / 'work', [(SIZE, SIZE)])

    assert [(c.tensor, c.role, c.levels) for c in prepared.cut] == [
        ('box_rows', 'box', (8, 16, 32)),
        ('cls_rows', 'cls', (8, 16, 32)),
        ('coef_rows', 'coef', (8, 16, 32)),
        ('proto_rows', 'proto', (4,)),
    ]
    session = ort.InferenceSession(str(prepared.onnx_path), providers=['CPUExecutionProvider'])
    coefficients, protos = session.run(
        ['coef_rows', 'proto_rows'], {prepared.input_name: _images()['img1']}
    )
    nm = prepared.cut[2].shape[2]
    assert protos.shape == (1, (SIZE // 4) ** 2, nm)
    assert coefficients.shape == (1, sum((SIZE // s) ** 2 for s in (8, 16, 32)), nm)


@pytest.mark.export
@pytest.mark.parametrize('name', ['yolo26n-cls', 'yolo11n-cls'])
def test_a_classifier_export_is_cut_after_its_linear_layer_and_proved(
    tmp_path: Path, name: str
) -> None:
    model = _synthetic(f'{name}.yaml', nc=5, kind=ClassificationModel, task='classify')
    pt = _save(model, tmp_path / f'{name}.pt')
    src = yolo.load_pt(pt, 'https://example.test/synthetic.pt')
    folder = tmp_path / 'model'
    yolo.convert(src, folder, 'tiny', 1)
    yolo.verify(folder, src, 'tiny', 1, _images())

    prepared = yolo_source.prepare(folder, pt, tmp_path / 'work', [(SIZE, SIZE)])

    assert [(c.tensor, c.role, c.shape, c.levels) for c in prepared.cut] == [
        ('logits_rows', 'logits', (-1, 1, 8), (1,))
    ]
    (source,) = prepared.cut[0].sources
    assert source.endswith('/linear/Gemm_output_0')
    session = ort.InferenceSession(str(prepared.onnx_path), providers=['CPUExecutionProvider'])
    (rows,) = session.run(['logits_rows'], {prepared.input_name: _images()['img1']})
    assert rows.shape == (1, 1, 8)
    assert (rows[0, 0, 5:] == -65504.0).all()
