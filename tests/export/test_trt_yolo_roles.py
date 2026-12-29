"""The export cut of a YOLO head as named map roles (``trt/sources/yolo.py``): the pin that keeps the detection and
pose cuts byte for byte, so the engines an install has built keep their ONNX digest, then pose, oriented boxes,
classification and segmentation.

Everything runs on a graph made with ``onnx.helper`` that names its nodes as an Ultralytics export does, with
random weights written both into the graph and into ``model.safetensors``: nothing is exported, and no checkpoint,
photo, TensorRT or GPU is needed.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper
from safetensors.numpy import save_file

from src.utils.http_download import sha256_file


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'export'))

from trt import onnx_cut
from trt.sources import yolo as yolo_source
from weights import common
from weights.reference import ReferenceMismatchError


SIZE = 32
STRIDES = (8, 16, 32)
TRUNK_C = 4
NC = 2
KPT_SHAPE = (2, 3)
NK = 6
NM = 3  # mask coefficients
NPR = 5  # the hidden width of the prototype module, which is not its output width


class _Head:
    """One synthetic model: a three-level trunk and a head of ``kind``, as the descriptor ``model.json`` holds, the
    safetensors tensors of the NumPy forward and the ONNX graph of the same weights."""

    def __init__(self, kind: str, *, prefix: str = '', base: str = '', reg_max: int = 1) -> None:
        self.kind, self.base = kind, base
        self.rng = np.random.default_rng(7)
        self.nodes: list[Any] = []
        self.inits: list[Any] = []
        self.tensors: dict[str, np.ndarray] = {}
        #: The head's maps by role, the ONNX tensor of each level in level order.
        self.maps: dict[str, list[str]] = {}
        layers, levels = [], []
        value, channels = 'images', 3
        for i, stride in enumerate((8, 2, 2)):
            desc, value = self._conv(
                f'model.{i}', f'{base}/model.{i}', value, (channels, TRUNK_C, stride), act=True
            )
            layers.append({'index': i, 'from': -1, **desc})
            levels.append(value)
            channels = TRUNK_C
        self.attrs: dict[str, Any] = {
            'nc': NC,
            'nl': len(STRIDES),
            'reg_max': reg_max,
            'strides': list(STRIDES),
            'box_branch': f'{prefix}cv2',
            'cls_branch': f'{prefix}cv3',
        }
        children: dict[str, Any] = {}
        self._branch(children, f'{prefix}cv2', levels, 4 * reg_max, 'box')
        self._branch(children, f'{prefix}cv3', levels, NC, 'cls')
        if kind == 'Pose':
            self.attrs.update(
                kpt_shape=list(KPT_SHAPE),
                kpt_branch=f'{prefix}cv4',
                kpt_tail=None,
                kpt_form='scaled',
            )
            self._branch(children, f'{prefix}cv4', levels, NK, 'kpt')
        elif kind == 'Pose26':
            self.attrs.update(
                kpt_shape=list(KPT_SHAPE),
                kpt_branch=f'{prefix}cv4',
                kpt_tail=f'{prefix}cv4_kpts',
                kpt_form='plain',
            )
            hidden = self._branch(children, f'{prefix}cv4', levels, 5, None, act=True)
            self._branch(children, f'{prefix}cv4_kpts', hidden, NK, 'kpt', channels=5)
        elif kind in ('OBB', 'OBB26'):
            self.attrs.update(
                ne=1,
                angle_branch=f'{prefix}cv4',
                angle='raw' if kind == 'OBB26' else 'sigmoid_shifted',
            )
            self._branch(children, f'{prefix}cv4', levels, 1, 'angle')
        elif kind in ('Segment', 'Segment26'):
            self.attrs.update(nm=NM, npr=NPR, mask_branch=f'{prefix}cv4')
            self._branch(children, f'{prefix}cv4', levels, NM, 'coef')
            self._prototypes(children, levels[0])
        layers.append(
            {'index': 3, 'from': [0, 1, 2], 'type': kind, 'attrs': self.attrs, 'children': children}
        )
        self.spec: dict[str, Any] = {
            'layers': layers,
            'postprocess': {'kind': 'topk', 'max_det': 4},
        }

    def _prototypes(self, children: dict[str, Any], source: str) -> None:
        """``Proto`` over the first level: a convolution, a 2x transposed convolution and two convolutions, the last
        of which ends in its activation, as ``Conv`` does."""
        scope = f'{self.base}/model.3/proto'
        cv1, value = self._conv(
            'model.3.proto.cv1', f'{scope}/cv1', source, (TRUNK_C, NPR, 1), act=True
        )
        weight = (self.rng.standard_normal((NPR, NPR, 2, 2)) / np.sqrt(NPR)).astype(np.float32)
        bias = (self.rng.standard_normal(NPR) * 0.1).astype(np.float32)
        for suffix, array in (('weight', weight), ('bias', bias)):
            self.tensors[f'model.3.proto.upsample.{suffix}'] = array
            self.inits.append(numpy_helper.from_array(array, f'model.3.proto.upsample.{suffix}'))
        doubled = f'{scope}/upsample/ConvTranspose_output_0'
        self.nodes.append(
            helper.make_node(
                'ConvTranspose',
                [value, 'model.3.proto.upsample.weight', 'model.3.proto.upsample.bias'],
                [doubled],
                name=f'{scope}/upsample/ConvTranspose',
                kernel_shape=[2, 2],
                strides=[2, 2],
            )
        )
        cv2, value = self._conv(
            'model.3.proto.cv2', f'{scope}/cv2', doubled, (NPR, NPR, 1), act=True
        )
        cv3, self.proto = self._conv(
            'model.3.proto.cv3', f'{scope}/cv3', value, (NPR, NM, 1), act=True
        )
        upsample = {
            'type': 'ConvTranspose2d',
            'attrs': {'c1': NPR, 'c2': NPR, 'k': [2, 2], 's': [2, 2], 'p': [0, 0]},
        }
        children['proto'] = {
            'type': 'Proto',
            'attrs': {},
            'children': {'cv1': cv1, 'upsample': upsample, 'cv2': cv2, 'cv3': cv3},
        }

    def _conv(
        self,
        key: str,
        scope: str,
        value: str,
        shape: tuple[int, int, int],
        *,
        act: bool,
    ) -> tuple[dict[str, Any], str]:
        """A 1x1 ``Conv`` (with SiLU) or plain ``Conv2d``: its descriptor and the ONNX tensor it ends in."""
        c1, c2, stride = shape
        weight_key = f'{key}.conv' if act else key
        weight = (self.rng.standard_normal((c2, c1, 1, 1)) / np.sqrt(c1)).astype(np.float32)
        bias = (self.rng.standard_normal(c2) * 0.1).astype(np.float32)
        for suffix, array in (('weight', weight), ('bias', bias)):
            self.tensors[f'{weight_key}.{suffix}'] = array
            self.inits.append(numpy_helper.from_array(array, f'{weight_key}.{suffix}'))
        out = f'{scope}/conv/Conv_output_0' if act else f'{scope}/Conv_output_0'
        self.nodes.append(
            helper.make_node(
                'Conv',
                [value, f'{weight_key}.weight', f'{weight_key}.bias'],
                [out],
                name=out.removesuffix('_output_0'),
                kernel_shape=[1, 1],
                strides=[stride, stride],
                pads=[0, 0, 0, 0],
            )
        )
        desc: dict[str, Any] = {
            'type': 'Conv' if act else 'Conv2d',
            'attrs': {'c1': c1, 'c2': c2, 'k': [1, 1], 's': [stride, stride], 'p': [0, 0], 'g': 1},
        }
        if act:
            desc['attrs']['act'] = 'silu'
            squashed, activated = f'{scope}/act/Sigmoid_output_0', f'{scope}/act/Mul_output_0'
            self.nodes.append(
                helper.make_node('Sigmoid', [out], [squashed], name=f'{scope}/act/Sigmoid')
            )
            self.nodes.append(
                helper.make_node('Mul', [out, squashed], [activated], name=f'{scope}/act/Mul')
            )
            out = activated
        return desc, out

    def _branch(
        self,
        children: dict[str, Any],
        name: str,
        sources: list[str],
        c2: int,
        role: str | None,
        *,
        act: bool = False,
        channels: int = TRUNK_C,
    ) -> list[str]:
        """One convolution per level under ``model.3.<name>``; its outputs are the maps of ``role``."""
        levels, out = {}, []
        for level, source in enumerate(sources):
            desc, value = self._conv(
                f'model.3.{name}.{level}',
                f'{self.base}/model.3/{name}.{level}',
                source,
                (channels, c2, 1),
                act=act,
            )
            levels[str(level)] = desc
            out.append(value)
        children[name] = {'type': 'Sequential', 'attrs': {}, 'children': levels}
        if role is not None:
            self.maps[role] = out
        return out

    def write_onnx(self, path: Path) -> Path:
        """The full graph: the maps flattened and joined by a tail outside the branches, as an export's decode
        reads them. ``output0`` is ``[B, C of box + cls + kpt, anchors]``."""
        nodes, inits, joined = list(self.nodes), list(self.inits), []
        widths = []
        for role, maps in self.maps.items():
            width = int(self.tensors[f'{self._branch_of(role)}.0.weight'].shape[0])
            widths.append(width)
            inits.append(
                numpy_helper.from_array(np.array([0, width, -1], np.int64), f'{role}/shape')
            )
            flat = [f'{self.base}/model.3/Reshape_{role}_{i}' for i in range(len(maps))]
            for value, name in zip(maps, flat, strict=True):
                nodes.append(
                    helper.make_node('Reshape', [value, f'{role}/shape'], [name], name=name)
                )
            name = f'{self.base}/model.3/Concat_{role}'
            nodes.append(helper.make_node('Concat', flat, [name], name=name, axis=2))
            joined.append(name)
        nodes.append(
            helper.make_node(
                'Concat', joined, ['output0'], name=f'{self.base}/model.3/Concat', axis=1
            )
        )
        outputs = [
            helper.make_tensor_value_info(
                'output0', TensorProto.FLOAT, ['batch', sum(widths), 'anchors']
            )
        ]
        if self.kind in ('Segment', 'Segment26'):
            # the prototypes are a second output of an export, read outside their module
            nodes.append(
                helper.make_node(
                    'Identity', [self.proto], ['output1'], name=f'{self.base}/model.3/Identity'
                )
            )
            outputs.append(
                helper.make_tensor_value_info(
                    'output1', TensorProto.FLOAT, ['batch', NM, 'mh', 'mw']
                )
            )
        graph = helper.make_graph(
            nodes,
            'synthetic',
            [helper.make_tensor_value_info('images', TensorProto.FLOAT, ['batch', 3, 'h', 'w'])],
            outputs,
            inits,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)])
        onnx.checker.check_model(model)
        onnx.save(model, path)
        return path

    def _branch_of(self, role: str) -> str:
        if role == 'kpt':
            return f'model.3.{self.attrs["kpt_tail"] or self.attrs["kpt_branch"]}'
        if role == 'coef':
            return f'model.3.{self.attrs["mask_branch"]}'
        return f'model.3.{self.attrs[f"{role}_branch"]}'

    def write_model(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        save_file(self.tensors, str(folder / common.MODEL_FILE))
        return folder


#: The pose heads of the two families: YOLO11 (one branch, one-to-many) and YOLO26 (a trunk, a 1x1 tail,
#: one-to-one).
POSE_HEADS = [('Pose', ''), ('Pose26', 'one2one_')]
#: The oriented-box heads of the two families, whose angle map YOLO11 shifts and YOLO26 serves raw.
OBB_HEADS = [('OBB', ''), ('OBB26', 'one2one_')]


@pytest.fixture(autouse=True)
def _made_up_photos(monkeypatch: pytest.MonkeyPatch) -> None:
    """The identity proof runs on the converters' two public photos; two arrays of noise say the same here."""
    rng = np.random.default_rng(11)
    images = {name: rng.random((1, 3, SIZE, SIZE), dtype=np.float32) for name in ('one', 'two')}
    monkeypatch.setattr(yolo_source.yolo, 'public_images', lambda _size: images)


def _prepare(
    head: _Head, task: str, root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[onnx_cut.Prepared, Path, Path]:
    """``prepare`` on the synthetic graph given as its own ONNX source (a supplied ``.onnx`` is not exported)."""
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = head.write_onnx(root / 'source.onnx')
    folder = head.write_model(root / 'model')
    manifest = SimpleNamespace(task=task, input_shape=[1, 3, SIZE, SIZE], spec=head.spec)
    monkeypatch.setattr(yolo_source.common, 'require_loadable', lambda _folder: manifest)
    work = root / 'work'
    return yolo_source.prepare(folder, checkpoint, work, [(SIZE, SIZE)]), folder, checkpoint


def _run(path: Path, names: list[str], images: np.ndarray) -> list[np.ndarray]:
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    return session.run(names, {'images': images})


def _literal_cuts(head: _Head, roles: dict[str, int]) -> list[onnx_cut.CutTensor]:
    """The cut list written out: per role in ``roles`` (its channels), level after level."""
    return [
        onnx_cut.CutTensor(
            tensor,
            f'{role}.{level}',
            (-1, channels, -1, -1),
            'float32',
            role=role,
            levels=(STRIDES[level],),
        )
        for role, channels in roles.items()
        for level, tensor in enumerate(head.maps[role])
    ]


# ------------------------------------------------------------------------- the pin: detection and pose


def _cut_as_first_written(spec: dict[str, Any], base: str) -> list[tuple[str, str, int, str, int]]:
    """The cut rule of the two tasks that have engines, written out: box maps level by level, then class maps, then
    a pose head's key-point maps (YOLO26's from its 1x1 tail), each the last convolution of its branch.
    ``(tensor, buffer, channels, role, stride)``."""
    head = spec['layers'][-1]
    attrs = head['attrs']
    branches = [
        ('box', attrs['box_branch'], 4 * attrs['reg_max']),
        ('cls', attrs['cls_branch'], attrs['nc']),
    ]
    if head['type'] in ('Pose', 'Pose26'):
        count, dims = attrs['kpt_shape']
        branches.append(('kpt', attrs['kpt_tail'] or attrs['kpt_branch'], count * dims))
    out = []
    for kind, branch, channels in branches:
        for level in range(attrs['nl']):
            tensor = f'{base}/model.{head["index"]}/{branch}.{level}/Conv_output_0'
            out.append((tensor, f'{kind}.{level}', channels, kind, int(attrs['strides'][level])))
    return out


@pytest.mark.parametrize(
    ('kind', 'prefix', 'base', 'reg_max'),
    [
        ('Detect', '', '', 2),
        ('Detect', 'one2one_', '', 1),
        ('Detect', 'one2one_', '/model', 1),
        ('Pose', '', '', 2),
        ('Pose26', 'one2one_', '', 1),
    ],
    ids=['yolo11', 'yolo26', 'yolo26-wrapped', 'yolo11-pose', 'yolo26-pose'],
)
def test_the_detection_cut_is_byte_for_byte_what_it_was_before_the_roles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    prefix: str,
    base: str,
    reg_max: int,
) -> None:
    head = _Head(kind, prefix=prefix, base=base, reg_max=reg_max)
    old = [
        onnx_cut.CutTensor(
            tensor, buffer, (-1, channels, -1, -1), 'float32', role=role, levels=(stride,)
        )
        for tensor, buffer, channels, role, stride in _cut_as_first_written(head.spec, base)
    ]
    full = head.write_onnx(tmp_path / 'full.onnx')
    onnx_cut.extract_cut(full, tmp_path / 'old_maps.onnx', 'images', [c.tensor for c in old])
    old_rows = onnx_cut.outputs_to_rows(
        tmp_path / 'old_maps.onnx', tmp_path / 'old_cut.onnx', old, sigmoid_roles=frozenset({'cls'})
    )

    assert yolo_source.cut_map(head.spec, onnx.load(str(full))) == old
    task = 'detect' if kind == 'Detect' else 'pose'
    prepared, _, _ = _prepare(head, task, tmp_path / 'new', monkeypatch)

    assert prepared.onnx_path.read_bytes() == (tmp_path / 'old_cut.onnx').read_bytes()
    assert prepared.onnx_sha256 == sha256_file(tmp_path / 'old_cut.onnx')
    assert prepared.cut == tuple(old_rows)


# ------------------------------------------------------------------------------------------------ pose


@pytest.mark.parametrize(('kind', 'prefix'), POSE_HEADS)
def test_a_pose_head_is_cut_at_its_box_class_and_keypoint_maps(
    tmp_path: Path, kind: str, prefix: str
) -> None:
    head = _Head(kind, prefix=prefix)
    model = onnx.load(str(head.write_onnx(tmp_path / 'full.onnx')))

    cuts = yolo_source.cut_map(head.spec, model)

    assert cuts == _literal_cuts(head, {'box': 4, 'cls': NC, 'kpt': NK})
    # the key points leave the last convolution: YOLO26's 1x1 tail, not the trunk before it
    last = 'cv4_kpts' if kind == 'Pose26' else 'cv4'
    assert [c.tensor for c in cuts if c.role == 'kpt'] == [
        f'/model.3/{prefix}{last}.{level}/Conv_output_0' for level in range(3)
    ]


@pytest.mark.parametrize(('kind', 'prefix'), POSE_HEADS)
def test_a_pose_model_is_prepared_with_the_raw_keypoints_as_a_third_buffer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, prefix: str
) -> None:
    head = _Head(kind, prefix=prefix)

    prepared, _, full = _prepare(head, 'pose', tmp_path, monkeypatch)

    assert [(c.tensor, c.role, c.layout, c.shape, c.levels) for c in prepared.cut] == [
        ('box_rows', 'box', 'nrc', (-1, -1, 4), STRIDES),
        ('cls_rows', 'cls', 'nrc', (-1, -1, NC), STRIDES),
        ('kpt_rows', 'kpt', 'nrc', (-1, -1, NK), STRIDES),
    ]
    assert prepared.cut[2].sources == tuple(head.maps['kpt'])
    # the rows the build holds a kpt engine output to: the cells of the three levels
    assert yolo_source.output_rows(prepared, prepared.cut[2], (SIZE, SIZE)) == 16 + 4 + 1
    images = np.random.default_rng(13).random((2, 3, SIZE, SIZE), dtype=np.float32)
    (rows,) = _run(prepared.onnx_path, ['kpt_rows'], images)
    (served,) = _run(full, ['output0'], images)
    # no sigmoid and no decode in the buffer: the engine's kernel applies both
    assert rows.shape == (2, 16 + 4 + 1, NK)
    np.testing.assert_array_equal(rows, served[:, 4 + NC :].transpose(0, 2, 1))


def _rows_by_hand(head: _Head, root: Path) -> tuple[Path, list[onnx_cut.CutTensor]]:
    """The three-role cut made with the generic graph tools alone, without ``cut_map``."""
    maps = _literal_cuts(head, {'box': 4, 'cls': NC, 'kpt': NK})
    full = head.write_onnx(root / 'full.onnx')
    onnx_cut.extract_cut(full, root / 'maps.onnx', 'images', [c.tensor for c in maps])
    rows = onnx_cut.outputs_to_rows(
        root / 'maps.onnx', root / 'cut.onnx', maps, sigmoid_roles=frozenset({'cls'})
    )
    return root / 'cut.onnx', rows


@pytest.mark.parametrize(('kind', 'prefix'), POSE_HEADS)
def test_the_identity_proof_compares_each_buffer_with_its_own_map(
    tmp_path: Path, kind: str, prefix: str
) -> None:
    head = _Head(kind, prefix=prefix)
    cut, rows = _rows_by_hand(head, tmp_path)

    errors = yolo_source.prove_identity(
        cut, rows, head.write_model(tmp_path / 'model'), head.spec, SIZE
    )

    assert sorted(errors) == [
        f'{photo}.{role}' for photo in ('one', 'two') for role in ('box', 'cls', 'kpt')
    ]
    assert max(errors.values()) < 1e-5


@pytest.mark.parametrize(('kind', 'prefix'), POSE_HEADS)
def test_the_identity_proof_refuses_a_keypoint_map_of_other_weights(
    tmp_path: Path, kind: str, prefix: str
) -> None:
    head = _Head(kind, prefix=prefix)
    cut, rows = _rows_by_hand(head, tmp_path)
    last = 'cv4_kpts' if kind == 'Pose26' else 'cv4'
    name = f'model.3.{prefix}{last}.1.bias'
    head.tensors[name] = head.tensors[name] + np.float32(0.05)

    with pytest.raises(yolo_source.IdentityError, match='above rtol') as refused:
        yolo_source.prove_identity(cut, rows, head.write_model(tmp_path / 'other'), head.spec, SIZE)

    # the key points alone differ, and they are the buffer the refusal names
    assert 'one.kpt' in str(refused.value)
    assert 'one.cls' not in str(refused.value)
    assert 'one.box' not in str(refused.value)


# ------------------------------------------------------------------------------------- oriented boxes


@pytest.mark.parametrize(('kind', 'prefix'), OBB_HEADS)
def test_an_oriented_head_is_cut_at_its_box_class_and_angle_maps(
    tmp_path: Path, kind: str, prefix: str
) -> None:
    head = _Head(kind, prefix=prefix)
    model = onnx.load(str(head.write_onnx(tmp_path / 'full.onnx')))

    cuts = yolo_source.cut_map(head.spec, model)

    assert cuts == _literal_cuts(head, {'box': 4, 'cls': NC, 'angle': 1})
    assert [c.tensor for c in cuts if c.role == 'angle'] == [
        f'/model.3/{prefix}cv4.{level}/Conv_output_0' for level in range(3)
    ]


@pytest.mark.parametrize(('kind', 'prefix'), OBB_HEADS)
def test_an_oriented_model_is_prepared_with_the_raw_angles_as_a_third_buffer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, prefix: str
) -> None:
    head = _Head(kind, prefix=prefix)

    prepared, _, full = _prepare(head, 'obb', tmp_path, monkeypatch)

    assert [(c.tensor, c.role, c.layout, c.shape, c.levels) for c in prepared.cut] == [
        ('box_rows', 'box', 'nrc', (-1, -1, 4), STRIDES),
        ('cls_rows', 'cls', 'nrc', (-1, -1, NC), STRIDES),
        ('angle_rows', 'angle', 'nrc', (-1, -1, 1), STRIDES),
    ]
    assert prepared.cut[2].sources == tuple(head.maps['angle'])
    assert yolo_source.output_rows(prepared, prepared.cut[2], (SIZE, SIZE)) == 16 + 4 + 1
    images = np.random.default_rng(13).random((2, 3, SIZE, SIZE), dtype=np.float32)
    (rows,) = _run(prepared.onnx_path, ['angle_rows'], images)
    (served,) = _run(full, ['output0'], images)
    # neither the sigmoid nor the shift of the head is in the buffer: the engine's decode applies the model's form
    assert rows.shape == (2, 16 + 4 + 1, 1)
    np.testing.assert_array_equal(rows, served[:, 4 + NC :].transpose(0, 2, 1))


def _angle_rows_by_hand(head: _Head, root: Path) -> tuple[Path, list[onnx_cut.CutTensor]]:
    """The three-role cut of an oriented head made with the generic graph tools alone."""
    maps = _literal_cuts(head, {'box': 4, 'cls': NC, 'angle': 1})
    full = head.write_onnx(root / 'full.onnx')
    onnx_cut.extract_cut(full, root / 'maps.onnx', 'images', [c.tensor for c in maps])
    rows = onnx_cut.outputs_to_rows(
        root / 'maps.onnx', root / 'cut.onnx', maps, sigmoid_roles=frozenset({'cls'})
    )
    return root / 'cut.onnx', rows


@pytest.mark.parametrize(('kind', 'prefix'), OBB_HEADS)
def test_the_identity_proof_compares_the_angle_buffer_with_the_branch_before_the_shift(
    tmp_path: Path, kind: str, prefix: str
) -> None:
    head = _Head(kind, prefix=prefix)
    cut, rows = _angle_rows_by_hand(head, tmp_path)
    folder = head.write_model(tmp_path / 'model')

    errors = yolo_source.prove_identity(cut, rows, folder, head.spec, SIZE)

    assert sorted(errors) == [
        f'{photo}.{role}' for photo in ('one', 'two') for role in ('angle', 'box', 'cls')
    ]
    assert max(errors.values()) < 1e-5

    # a graph that hands over OBB's shifted angle would have the shift applied twice by the decode
    model = onnx.load(str(cut))
    (node,) = [n for n in model.graph.node if 'angle_rows' in n.output]
    node.output[0] = 'unshifted'
    model.graph.initializer.extend(
        numpy_helper.from_array(np.array(value, np.float32), name)
        for name, value in (('quarter', 0.25), ('pi', np.pi))
    )
    model.graph.node.extend(
        [
            helper.make_node('Sigmoid', ['unshifted'], ['squashed']),
            helper.make_node('Sub', ['squashed', 'quarter'], ['moved']),
            helper.make_node('Mul', ['moved', 'pi'], ['angle_rows']),
        ]
    )
    shifted = tmp_path / 'shifted.onnx'
    onnx.save(model, shifted)
    with pytest.raises(yolo_source.IdentityError, match='above rtol') as refused:
        yolo_source.prove_identity(shifted, rows, folder, head.spec, SIZE)
    assert 'one.angle' in str(refused.value)
    assert 'one.box' not in str(refused.value)


@pytest.mark.parametrize(('kind', 'prefix'), OBB_HEADS)
def test_the_identity_proof_refuses_an_angle_map_of_other_weights(
    tmp_path: Path, kind: str, prefix: str
) -> None:
    head = _Head(kind, prefix=prefix)
    cut, rows = _angle_rows_by_hand(head, tmp_path)
    name = f'model.3.{prefix}cv4.1.bias'
    head.tensors[name] = head.tensors[name] + np.float32(0.05)

    with pytest.raises(yolo_source.IdentityError, match='above rtol') as refused:
        yolo_source.prove_identity(cut, rows, head.write_model(tmp_path / 'other'), head.spec, SIZE)

    assert 'one.angle' in str(refused.value)
    assert 'one.cls' not in str(refused.value)


def test_the_angle_maps_alone_have_the_wider_bar() -> None:
    clean = {
        f'{photo}.{role}': np.ones(4, np.float32)
        for photo in ('one', 'two')
        for role in ('angle', 'box')
    }

    def off(name: str, by: float) -> dict[str, np.ndarray]:
        return {**clean, name: clean[name] * np.float32(1 + by)}

    # the float32 rounding of a real angle branch
    held = yolo_source._held_to_bars(clean, off('one.angle', 3e-4))
    assert held['one.angle'] > 1e-4
    with pytest.raises(ReferenceMismatchError, match=r'two\.box'):
        yolo_source._held_to_bars(clean, off('two.box', 3e-4))
    with pytest.raises(ReferenceMismatchError, match=r'one\.angle'):
        yolo_source._held_to_bars(clean, off('one.angle', 1e-3))


# -------------------------------------------------------------------------------------------- segmentation


#: The segmentation heads of the two families: YOLO11 (one-to-many) and YOLO26 (one-to-one).
SEGMENT_HEADS = [('Segment', ''), ('Segment26', 'one2one_')]
PROTO_STRIDE = 4  # the prototypes are twice the size of the stride 8 level
CELLS = (SIZE // PROTO_STRIDE) ** 2


def _segment_maps(head: _Head, proto: str | None = None) -> list[onnx_cut.CutTensor]:
    """The cut of a segmentation head written out: the maps level by level, then the prototypes (``proto``: another
    tensor than the module's output)."""
    return [
        *_literal_cuts(head, {'box': 4, 'cls': NC, 'coef': NM}),
        onnx_cut.CutTensor(
            proto or head.proto,
            'proto.0',
            (-1, NM, -1, -1),
            'float32',
            role='proto',
            levels=(PROTO_STRIDE,),
        ),
    ]


@pytest.mark.parametrize(('kind', 'prefix'), SEGMENT_HEADS)
def test_a_segment_head_is_cut_at_its_maps_and_its_prototypes(
    tmp_path: Path, kind: str, prefix: str
) -> None:
    head = _Head(kind, prefix=prefix)
    model = onnx.load(str(head.write_onnx(tmp_path / 'full.onnx')))

    cuts = yolo_source.cut_map(head.spec, model)

    assert cuts == _segment_maps(head)
    assert [c.tensor for c in cuts if c.role == 'coef'] == [
        f'/model.3/{prefix}cv4.{level}/Conv_output_0' for level in range(3)
    ]
    # the prototypes leave the module after its last activation, not at its last convolution
    assert cuts[-1].tensor == '/model.3/proto/cv3/act/Mul_output_0'


@pytest.mark.parametrize(('kind', 'prefix'), SEGMENT_HEADS)
def test_a_segment_model_is_prepared_with_coefficient_rows_and_prototype_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, prefix: str
) -> None:
    head = _Head(kind, prefix=prefix)

    prepared, _, full = _prepare(head, 'segment', tmp_path, monkeypatch)

    assert [(c.tensor, c.role, c.layout, c.shape, c.levels) for c in prepared.cut] == [
        ('box_rows', 'box', 'nrc', (-1, -1, 4), STRIDES),
        ('cls_rows', 'cls', 'nrc', (-1, -1, NC), STRIDES),
        ('coef_rows', 'coef', 'nrc', (-1, -1, NM), STRIDES),
        ('proto_rows', 'proto', 'nrc', (-1, -1, NM), (PROTO_STRIDE,)),
    ]
    rows_of = yolo_source.output_rows
    assert rows_of(prepared, prepared.cut[2], (SIZE, SIZE)) == rows_of(
        prepared, prepared.cut[0], (SIZE, SIZE)
    )
    assert rows_of(prepared, prepared.cut[3], (SIZE, SIZE)) == CELLS
    images = np.random.default_rng(13).random((2, 3, SIZE, SIZE), dtype=np.float32)
    coefficients, protos = _run(prepared.onnx_path, ['coef_rows', 'proto_rows'], images)
    served, maps = _run(full, ['output0', 'output1'], images)
    assert protos.shape == (2, CELLS, NM)
    np.testing.assert_array_equal(coefficients, served[:, 4 + NC :].transpose(0, 2, 1))
    np.testing.assert_array_equal(protos, maps.reshape(2, NM, CELLS).transpose(0, 2, 1))


def _segment_rows_by_hand(
    head: _Head, root: Path, proto: str | None = None
) -> tuple[Path, list[onnx_cut.CutTensor]]:
    """The four-role cut made with the generic graph tools alone."""
    maps = _segment_maps(head, proto)
    full = head.write_onnx(root / 'full.onnx')
    onnx_cut.extract_cut(full, root / 'maps.onnx', 'images', [c.tensor for c in maps])
    rows = onnx_cut.outputs_to_rows(
        root / 'maps.onnx', root / 'cut.onnx', maps, sigmoid_roles=frozenset({'cls'})
    )
    return root / 'cut.onnx', rows


@pytest.mark.parametrize(('kind', 'prefix'), SEGMENT_HEADS)
def test_the_identity_proof_compares_the_coefficients_and_the_prototypes(
    tmp_path: Path, kind: str, prefix: str
) -> None:
    head = _Head(kind, prefix=prefix)
    cut, rows = _segment_rows_by_hand(head, tmp_path)

    errors = yolo_source.prove_identity(
        cut, rows, head.write_model(tmp_path / 'model'), head.spec, SIZE
    )

    assert sorted(errors) == [
        f'{photo}.{role}' for photo in ('one', 'two') for role in ('box', 'cls', 'coef', 'proto')
    ]
    assert max(errors.values()) < 1e-5


@pytest.mark.parametrize(('kind', 'prefix'), SEGMENT_HEADS)
def test_the_identity_proof_refuses_prototypes_taken_before_their_activation(
    tmp_path: Path, kind: str, prefix: str
) -> None:
    head = _Head(kind, prefix=prefix)
    cut, rows = _segment_rows_by_hand(head, tmp_path, '/model.3/proto/cv3/conv/Conv_output_0')

    with pytest.raises(yolo_source.IdentityError, match='above rtol') as refused:
        yolo_source.prove_identity(cut, rows, head.write_model(tmp_path / 'model'), head.spec, SIZE)

    assert 'one.proto' in str(refused.value)
    assert 'one.coef' not in str(refused.value)


# ------------------------------------------------------------------------------------------ classification


C_HIDDEN = 8
PADDING = -65504.0  # the lowest finite FP16 value


class _Classifier(_Head):
    """A synthetic classifier of ``nc`` classes: a trunk convolution, then ``Classify``'s convolution, global
    average pool, linear layer and softmax, with the node names of an Ultralytics export."""

    def __init__(self, nc: int) -> None:
        self.kind, self.base, self.nc = 'Classify', '', nc
        self.rng = np.random.default_rng(7)
        self.nodes, self.inits, self.tensors, self.maps = [], [], {}, {}
        trunk, value = self._conv('model.0', '/model.0', 'images', (3, TRUNK_C, 8), act=True)
        hidden, value = self._conv(
            'model.1.conv', '/model.1/conv', value, (TRUNK_C, C_HIDDEN, 1), act=True
        )
        weight = (self.rng.standard_normal((nc, C_HIDDEN)) / np.sqrt(C_HIDDEN)).astype(np.float32)
        bias = (self.rng.standard_normal(nc) * 0.1).astype(np.float32)
        for suffix, array in (('weight', weight), ('bias', bias)):
            self.tensors[f'model.1.linear.{suffix}'] = array
            self.inits.append(numpy_helper.from_array(array, f'model.1.linear.{suffix}'))
        self.logits = '/model.1/linear/Gemm_output_0'
        self.nodes += [
            helper.make_node(
                'GlobalAveragePool',
                [value],
                ['/model.1/pool/GlobalAveragePool_output_0'],
                name='/model.1/pool/GlobalAveragePool',
            ),
            helper.make_node(
                'Flatten',
                ['/model.1/pool/GlobalAveragePool_output_0'],
                ['/model.1/Flatten_output_0'],
                name='/model.1/Flatten',
                axis=1,
            ),
            helper.make_node(
                'Gemm',
                ['/model.1/Flatten_output_0', 'model.1.linear.weight', 'model.1.linear.bias'],
                [self.logits],
                name='/model.1/linear/Gemm',
                transB=1,
            ),
            helper.make_node(
                'Softmax', [self.logits], ['output0'], name='/model.1/Softmax', axis=1
            ),
        ]
        linear = {'type': 'Linear', 'attrs': {'in_features': C_HIDDEN, 'out_features': nc}}
        head = {
            'index': 1,
            'from': -1,
            'type': 'Classify',
            'attrs': {'nc': nc, 'c_hidden': C_HIDDEN},
            'children': {'conv': hidden, 'linear': linear},
        }
        self.spec = {
            'layers': [{'index': 0, 'from': -1, **trunk}, head],
            'postprocess': {'kind': 'softmax'},
        }

    def write_onnx(self, path: Path) -> Path:
        graph = helper.make_graph(
            self.nodes,
            'synthetic-classifier',
            [helper.make_tensor_value_info('images', TensorProto.FLOAT, ['batch', 3, 'h', 'w'])],
            [helper.make_tensor_value_info('output0', TensorProto.FLOAT, ['batch', self.nc])],
            self.inits,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)])
        onnx.checker.check_model(model)
        onnx.save(model, path)
        return path


def _logits_cut(head: _Classifier) -> onnx_cut.CutTensor:
    return onnx_cut.CutTensor(
        head.logits,
        'logits',
        (-1, head.nc),
        'float32',
        layout='nc',
        role='logits',
        levels=(1,),
    )


def test_a_classify_head_is_cut_after_its_linear_layer(tmp_path: Path) -> None:
    head = _Classifier(5)
    model = onnx.load(str(head.write_onnx(tmp_path / 'full.onnx')))

    assert yolo_source.cut_map(head.spec, model) == [_logits_cut(head)]


@pytest.mark.parametrize(('nc', 'padded'), [(5, 8), (8, 8)])
def test_a_classifier_is_prepared_with_one_row_of_padded_logits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nc: int, padded: int
) -> None:
    head = _Classifier(nc)

    prepared, _, full = _prepare(head, 'classify', tmp_path, monkeypatch)

    assert [(c.tensor, c.role, c.layout, c.shape, c.levels) for c in prepared.cut] == [
        ('logits_rows', 'logits', 'nrc', (-1, 1, padded), (1,))
    ]
    assert prepared.cut[0].sources == (head.logits,)
    assert yolo_source.output_rows(prepared, prepared.cut[0], (SIZE, SIZE)) == 1
    images = np.random.default_rng(13).random((2, 3, SIZE, SIZE), dtype=np.float32)
    (rows,) = _run(prepared.onnx_path, ['logits_rows'], images)
    (served,) = _run(full, ['output0'], images)
    assert rows.shape == (2, 1, padded)
    assert (rows[:, 0, nc:] == PADDING).all()
    # the softmax of the tail over the padded row: the model's probabilities, and none for the padding
    shifted = np.exp(rows[:, 0] - rows[:, 0].max(axis=1, keepdims=True))
    probabilities = shifted / shifted.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(probabilities[:, :nc], served, rtol=1e-6)
    assert (probabilities[:, nc:] == 0).all()


def _logit_rows_by_hand(
    head: _Classifier, root: Path, padding: float = PADDING
) -> tuple[Path, list[onnx_cut.CutTensor]]:
    """The one-row cut made with the generic graph tools alone, without ``cut_map``."""
    full = head.write_onnx(root / 'full.onnx')
    onnx_cut.extract_cut(full, root / 'maps.onnx', 'images', [head.logits])
    rows = onnx_cut.outputs_to_rows(
        root / 'maps.onnx',
        root / 'cut.onnx',
        [_logits_cut(head)],
        row_padding={'logits': (8, padding)},
    )
    return root / 'cut.onnx', rows


@pytest.mark.parametrize('row_padding', [None, {}, {'logits': (4, PADDING)}])
def test_a_row_of_logits_without_a_width_that_holds_it_is_refused(
    tmp_path: Path, row_padding: dict[str, tuple[int, float]] | None
) -> None:
    head = _Classifier(5)
    full = head.write_onnx(tmp_path / 'full.onnx')
    onnx_cut.extract_cut(full, tmp_path / 'maps.onnx', 'images', [head.logits])

    # a width under the class count would make the pad cut classes off
    with pytest.raises(onnx_cut.CutError, match='one row'):
        onnx_cut.outputs_to_rows(
            tmp_path / 'maps.onnx',
            tmp_path / 'cut.onnx',
            [_logits_cut(head)],
            row_padding=row_padding,
        )


def test_the_identity_proof_holds_a_real_logit_to_the_bar_the_padding_would_hide(
    tmp_path: Path,
) -> None:
    head = _Classifier(5)
    cut, rows = _logit_rows_by_hand(head, tmp_path)

    errors = yolo_source.prove_identity(
        cut, rows, head.write_model(tmp_path / 'model'), head.spec, SIZE
    )

    assert sorted(errors) == ['one.logits', 'two.logits']
    assert max(errors.values()) < 1e-5

    # one logit off by 1.0: relative to the padding's 65504 it would be 1.5e-5, under the bar of 1e-4
    head.tensors['model.1.linear.bias'][2] += np.float32(1.0)
    with pytest.raises(yolo_source.IdentityError, match='above rtol') as refused:
        yolo_source.prove_identity(cut, rows, head.write_model(tmp_path / 'other'), head.spec, SIZE)
    assert 'one.logits' in str(refused.value)


def test_the_identity_proof_refuses_another_padding_than_the_lowest_fp16_value(
    tmp_path: Path,
) -> None:
    head = _Classifier(5)
    cut, rows = _logit_rows_by_hand(head, tmp_path, padding=0.0)

    with pytest.raises(yolo_source.IdentityError, match='padding'):
        yolo_source.prove_identity(cut, rows, head.write_model(tmp_path / 'model'), head.spec, SIZE)


# ------------------------------------------------------------------------------------------- refusals


@pytest.mark.parametrize('kind', ['DetectV5', 'RTDETRDecoder'])
def test_a_head_without_a_cut_is_refused(tmp_path: Path, kind: str) -> None:
    head = _Head('Detect')
    model = onnx.load(str(head.write_onnx(tmp_path / 'full.onnx')))
    head.spec['layers'][-1]['type'] = kind

    with pytest.raises(onnx_cut.CutError, match='no product route'):
        yolo_source.cut_map(head.spec, model)


def test_a_task_without_a_cut_is_refused_before_any_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(onnx_cut.CutError, match="task 'semantic'"):
        _prepare(_Head('Detect'), 'semantic', tmp_path, monkeypatch)
    assert not (tmp_path / 'work').exists()
