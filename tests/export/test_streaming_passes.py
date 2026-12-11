"""export/trt/streaming_reference.py: the FP32 reference in passes that fit the build card's free memory.

``MARK_ALL`` makes every node output a graph output, so ONNX Runtime keeps all of them until the run ends; the PE
image tower at 336 holds about 6 GiB of them for one photo. The reference runs the model once per group of outputs
instead, each group sized from the card's free memory, and the per-tensor statistics are exact under that split.
ONNX Runtime runs on the CPU provider here; the card row is the real proof.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'export'))

from trt import streaming_reference as sr


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence


def _tiny_model() -> onnx.ModelProto:
    rng = np.random.default_rng(7)
    weights = [
        helper.make_tensor(
            name,
            TensorProto.FLOAT,
            shape,
            rng.normal(0, 2, shape).astype(np.float32).ravel().tolist(),
        )
        for name, shape in (('w1', [4, 6]), ('w2', [6, 3]), ('bias', [3]))
    ]
    nodes = [
        helper.make_node('MatMul', ['x', 'w1'], ['h1'], name='mm1'),
        helper.make_node('Relu', ['h1'], ['r'], name='relu'),
        helper.make_node('MatMul', ['r', 'w2'], ['h2'], name='mm2'),
        helper.make_node('Add', ['h2', 'bias'], ['y'], name='add'),
        helper.make_node('Shape', ['y'], ['sh'], name='shape'),
    ]
    graph = helper.make_graph(
        nodes,
        'g',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, ['batch', 4])],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, ['batch', 3])],
        weights,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 9
    return model


def _feeds() -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(3)
    return [
        {'x': rng.normal(0, scale, (1, 4)).astype(np.float32)} for scale in (1.0, 40.0, 3.0, 0.1)
    ]


def _session(
    model: onnx.ModelProto, options: ort.SessionOptions | None = None
) -> ort.InferenceSession:
    return ort.InferenceSession(
        model.SerializeToString(),
        options or sr.session_options(),
        providers=['CPUExecutionProvider'],
    )


@contextlib.contextmanager
def _open_runner(model: onnx.ModelProto) -> Iterator[Callable[[dict[str, np.ndarray]], Any]]:
    session = _session(model)
    names = [o.name for o in session.get_outputs()]

    def infer(feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return dict(zip(names, session.run(names, feed), strict=True))

    yield infer


def _single_pass(model: onnx.ModelProto) -> dict[str, tuple[float, float, float, tuple[int, ...]]]:
    stats = sr.RunningStats()
    with _open_runner(sr.with_outputs(model, sr.node_output_names(model))) as infer:
        for feed in _feeds():
            stats.add({**feed, **infer(feed)})
    return dict(stats.items())


def test_node_output_names_are_every_output_in_graph_order() -> None:
    assert sr.node_output_names(_tiny_model()) == ['h1', 'r', 'h2', 'y', 'sh']


def test_with_outputs_marks_exactly_the_named_tensors() -> None:
    model = _tiny_model()
    marked = sr.with_outputs(model, ['r', 'h2'])
    assert [o.name for o in marked.graph.output] == ['r', 'h2']
    assert [o.name for o in model.graph.output] == ['y']  # the caller's model is not touched
    assert [o.name for o in _session(marked).get_outputs()] == ['r', 'h2']


def test_the_sizes_are_what_onnx_runtime_reports_for_each_node_output() -> None:
    sizes = sr.profile_output_bytes(_tiny_model(), _feeds()[0], _session)
    assert sizes == {'h1': 24, 'r': 24, 'h2': 12, 'y': 12, 'sh': 16}


def test_initializer_bytes_count_every_weight() -> None:
    assert sr.initializer_bytes(_tiny_model()) == (24 + 18 + 3) * 4


def test_groups_keep_graph_order_and_hold_every_name_once_under_the_budget() -> None:
    sizes = {'a': 10, 'b': 20, 'c': 30, 'd': 5, 'e': 40, 'f': 1}
    groups = sr.plan_groups(sizes, 50)
    assert groups == [['a', 'b'], ['c', 'd'], ['e', 'f']]
    assert [name for group in groups for name in group] == list(sizes)
    assert all(sum(sizes[n] for n in group) <= 50 for group in groups)


def test_everything_that_fits_is_one_group() -> None:
    sizes = {'a': 10, 'b': 20, 'c': 30}
    assert sr.plan_groups(sizes, 60) == [['a', 'b', 'c']]
    assert sr.plan_groups(sizes, 10**12) == [['a', 'b', 'c']]


def test_a_tensor_larger_than_the_budget_is_refused_by_name() -> None:
    with pytest.raises(sr.ReferenceMemoryError, match='big'):
        sr.plan_groups({'a': 1, 'big': 100}, 50)


def test_the_budget_leaves_room_for_the_weights_the_reserve_and_the_arena_rounding() -> None:
    free = 11 << 30
    weights = 1 << 30
    budget = sr.group_budget(free, weights)
    assert budget == (free - weights - sr.RESERVE_BYTES) // sr.ARENA_FACTOR
    assert budget < free - weights
    assert sr.group_budget(48 << 30, weights) > sr.group_budget(free, weights)


def test_a_card_with_no_room_beyond_the_weights_is_refused_not_run() -> None:
    with pytest.raises(sr.ReferenceMemoryError, match='free'):
        sr.group_budget(sr.RESERVE_BYTES + (1 << 20), 1 << 30)


@pytest.mark.parametrize('budget', [10**9, 100, 50, 24])
def test_the_split_statistics_equal_the_single_pass_statistics(budget: int) -> None:
    model = _tiny_model()
    want = _single_pass(model)
    sizes = sr.profile_output_bytes(model, _feeds()[0], _session)
    groups = sr.plan_groups(sizes, budget)
    assert (len(groups) > 1) == (budget < sum(sizes.values()))
    got = dict(sr.reference_stats(model, _feeds(), groups, _open_runner).items())
    assert got.keys() == want.keys()
    for name, (peak, low, high, shape) in want.items():
        assert np.array_equal(got[name][:3], (peak, low, high)), name
        assert got[name][3] == shape, name


def test_every_group_runs_a_model_that_marks_only_its_own_outputs() -> None:
    seen: list[list[str]] = []

    @contextlib.contextmanager
    def spying(model: onnx.ModelProto) -> Iterator[Callable[[dict[str, np.ndarray]], Any]]:
        seen.append([o.name for o in model.graph.output])
        with _open_runner(model) as infer:
            yield infer

    sr.reference_stats(_tiny_model(), _feeds(), [['h1', 'r'], ['h2', 'y', 'sh']], spying)
    assert seen == [['h1', 'r'], ['h2', 'y', 'sh']]


def test_a_group_plan_that_misses_a_tensor_is_refused() -> None:
    with pytest.raises(sr.ReferenceMemoryError, match='sh'):
        sr.reference_stats(_tiny_model(), _feeds(), [['h1', 'r', 'h2', 'y']], _open_runner)


def test_a_cuda_provider_gets_the_device_in_its_free_memory_query() -> None:
    providers: Sequence[Any] = [('CUDAExecutionProvider', {'device_id': 3}), 'CPUExecutionProvider']
    assert sr.cuda_device_of(providers) == 3
    assert sr.cuda_device_of(['CPUExecutionProvider']) is None


def _with_a_constant() -> onnx.ModelProto:
    model = _tiny_model()
    model.graph.node.insert(
        0,
        helper.make_node(
            'Constant',
            [],
            ['k'],
            name='const',
            value=helper.make_tensor('k', TensorProto.FLOAT, [1], [9e18]),
        ),
    )
    return model


def test_a_constant_is_no_reference_data_as_with_polygraphys_mark_all() -> None:
    model = _with_a_constant()
    assert sr.node_output_names(model) == ['h1', 'r', 'h2', 'y', 'sh']
    marked = sr.with_outputs(model, sr.node_output_names(model))
    assert 'k' not in {o.name for o in marked.graph.output}


def test_an_untimed_output_that_is_not_an_elided_cast_is_refused() -> None:
    model = _with_a_constant()
    profiled = {'h1': 24, 'r': 24, 'h2': 12, 'y': 12, 'sh': 16}
    assert sr.complete_sizes(model, profiled) == profiled
    del profiled['h2']
    with pytest.raises(sr.ReferenceMemoryError, match='h2'):
        sr.complete_sizes(model, profiled)


def test_the_memcpy_nodes_onnx_runtime_adds_are_skipped_and_an_unknown_node_is_refused() -> None:
    model = _tiny_model()
    event = {
        'cat': 'Node',
        'name': 'relu_kernel_time',
        'args': {'op_name': 'Relu', 'output_type_shape': [{'float': [1, 6]}]},
    }
    memcpy = {
        'cat': 'Node',
        'name': 'Memcpy_token_1_kernel_time',
        'args': {'op_name': 'MemcpyToHost', 'output_type_shape': [{'float': [1, 6]}]},
    }
    assert sr.sizes_from_profile(model, [memcpy, event]) == {'r': 24}
    stranger = {**event, 'name': 'not_in_graph_kernel_time', 'args': {'op_name': 'Relu'}}
    with pytest.raises(sr.ReferenceMemoryError, match='not_in_graph'):
        sr.sizes_from_profile(model, [stranger])
    odd = {**event, 'args': {'op_name': 'Relu', 'output_type_shape': [{'string': [1]}]}}
    with pytest.raises(sr.ReferenceMemoryError, match='string'):
        sr.sizes_from_profile(model, [odd])


def _graph_with_a_cast() -> onnx.ModelProto:
    graph = helper.make_graph(
        [
            helper.make_node('Shape', ['x'], ['sh'], name='shape'),
            helper.make_node('Cast', ['sh'], ['c'], name='cast', to=TensorProto.INT64),
        ],
        'g',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info('c', TensorProto.INT64, [2])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 9
    return model


def test_a_cast_onnx_runtime_elides_is_bounded_by_its_input_and_a_large_one_is_refused() -> None:
    model = _graph_with_a_cast()
    assert sr.complete_sizes(model, {'sh': 16}) == {'sh': 16, 'c': 8 * 16}
    with pytest.raises(sr.ReferenceMemoryError, match='cast'):
        sr.complete_sizes(model, {'sh': sr.MAX_ELIDED_BYTES})


def test_every_pass_runs_with_graph_optimisation_off() -> None:
    # With it on, ONNX Runtime fuses nodes around the outputs that are not marked, so a tensor's float rounding
    # depends on which group it is in (measured on the PE graph: 1090 of 4738 tensors differ at ~1e-6 between one
    # pass and four); off, one pass and four are identical (0 differ).
    options = sr.session_options()
    assert options.graph_optimization_level == ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    assert options.log_severity_level == 3
