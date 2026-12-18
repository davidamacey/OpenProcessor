"""TensorRT and ModelOpt behind one small interface, and the real implementation of it.

``build_engines.py`` builds engines through a ``Backend`` so the recipe, the key and the placement run (and are
tested) with neither library installed; ``TensorRtBackend`` is the one that imports them, when used:

- ``trt()``: ``tensorrt.__version__``, ``getInferLibVersion()`` (the build refuses a library whose number disagrees
  with the version) and the CUDA flavour of the installed ``tensorrt-cu<N>`` wheel;
- ``card()``: the compute capability and name of CUDA device 0, the one TensorRT builds on, read from CUDA and
  checked against NVML at the same PCI bus id (``select_gpu`` sets ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` and the visible
  device before anything starts CUDA);
- ``bake_fp16()``: ModelOpt AutoCast; ``build()``: the TensorRT build and what the plan reports.

Docs read: TensorRT 11.5 Python API (``Builder``, ``OnnxParser``, ``IBuilderConfig``: ``set_memory_pool_limit``,
``builder_optimization_level``, ``clear_flag(BuilderFlag.TF32)``, ``add_optimization_profile``,
``IOptimizationProfile.set_shape`` (name, min, opt, max: the kernels are tuned for ``opt`` and the input may take any
shape of ``min..max`` per axis), ``IOptimizationProfile.extra_memory_target`` (0.0: no weight memory of a profile's own beyond the first's),
``create_timing_cache``, ``set_timing_cache``; ``Builder.build_serialized_network``; ``ICudaEngine``:
``get_device_memory_size_for_profile_v2``, ``get_engine_stat(EngineStat.TOTAL_WEIGHTS_SIZE)``;
``IExecutionContext``: ``set_optimization_profile_async``, ``set_input_shape``, ``get_tensor_shape``; TensorRT 11
networks are always strongly typed, so reduced precision is baked into the ONNX); ModelOpt 0.48.0
``modelopt.onnx.autocast.convert_to_mixed_precision`` (guide "AutoCast (ONNX)": ``data_max`` default 512,
``init_max`` default 65504, ``keep_io_types``, ``calibration_data`` an NPZ file); NVML through ``nvidia-ml-py``
(``nvmlDeviceGetHandleByPciBusId``, ``nvmlDeviceGetName``, ``nvmlDeviceGetCudaComputeCapability``); ModelOpt ``providers`` strings ("cuda:N", "trt", "cpu"; read from
``modelopt.onnx.quantization.ort_utils._prepare_ep_list`` and the function docstring in the 0.48 export image);
ONNX Runtime CUDA EP options ``device_id`` and ``use_tf32`` (default on; docs "CUDA Execution Provider", ORT 1.18+).

TF32 never goes through ``NVIDIA_TF32_OVERRIDE`` here: TensorRT records the variable in each plan and its Myelin
runtime refuses to load a plan where the value differs ("Inconsistent setting of NVIDIA_TF32_OVERRIDE env var at
build 0 and at execution -1"), and the frame engine sets none. The FP32 reference turns TF32 off with the ONNX
Runtime provider option (``streaming_reference.without_tf32``) and TensorRT's own choice is the builder flag.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import onnx

from src.utils.atomic_write import atomic_write_bytes
from trt import engine_key as ek, onnx_cut
from trt.streaming_reference import streaming_reference


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

logger = logging.getLogger(__name__)

WORKSPACE_BYTES = 4 << 30  # the v0.7.0 default target (``trt_build_settings``)
TF32_VARIABLE = 'NVIDIA_TF32_OVERRIDE'
LOAD_CHECK_SECONDS = 600

_LOAD_CHECK = """
import sys
import tensorrt as trt
runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
engine = runtime.deserialize_cuda_engine(open(sys.argv[1], 'rb').read())
if engine is None:
    sys.exit('TensorRT cannot deserialize the plan')
if engine.create_execution_context() is None:
    sys.exit('TensorRT cannot create an execution context for the plan')
"""


class BuildError(Exception):
    """An engine could not be built: a bad request, a missing source, a failed bake or build."""


@dataclass(frozen=True)
class Profile:
    """One optimisation profile: a range of input shapes (a fixed shape is the range with the three equal) and a
    batch range."""

    shapes: ek.ShapeRange
    min_batch: int
    opt_batch: int
    max_batch: int


@dataclass(frozen=True)
class Resolved:
    """What an execution context resolves each output to (name to dimensions) with the input at the profile's largest
    batch and, in turn, its smallest, tuned and largest shape."""

    at_min: dict[str, list[int]]
    at_opt: dict[str, list[int]]
    at_max: dict[str, list[int]]


@dataclass(frozen=True)
class Built:
    """What a TensorRT build reports about the plan it made (``build_engines`` adds the layout and
    the identity of each tensor)."""

    plan: bytes
    inputs: list[ek.IoTensor]
    outputs: list[ek.IoTensor]
    device_memory_bytes: list[int]
    weights_bytes: int
    #: per profile, each output's shape at the range's three shapes, as a context resolves it
    resolved: list[Resolved]


class Backend(Protocol):
    """TensorRT and ModelOpt (the real one imports them here, a test's does not)."""

    def trt(self) -> ek.Trt:
        """The TensorRT build: ``__version__``, ``getInferLibVersion()`` and the CUDA flavour of the wheel."""
        ...

    def card(self) -> tuple[str, str]:
        """``(compute capability, name)`` of the card the engine is built on."""
        ...

    def bake_fp16(
        self,
        onnx_in: Path,
        onnx_out: Path,
        calibration: dict[str, np.ndarray],
        autocast: ek.Autocast,
    ) -> None: ...

    def build(
        self,
        onnx_path: Path,
        profiles: Sequence[Profile],
        *,
        tf32: bool,
        optimization_level: int,
        timing_cache: Path,
    ) -> Built: ...


def select_gpu(index: int | None) -> None:
    """Choose the card before TensorRT, CUDA or torch start: devices in PCI bus order (the order NVML and
    ``nvidia-smi`` use) and, when ``index`` is given, only that one visible. CUDA reads both variables once, when
    the first CUDA call is made."""
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    if index is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(index)


def pci_bus_id(domain: int, bus: int, device: int) -> str:
    """The text form NVML takes: ``domain:bus:device.function`` in hexadecimal, function 0."""
    return f'{domain:08X}:{bus:02X}:{device:02X}.0'


def cross_check(cuda: tuple[str, str], nvml: tuple[str, str]) -> tuple[str, str]:
    """The card as the CUDA device TensorRT uses reports it, after NVML (looked up by PCI bus id) agrees.

    Raises:
        BuildError: The two disagree on the compute capability or the name: the engine would be keyed to a card
            it was not built on.
    """
    if cuda != nvml:
        raise BuildError(f'the CUDA device is {cuda} but NVML reports {nvml} at its PCI bus id')
    return cuda


def reference_providers(device: int = 0) -> list[str]:
    """The ONNX Runtime providers for AutoCast's FP32 reference run: the build card's CUDA provider.

    The run only measures each node's value range, to decide which nodes stay FP32. It ran on the CPU provider,
    30+ minutes for the PE image tower at about 3 cores while the card sat idle; the card is always present
    (TensorRT cannot build without one), so it runs there. TF32 is switched off by the provider option ``use_tf32=0``
    (in the probe here, and in the reference runner's sessions: ``streaming_reference.without_tf32``) so the reference
    stays a true FP32 run, as the CPU one was; no process-wide variable, which TensorRT would record in the engine.
    ModelOpt's own provider parser drops a CUDA provider that fails to load with only a warning, and ONNX Runtime then falls back to CPU, so
    a probe session proves the provider is really in use.

    Raises:
        BuildError: The CUDA provider is not available or not used: no silent CPU run.
    """
    import onnxruntime as ort

    if 'CUDAExecutionProvider' not in ort.get_available_providers():
        raise BuildError(
            'AutoCast needs onnxruntime-gpu with the CUDA provider on the build card; '
            f'available: {ort.get_available_providers()}'
        )
    probe = onnx.helper.make_model(
        onnx.helper.make_graph(
            [onnx.helper.make_node('Identity', ['x'], ['y'])],
            'probe',
            [onnx.helper.make_tensor_value_info('x', onnx.TensorProto.FLOAT, [1])],
            [onnx.helper.make_tensor_value_info('y', onnx.TensorProto.FLOAT, [1])],
        ),
        opset_imports=[onnx.helper.make_opsetid('', 13)],
        ir_version=8,
    )
    session = ort.InferenceSession(
        probe.SerializeToString(),
        providers=[('CUDAExecutionProvider', {'device_id': device, 'use_tf32': 0})],
    )
    if session.get_providers()[0] != 'CUDAExecutionProvider':
        raise BuildError(
            f'the CUDA provider did not load for device {device}: {session.get_providers()}'
        )
    return [f'cuda:{device}']


def refuse_build_environment() -> None:
    """Refuse a build in a process that carries ``NVIDIA_TF32_OVERRIDE``.

    Raises:
        BuildError: TensorRT would record the value in the plan and the frame engine, which sets none, could not
            load it.
    """
    if TF32_VARIABLE in os.environ:
        raise BuildError(
            f'{TF32_VARIABLE} is set in the builder: the plan would record it and fail to load in a process '
            'without it; unset it (TF32 is a builder flag and a provider option, not a process variable)'
        )


def verify_loads_in_clean_process(plan: Path) -> None:
    """Deserialize ``plan`` and create an execution context in a fresh process without ``NVIDIA_TF32_OVERRIDE``,
    the way the frame engine loads it. ``-P`` keeps the current directory off the path; ``-I`` would too but also drops
    the user's site packages, where the export image installs ``tensorrt``.

    Raises:
        BuildError: The plan does not load there (or the check does not finish).
    """
    env = {k: v for k, v in os.environ.items() if k != TF32_VARIABLE}
    try:
        done = subprocess.run(  # nosec B603  # fixed argument list: this interpreter, the check above, one path of ours
            [sys.executable, '-P', '-c', _LOAD_CHECK, str(plan)],
            env=env,
            cwd=plan.parent,
            capture_output=True,
            text=True,
            check=False,
            timeout=LOAD_CHECK_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise BuildError(f'{plan.name}: the clean-process load check timed out') from exc
    if done.returncode != 0:
        tail = f'{done.stdout}\n{done.stderr}'.strip().splitlines()[-6:]
        raise BuildError(
            f'{plan.name}: the plan does not load in a clean process: {" | ".join(tail)}'
        )


def lib_version_of(version: str) -> int:
    """``getInferLibVersion()`` of a ``tensorrt.__version__``: ``major * 10000 + minor * 100 + patch``."""
    major, minor, patch = (int(part) for part in version.split('.')[:3])
    return major * 10000 + minor * 100 + patch


def cuda_flavour(distributions: Iterable[str]) -> str:
    """``cu13`` from the name of the installed ``tensorrt-cu13`` wheel.

    Raises:
        BuildError: No ``tensorrt-cu<N>`` distribution is installed, or two are.
    """
    found = sorted(
        {
            f'cu{m[1]}'
            for name in distributions
            if (m := re.fullmatch(r'tensorrt[-_]cu(\d+)', name.lower()))
        }
    )
    if len(found) != 1:
        raise BuildError(f'expected one tensorrt-cu<N> wheel, found {found}')
    return found[0]


class TensorRtBackend:
    """TensorRT 11.5 and ModelOpt 0.48, imported when used."""

    def __init__(self) -> None:
        self._card: tuple[str, str] | None = None

    def trt(self) -> ek.Trt:
        import ctypes
        import importlib.metadata
        import importlib.util

        import tensorrt as trt

        version = str(trt.__version__)
        libs = importlib.util.find_spec('tensorrt_libs')
        if libs is None or not libs.submodule_search_locations:
            raise BuildError('the tensorrt_libs package (libnvinfer) is not installed')
        found = sorted(Path(libs.submodule_search_locations[0]).glob('libnvinfer.so.[0-9]*'))
        if not found:
            raise BuildError('libnvinfer.so is not in tensorrt_libs')
        loaded = ctypes.CDLL(str(found[0]))
        loaded.getInferLibVersion.restype = ctypes.c_int32
        lib = int(loaded.getInferLibVersion())
        if lib != lib_version_of(version):
            raise BuildError(f'tensorrt {version} but libnvinfer reports {lib}')
        names = [d.metadata['Name'] for d in importlib.metadata.distributions()]
        return ek.Trt(version=version, lib_version=lib, cuda=cuda_flavour(names))

    def card(self) -> tuple[str, str]:
        """The compute capability and name of CUDA device 0 (the one TensorRT builds on), read from CUDA and
        checked against NVML at the same PCI bus id."""
        if self._card is None:
            import pynvml
            import torch

            prop: Any = torch.cuda.get_device_properties(0)
            cuda = (f'{prop.major}.{prop.minor}', str(prop.name))
            bus = pci_bus_id(prop.pci_domain_id, prop.pci_bus_id, prop.pci_device_id)
            pynvml.nvmlInit()
            try:
                handle = pynvml.nvmlDeviceGetHandleByPciBusId(bus)
                name = pynvml.nvmlDeviceGetName(handle)
                major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            finally:
                pynvml.nvmlShutdown()
            nvml = (f'{major}.{minor}', name.decode() if isinstance(name, bytes) else str(name))
            self._card = cross_check(cuda, nvml)
        return self._card

    def bake_fp16(
        self,
        onnx_in: Path,
        onnx_out: Path,
        calibration: dict[str, np.ndarray],
        autocast: ek.Autocast,
    ) -> None:
        held = onnx_cut.control_flow_nodes(onnx.load(str(onnx_in), load_external_data=False))
        if held:
            raise BuildError(
                f'{onnx_in}: AutoCast (ModelOpt 0.48) cannot convert a graph with subgraphs; '
                f'export the node without one: {held}'
            )
        from modelopt.onnx import autocast as modelopt_autocast

        with tempfile.TemporaryDirectory(prefix='autocast-') as scratch:
            data = Path(scratch) / 'calibration.npz'
            arrays: dict[str, Any] = dict(calibration)
            np.savez(data, **arrays)
            device = 0  # the card ``card()`` reads and TensorRT builds on
            with streaming_reference():
                mixed = modelopt_autocast.convert_to_mixed_precision(
                    str(onnx_in),
                    low_precision_type='fp16',
                    nodes_to_exclude=list(autocast.nodes_to_exclude),
                    data_max=float(autocast.data_max),
                    init_max=float(autocast.init_max),
                    keep_io_types=True,
                    calibration_data=str(data),
                    providers=reference_providers(device),
                )
        onnx.save(mixed, str(onnx_out))

    def build(
        self,
        onnx_path: Path,
        profiles: Sequence[Profile],
        *,
        tf32: bool,
        optimization_level: int,
        timing_cache: Path,
    ) -> Built:
        import tensorrt as trt

        refuse_build_environment()
        trt_logger = trt.Logger(trt.Logger.INFO)
        builder = trt.Builder(trt_logger)
        network = builder.create_network(0)  # TensorRT 11: every network is strongly typed
        parser = trt.OnnxParser(network, trt_logger)
        if not parser.parse_from_file(str(onnx_path)):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise BuildError(f'{onnx_path}: TensorRT cannot parse the graph: {errors}')
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE_BYTES)
        config.builder_optimization_level = optimization_level
        logger.info('TensorRT optimization level %d', config.builder_optimization_level)
        if not tf32:
            config.clear_flag(trt.BuilderFlag.TF32)
        name = network.get_input(0).name
        for i, p in enumerate(profiles):
            profile = builder.create_optimization_profile()
            profile.set_shape(
                name,
                (p.min_batch, 3, *p.shapes.min),
                (p.opt_batch, 3, *p.shapes.opt),
                (p.max_batch, 3, *p.shapes.max),
            )
            if i:
                # Unconstrained (1.0, the default), TensorRT may give each further profile weight memory of its own:
                # the OCR detector's 15 profiles came out at 6.1 GB of weights on an RTX 3080 Ti (119 MB on an A6000).
                # 0.0 asks for none beyond the first profile's; TensorRT ignores the target on the first.
                profile.extra_memory_target = 0.0
            config.add_optimization_profile(profile)
        cache = config.create_timing_cache(
            timing_cache.read_bytes() if timing_cache.is_file() else b''
        )
        config.set_timing_cache(cache, False)
        logger.info('building a TensorRT engine from %s (this takes minutes)', onnx_path.name)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise BuildError(f'{onnx_path}: the TensorRT build returned no plan')
        atomic_write_bytes(timing_cache, bytes(cache.serialize()))
        plan = bytes(serialized)
        with tempfile.TemporaryDirectory(prefix='plan-check-') as scratch:
            checked = Path(scratch) / 'engine.plan'
            checked.write_bytes(plan)
            verify_loads_in_clean_process(checked)
        return self._facts(trt, trt_logger, plan, profiles)

    @staticmethod
    def _facts(trt: Any, trt_logger: Any, plan: bytes, profiles: Sequence[Profile]) -> Built:
        engine = trt.Runtime(trt_logger).deserialize_cuda_engine(plan)
        if engine is None:
            raise BuildError('TensorRT cannot deserialize the plan it just built')
        io: dict[bool, list[ek.IoTensor]] = {True: [], False: []}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            dtype = np.dtype(trt.nptype(engine.get_tensor_dtype(name))).name
            shape = [int(d) for d in engine.get_tensor_shape(name)]
            is_input = engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            io[is_input].append(ek.IoTensor(name=name, dtype=dtype, shape=shape))
        return Built(
            plan=plan,
            inputs=io[True],
            outputs=io[False],
            device_memory_bytes=[
                int(engine.get_device_memory_size_for_profile_v2(i)) for i in range(len(profiles))
            ],
            weights_bytes=int(engine.get_engine_stat(trt.EngineStat.TOTAL_WEIGHTS_SIZE)),
            resolved=_resolve_profiles(trt, engine, profiles, [o.name for o in io[False]]),
        )


def _resolve_profiles(
    trt: Any, engine: Any, profiles: Sequence[Profile], outputs: Sequence[str]
) -> list[Resolved]:
    context = engine.create_execution_context()
    if context is None:
        raise BuildError('TensorRT cannot create an execution context for the plan it just built')
    name = next(
        engine.get_tensor_name(i)
        for i in range(engine.num_io_tensors)
        if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.INPUT
    )
    found = []
    for index, p in enumerate(profiles):
        if not context.set_optimization_profile_async(index, 0):
            raise BuildError(f'TensorRT refuses profile {index}')
        at: list[dict[str, list[int]]] = []
        for shape in (p.shapes.min, p.shapes.opt, p.shapes.max):
            if not context.set_input_shape(name, (p.max_batch, 3, *shape)):
                raise BuildError(
                    f'TensorRT refuses {shape} at batch {p.max_batch} in profile {index}'
                )
            at.append({o: [int(d) for d in context.get_tensor_shape(o)] for o in outputs})
        found.append(Resolved(at_min=at[0], at_opt=at[1], at_max=at[2]))
    return found
