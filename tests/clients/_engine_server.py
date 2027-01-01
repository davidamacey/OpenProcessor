"""A frame engine's gRPC front for the model-control tests: a real ``grpc`` server running the
``GRPCInferenceService`` servicer generated in ``tritonclient``, so the code under test connects,
loads, unloads, reads and infers over a socket.

It follows the engine (``engine/crates/frame_engine/src/repository/`` and ``front/tensor.rs``):
a model never asked to load is listed UNAVAILABLE with the reason "unloaded", as the frame engine lists it; a load of a loaded model is
``FAILED_PRECONDITION``, of a model that is loading too; an unload of a model that is not loaded is
accepted; a load over the card's budget is ``RESOURCE_EXHAUSTED`` with the reason in the text (``capacity``
models fit); an unload of a model with a call in flight is ``FAILED_PRECONDITION`` (``leased``); the
statistics carry ``last_inference``, the last call or the load when none came since. ``ModelInfer``
holds the request to the tensor rules of ``contracts/json/frame_engine_v1.json`` (``tensor_models``,
``tensor_request_rules``), so a call that would be refused by the real front is refused here.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent import futures
from pathlib import Path
from typing import Any, override

import grpc
import numpy as np
from tritonclient.grpc import model_config_pb2, service_pb2, service_pb2_grpc
from tritonclient.utils import triton_to_np_dtype


YOLO = 'yolo26_small_trt'
CLIP_TEXT = 'mobileclip2_s2_text_encoder'
PE_IMAGE = 'pe_image_encoder'
PE_TEXT = 'pe_text_encoder'

#: the governor's refusal of a load the card cannot hold (gpu_runtime::VramError::DeviceFull)
DEVICE_FULL = (
    'paddleocr_det_trt_uint8 workspace: 1513349200 bytes requested but the device reports '
    '2345074688 free, of which 0 are leased to allocations still being made and 1073741824 must '
    'stay free (the larger of the headroom for memory no lease names: the CUDA context, library '
    'pools, other processes; and the 0 leased bytes the frame pool has not filled yet)'
)

CONTRACT = json.loads(
    (Path(__file__).resolve().parents[2] / 'contracts' / 'json' / 'frame_engine_v1.json').read_text(
        encoding='utf-8'
    )
)
FACES = 'arcface_w600k_r50_uint8'
YOLO11 = 'yolov11_small_trt_end2end'
#: The detector, face and image-encoder tensor models, as the repository serves them (``models/<name>/config.pbtxt``): uint8
#: pixels in, the fused ``[300, 6]`` rows or the embedding out. The contract's ``tensor_models`` (lane
#: v8-tensor-all) is the engine's own list and wins for any name it carries.
_PIXELS = {'name': 'images', 'datatype': 'UINT8'}
DETECTOR_TENSOR_MODELS = {
    name: {
        'name': name,
        'max_batch_size': 32,
        'inputs': [{**_PIXELS, 'shape': [3, 640, 640]}],
        'outputs': [{'name': 'output0', 'datatype': 'FP32', 'shape': [300, 6]}],
    }
    for name in (YOLO, YOLO11)
}
FACE_TENSOR_MODELS = {
    FACES: {
        'name': FACES,
        'max_batch_size': 128,
        'inputs': [{**_PIXELS, 'shape': [3, 112, 112]}],
        'outputs': [{'name': 'output', 'datatype': 'FP32', 'shape': [512]}],
    }
}
IMAGE_TENSOR_MODELS = {
    PE_IMAGE: {
        'name': PE_IMAGE,
        'max_batch_size': 32,
        'inputs': [{**_PIXELS, 'shape': [3, 336, 336]}],
        'outputs': [{'name': 'image_embeddings', 'datatype': 'FP32', 'shape': [1024]}],
    }
}
TENSOR_MODELS = {
    **DETECTOR_TENSOR_MODELS,
    **FACE_TENSOR_MODELS,
    **IMAGE_TENSOR_MODELS,
    **{m['name']: m for m in CONTRACT['tensor_models']},
}
RULES = {r['id']: r['message'] for r in CONTRACT['tensor_request_rules']}


class Engine(service_pb2_grpc.GRPCInferenceServiceServicer):
    def __init__(self, models: dict[str, str] | None = None) -> None:
        """``models`` maps a repository model name to its state ('' never loaded)."""
        self.states: dict[str, str] = dict(models or {})
        self.reasons: dict[str, str] = {}
        self.lock = threading.Lock()
        self.calls: list[tuple[str, str]] = []
        self.load_error: dict[str, tuple[grpc.StatusCode, str]] = {}
        self.load_takes_s = 0.0
        #: how many models fit on the card (READY or LOADING); None means any number
        self.capacity: int | None = None
        #: milliseconds since the epoch of each model's last call, or of its load
        self.last_inference: dict[str, int] = {}
        #: models with a call in flight, which the registry refuses to unload
        self.leased: set[str] = set()
        self.unload_error: dict[str, tuple[grpc.StatusCode, str]] = {}
        #: what a call on a model that is not READY answers instead of the engine's own refusal
        self.unready_infer: dict[str, tuple[grpc.StatusCode, str]] = {}
        #: how the engine ends every inference or readiness question of a model, whatever its state
        self.infer_error: dict[str, tuple[grpc.StatusCode, str]] = {}
        self.ready_error: dict[str, tuple[grpc.StatusCode, str]] = {}
        self.ready_delay_s = 0.0
        #: a model named here turns READY on the n-th index read from now, just before it is answered
        self.ready_on_index: dict[str, int] = {}
        self.infers: list[service_pb2.ModelInferRequest] = []
        #: rows returned for a model's first output, ``[rows, *shape]`` or ``[*shape]`` repeated per row
        self.results: dict[str, np.ndarray] = {}

    def _note(self, call: str, name: str) -> None:
        with self.lock:
            self.calls.append((call, name))

    @override
    def ServerReady(self, request: Any, context: Any) -> Any:
        self._note('server_ready', '')
        return service_pb2.ServerReadyResponse(ready=True)

    @override
    def ModelReady(self, request: Any, context: Any) -> Any:
        self._note('ready', request.name)
        time.sleep(self.ready_delay_s)
        if request.name in self.ready_error:
            context.abort(*self.ready_error[request.name])
        return service_pb2.ModelReadyResponse(ready=self.states.get(request.name) == 'READY')

    @override
    def RepositoryIndex(self, request: Any, context: Any) -> Any:
        self._note('index', '')
        with self.lock:
            for name in list(self.ready_on_index):
                self.ready_on_index[name] -= 1
                if self.ready_on_index[name] <= 0:
                    del self.ready_on_index[name]
                    self.states[name] = 'READY'
        rows = [
            service_pb2.RepositoryIndexResponse.ModelIndex(
                name=name,
                version='1',
                # a model never asked to load is UNAVAILABLE "unloaded", as the frame engine lists it
                state=state or 'UNAVAILABLE',
                reason=self.reasons.get(name, '' if state else 'unloaded'),
            )
            for name, state in sorted(self.states.items())
            if state == 'READY' or not request.ready
        ]
        return service_pb2.RepositoryIndexResponse(models=rows)

    @override
    def RepositoryModelLoad(self, request: Any, context: Any) -> Any:
        name = request.model_name
        self._note('load', name)
        if name not in self.states:
            context.abort(grpc.StatusCode.NOT_FOUND, f'unknown model {name!r}')
        if self.states[name] in ('READY', 'LOADING'):
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f'{name} is loaded; unload it first, then load it again',
            )
        if name in self.load_error:
            code, text = self.load_error[name]
            context.abort(code, text)
        with self.lock:
            resident = sum(s in ('READY', 'LOADING') for s in self.states.values())
            full = self.capacity is not None and resident >= self.capacity
            if not full:
                self.states[name] = 'LOADING'
        if full:
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, f'{name}: {DEVICE_FULL}')
        time.sleep(self.load_takes_s)
        self.last_inference[name] = int(time.time() * 1000)
        self.states[name] = 'READY'
        return service_pb2.RepositoryModelLoadResponse()

    @override
    def RepositoryModelUnload(self, request: Any, context: Any) -> Any:
        name = request.model_name
        self._note('unload', name)
        if name not in self.states:
            context.abort(grpc.StatusCode.NOT_FOUND, f'unknown model {name!r}')
        # an unload of a model that calls hold is refused and the model serves on, READY
        if name in self.leased:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, f'{name}: still leased')
        if name in self.unload_error:
            context.abort(*self.unload_error[name])
        if self.states[name] == 'LOADING':
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f'{name} is loading; unload it when it is ready',
            )
        if self.states[name] == 'READY':
            self.states[name] = 'UNAVAILABLE'
            self.reasons[name] = 'unloaded'
        return service_pb2.RepositoryModelUnloadResponse()

    @override
    def ModelConfig(self, request: Any, context: Any) -> Any:
        self._note('config', request.name)
        if request.name not in self.states:
            context.abort(grpc.StatusCode.NOT_FOUND, f'unknown model {request.name!r}')
        config = model_config_pb2.ModelConfig(name=request.name, max_batch_size=64)
        config.input.add(name='images', data_type=model_config_pb2.TYPE_UINT8, dims=[3, 224, 224])
        return service_pb2.ModelConfigResponse(config=config)

    @override
    def ModelStatistics(self, request: Any, context: Any) -> Any:
        self._note('statistics', request.name)
        if request.name and request.name not in self.states:
            context.abort(grpc.StatusCode.NOT_FOUND, f'unknown model {request.name!r}')
        # an empty name is every loaded model, as the engine answers it (repository/native.rs)
        names = [request.name] if request.name else sorted(self.states)
        stats = []
        for name in names:
            row = service_pb2.ModelStatistics(
                name=name,
                version='1',
                inference_count=7,
                execution_count=3,
                last_inference=self.last_inference.get(name, 0),
            )
            row.inference_stats.compute_infer.count = 3
            row.inference_stats.compute_infer.ns = 2_500_000
            stats.append(row)
        return service_pb2.ModelStatisticsResponse(model_stats=stats)

    @override
    def ModelMetadata(self, request: Any, context: Any) -> Any:
        self._note('metadata', request.name)
        model = TENSOR_MODELS.get(request.name)
        if model is None:
            context.abort(grpc.StatusCode.NOT_FOUND, f'unknown model {request.name!r}')
            raise AssertionError('abort raises')

        def tensor(t: dict[str, Any]) -> Any:
            # the engine's metadata shape carries the batch dimension first (tensor::metadata_shape)
            return service_pb2.ModelMetadataResponse.TensorMetadata(
                name=t['name'], datatype=t['datatype'], shape=[-1, *t['shape']]
            )

        return service_pb2.ModelMetadataResponse(
            name=model['name'],
            versions=['1'],
            platform='frame_engine',
            inputs=[tensor(t) for t in model['inputs']],
            outputs=[tensor(t) for t in model['outputs']],
        )

    @override
    def ModelInfer(self, request: Any, context: Any) -> Any:
        self._note('infer', request.model_name)
        self.infers.append(request)
        model = TENSOR_MODELS.get(request.model_name)
        if model is None:
            context.abort(grpc.StatusCode.NOT_FOUND, f'unknown model {request.model_name!r}')
            raise AssertionError('abort raises')
        rows = self._check(request, model, context)
        if request.model_name in self.infer_error:
            context.abort(*self.infer_error[request.model_name])
        if self.states.get(request.model_name) != 'READY':
            refusal = (grpc.StatusCode.UNAVAILABLE, f'model {request.model_name!r} is not ready')
            context.abort(*self.unready_infer.get(request.model_name, refusal))
        declared = {o['name']: o for o in model['outputs']}
        wanted = [o.name for o in request.outputs] or list(declared)
        for name in wanted:
            if name not in declared:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    RULES['tensor_unknown_output'].format(name=name, model=model['name']),
                )
        tensors, raw = [], []
        for name in wanted:
            out = declared[name]
            data = np.zeros((rows, *out['shape']), dtype=np.float32)
            if name == model['outputs'][0]['name'] and request.model_name in self.results:
                data[:] = np.broadcast_to(self.results[request.model_name], data.shape)
            tensors.append(
                service_pb2.ModelInferResponse.InferOutputTensor(
                    name=name, datatype=out['datatype'], shape=list(data.shape)
                )
            )
            raw.append(data.tobytes())
        return service_pb2.ModelInferResponse(
            model_name=request.model_name, outputs=tensors, raw_output_contents=raw
        )

    @staticmethod
    def _check(request: Any, model: dict[str, Any], context: Any) -> int:
        """The checks of ``front/tensor.rs``, in the order of ``tensor_check_order``'s request step."""

        def refuse(rule: str, **fields: object) -> None:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT, RULES[rule].format(model=model['name'], **fields)
            )

        declared = model['inputs']
        if len(request.inputs) != len(declared) or len(request.raw_input_contents) != len(
            request.inputs
        ):
            refuse('tensor_input_count', expected=len(declared), got=len(request.inputs))
        rows = 0
        for want in declared:
            got = next((t for t in request.inputs if t.name == want['name']), None)
            if got is None:
                refuse('tensor_missing_input', name=want['name'])
            assert got is not None
            index = list(request.inputs).index(got)
            if got.datatype != want['datatype']:
                refuse(
                    'tensor_datatype', got=got.datatype, want=want['datatype'], name=want['name']
                )
            shape = list(got.shape)
            fits = len(shape) == 1 + len(want['shape']) and all(
                g >= 1 if w < 0 else g == w for g, w in zip(shape[1:], want['shape'], strict=True)
            )
            if not fits:
                refuse('tensor_shape', name=want['name'], want=[-1, *want['shape']], got=shape)
            rows = shape[0]
            if not 1 <= rows <= model['max_batch_size']:
                refuse('tensor_batch_size', max=model['max_batch_size'])
            size = int(np.prod(shape)) * np.dtype(triton_to_np_dtype(want['datatype'])).itemsize
            if len(request.raw_input_contents[index]) != size:
                refuse(
                    'tensor_byte_size',
                    name=want['name'],
                    want=size,
                    got=len(request.raw_input_contents[index]),
                )
        return rows


class Running:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        # the engine's own receive limit (OP_FRAME_ENGINE_MAX_MESSAGE_MIB, default 256): a warm-up batch is tens of MiB
        self.server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=8),
            options=[('grpc.max_receive_message_length', 256 * 1024 * 1024)],
        )
        service_pb2_grpc.add_GRPCInferenceServiceServicer_to_server(engine, self.server)
        self.port = self.server.add_insecure_port('127.0.0.1:0')
        self.server.start()

    @property
    def url(self) -> str:
        return f'127.0.0.1:{self.port}'

    def stop(self) -> None:
        self.server.stop(grace=0).wait(5)
