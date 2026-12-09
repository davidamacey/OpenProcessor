"""Tensor-model gRPC backend: scores the actually-deployed engine of a detector.

The detector is called as a tensor model (``images`` in, ``output0`` out) on the server that holds it:
the frame engine when its family is native (``OP_FRAME_ENGINE_NATIVE_FAMILIES``, decided per model by
:func:`src.clients.model_server.engine_url_for`), Triton otherwise. Both speak the KServe v2 gRPC
protocol, so one client path serves both; the input's datatype (``UINT8`` pixels or ``FP32`` 0..1) is
read from the model's metadata.

This measures the production path (any YOLOv11 TensorRT
model served by Triton), so its accuracy vs the same weights run through
Ultralytics is a real "deployment parity" datapoint, and its latency
reflects real serving. The output is decoded by
:func:`.yolo_post.decode_output`: the fused ``[1, 300, 6]`` rows every served detector returns (no NMS), or the
older ``[1, 4+nc, N]`` grid in the training export's coordinate convention (normalized [0,1] coords; flip
``coords_normalized`` if a parity check vs Ultralytics disagrees).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.clients.model_server import engine_url_for

from .yolo_post import decode_output, letterbox, to_input_tensor


if TYPE_CHECKING:
    from .base import Detection


#: Seconds a readiness read and one inference may take (tritonclient ``client_timeout``).
READY_TIMEOUT_S = 10.0
INFER_TIMEOUT_S = 60.0


class ModelNotServedError(RuntimeError):
    """The model is not READY on the server that holds it, or takes pixels this backend cannot feed."""


class TritonYoloDetector:
    """Run a YOLOv11-format detector served over gRPC by the frame engine or by Triton."""

    runtime = 'triton-trt'
    # Triton model metadata carries no class names: a multi-class Triton model
    # needs an explicit class map (see class_map.py, rule 5).
    class_names: dict[int, str] | None = None

    def __init__(
        self,
        *,
        url: str = 'localhost:4601',
        model: str,
        name: str | None = None,
        input_name: str = 'images',
        output_name: str = 'output0',
        input_size: int = 640,
        conf: float = 0.001,
        iou: float = 0.45,
        coords_normalized: bool = True,
    ) -> None:
        import tritonclient.grpc as grpcclient

        self._grpc = grpcclient
        # a native model is the engine's; ``url`` is Triton's address for every other one
        url = engine_url_for(model) or url
        self._client = grpcclient.InferenceServerClient(url=url)
        if not self._client.is_model_ready(model, client_timeout=READY_TIMEOUT_S):
            msg = f'{model} is not READY on the model server at {url}'
            raise ModelNotServedError(msg)
        self.datatype = self._input_datatype(model, input_name, url)
        self.model = model
        self.name = name or model
        self.input_name = input_name
        self.output_name = output_name
        self.input_size = input_size
        self.conf = conf
        self.iou = iou
        self.coords_normalized = coords_normalized

    def _input_datatype(self, model: str, input_name: str, url: str) -> str:
        metadata = self._client.get_model_metadata(model, client_timeout=READY_TIMEOUT_S)
        datatype = {t.name: t.datatype for t in metadata.inputs}.get(input_name)
        if datatype not in ('UINT8', 'FP32'):
            msg = f'{model} at {url} takes {datatype} for {input_name!r}; only UINT8 and FP32 pixels can be fed'
            raise ModelNotServedError(msg)
        return str(datatype)

    def detect(self, image_rgb: np.ndarray) -> list[Detection]:
        lb, scale, pad = letterbox(image_rgb, self.input_size)
        tensor = to_input_tensor(lb)
        if self.datatype == 'UINT8':
            tensor = np.ascontiguousarray(np.transpose(lb, (2, 0, 1))[None])
        infer_input = self._grpc.InferInput(self.input_name, list(tensor.shape), self.datatype)
        infer_input.set_data_from_numpy(tensor)
        requested = self._grpc.InferRequestedOutput(self.output_name)
        resp = self._client.infer(
            self.model, [infer_input], outputs=[requested], client_timeout=INFER_TIMEOUT_S
        )
        output = resp.as_numpy(self.output_name)
        return decode_output(
            output,
            scale=scale,
            pad=pad,
            imgsz=self.input_size,
            conf=self.conf,
            iou=self.iou,
            coords_normalized=self.coords_normalized,
            class_names=self.class_names,
        )
