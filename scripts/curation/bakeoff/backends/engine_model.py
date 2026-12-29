"""Tensor-model gRPC backend: scores the actually-deployed model of a detector.

The detector is called as a tensor model (``images`` in, ``output0`` out) on the frame engine
(``OP_FRAME_ENGINE_URL``, KServe v2 gRPC); the input's datatype (``UINT8`` pixels or ``FP32`` 0..1) is
read from the model's metadata.

This measures the production path (any detector the engine serves), so its accuracy vs the same
weights run through Ultralytics is a real "deployment parity" datapoint, and its latency
reflects real serving. The output is decoded by
:func:`.yolo_post.decode_output`: the fused ``[1, 300, 6]`` rows every served detector returns (no NMS), or the
older ``[1, 4+nc, N]`` grid in the training export's coordinate convention (normalized [0,1] coords; flip
``coords_normalized`` if a parity check vs Ultralytics disagrees).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.clients.engine_control import EngineControlError
from src.clients.model_residency import ensure_loaded_sync
from src.config.engine_client import engine_headers
from src.config.frame_engine import frame_engine_url
from src.services.models import residency

from .yolo_post import decode_output, letterbox, to_input_tensor


if TYPE_CHECKING:
    from .base import Detection


#: Seconds a readiness read and one inference may take (tritonclient ``client_timeout``).
READY_TIMEOUT_S = 10.0
INFER_TIMEOUT_S = 60.0


class ModelNotServedError(RuntimeError):
    """The model is not READY on the engine, or takes pixels this backend cannot feed."""


class EngineYoloDetector:
    """Run a YOLOv11-format detector served over gRPC by the frame engine."""

    runtime = 'frame-engine'
    # Model metadata carries no class names: a multi-class model
    # needs an explicit class map (see class_map.py, rule 5).
    class_names: dict[int, str] | None = None

    def __init__(
        self,
        *,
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
        from tritonclient.utils import InferenceServerException

        self._grpc = grpcclient
        url = frame_engine_url()
        self._client = grpcclient.InferenceServerClient(url=url)
        # the engine unloads an idle or crowded-out model: ask for it, as every other caller does
        try:
            ensure_loaded_sync(self._client, model, make_room=residency.make_room_sync(url))
        except (InferenceServerException, EngineControlError) as exc:
            msg = f'{model} cannot be loaded on the engine at {url}: {exc}'
            raise ModelNotServedError(msg) from exc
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
        metadata = self._client.get_model_metadata(
            model, client_timeout=READY_TIMEOUT_S, headers=engine_headers()
        )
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
            self.model,
            [infer_input],
            outputs=[requested],
            client_timeout=INFER_TIMEOUT_S,
            headers=engine_headers(),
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
