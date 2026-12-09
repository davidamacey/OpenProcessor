"""Triton gRPC backend — scores the actually-deployed TRT engine.

The detector is called as a tensor model (``images`` in, ``output0`` out) on Triton. The frame
engine serves tensor calls to its two text towers only, so a detector of a family it runs natively
(``OP_FRAME_ENGINE_NATIVE_FAMILIES``) is not READY on Triton and the backend refuses it at
construction with that reason, rather than failing on the first image.

This measures the production path (any YOLOv11 TensorRT
model served by Triton), so its accuracy vs the same weights run through
Ultralytics is a real "deployment parity" datapoint, and its latency
reflects real serving. Decode follows the training export's coordinate
convention (normalized [0,1] coords); flip ``coords_normalized`` if a
parity check vs Ultralytics disagrees.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .yolo_post import decode_yolo_v11, detections, letterbox, nms, to_input_tensor


if TYPE_CHECKING:
    import numpy as np

    from .base import Detection


#: Seconds a readiness read and one inference may take (tritonclient ``client_timeout``).
READY_TIMEOUT_S = 10.0
INFER_TIMEOUT_S = 60.0


class ModelNotServedError(RuntimeError):
    """The model is not READY on the Triton server this backend scores."""


class TritonYoloDetector:
    """Run a YOLOv11-format detector served by Triton over gRPC."""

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
        self._client = grpcclient.InferenceServerClient(url=url)
        if not self._client.is_model_ready(model, client_timeout=READY_TIMEOUT_S):
            msg = (
                f'{model} is not READY on the Triton server at {url}; a detector of a family the frame '
                'engine runs natively (OP_FRAME_ENGINE_NATIVE_FAMILIES) has no tensor endpoint there, '
                'so it cannot be scored by this backend'
            )
            raise ModelNotServedError(msg)
        self.model = model
        self.name = name or model
        self.input_name = input_name
        self.output_name = output_name
        self.input_size = input_size
        self.conf = conf
        self.iou = iou
        self.coords_normalized = coords_normalized

    def detect(self, image_rgb: np.ndarray) -> list[Detection]:
        lb, scale, pad = letterbox(image_rgb, self.input_size)
        tensor = to_input_tensor(lb)
        infer_input = self._grpc.InferInput(self.input_name, list(tensor.shape), 'FP32')
        infer_input.set_data_from_numpy(tensor)
        requested = self._grpc.InferRequestedOutput(self.output_name)
        resp = self._client.infer(
            self.model, [infer_input], outputs=[requested], client_timeout=INFER_TIMEOUT_S
        )
        output = resp.as_numpy(self.output_name)
        boxes, scores, class_ids = decode_yolo_v11(
            output,
            scale=scale,
            pad=pad,
            input_size=self.input_size,
            conf_thresh=self.conf,
            coords_normalized=self.coords_normalized,
        )
        keep = nms(boxes, scores, self.iou, class_ids)
        return detections(boxes, scores, class_ids, keep)
