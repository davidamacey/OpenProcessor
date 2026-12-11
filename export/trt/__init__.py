"""TensorRT engines of the frame engine's networks: the ONNX cut, the build and the ``engine.json`` key.

The frame engine runs each network's trunk on a TensorRT engine built at install on the user's card and
every rule around it (box decode, NMS) in its own kernels (plan ``docs/design/v080_rust/09_tensorrt_executor_plan.md``
sections 3.2 and 4). This package turns the pinned source of a model into that engine and writes the key that
lets the engine refuse a stale one:

- ``engine_key``: ``engine.json`` (schema 1), the key digest, and every refusal of plan section 4.4;
- ``onnx_cut``: the ONNX of the network cut at the tail, and the ``uint8`` input prefix lives in ``uint8_input``;
- ``calibration``: the public photos the FP16 AutoCast bake observes;
- ``sources/<family>``: where a family's ONNX comes from and how its cut is named (YOLO here);
- ``backend``: the TensorRT and ModelOpt calls behind one small interface (a test replaces it), the card checks;
- ``build_engines``: the install step (``python export/trt/build_engines.py --needed FILE``).

TensorRT and ModelOpt are imported where an engine is built, never at import, so the key and the cut run (and
are tested) with neither installed.
"""
