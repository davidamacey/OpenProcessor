"""Render the frame engine's protocol contract (plan 17, section 3, "Contract").

Two files under ``contracts/json/``, read by the native engine and by its contract test:

* ``frame_engine_v1.json``: the tensors, datatypes and shapes, the statuses and their order, the
  plan faults, the outputs of each branch, the decode routes, the request validation rules and the
  ping policy of protocol version 1. It also carries the front's tensor models (``tensor_models``,
  ``tensor_request_rules``, ``tensor_check_order``): the models whose ``ModelInfer`` is one plain
  tensor call with no plan (every model of the native families: the text towers, detectors, SCRFD,
  ArcFace, PP-OCR, the image encoders, the plate reader), tabled from the tracked frame engine
  ``config.pbtxt`` files (pinned by ``tests/test_frame_engine_contract.py``) and answered in the
  KServe v2 binary layout. Every list that exists as a constant in the Python wire module or the
  API's channel options is read from there; what exists only in the engine's front (which
  the layering rule keeps this script from importing: the shapes, the order of its checks, the
  request validation messages, the server's ping interval) is written out here, each pinned to
  the front's behaviour by ``tests/test_frame_engine_contract.py``.
* ``frame_engine_plan_cases.json``: every plan text of ``frame_engine_plan_cases.py`` with the
  answer ``parse_plan`` gives (the parsed plan, or the fault and, but for ``bad_json``, the message
  the front sends as the status details).

A third file, ``frame_engine_source_cases.json``, holds the cases of the one thing the Python
engine does not have: the native engine's optional ``source`` input (``read_by_key`` in the first
file), which names a file the engine reads itself. No Python function defines it, so the cases
are a table (``frame_engine_source_cases.py``) that both Rust sides are held to.

``src/domain/frame_engine_wire.py`` stays the one definition. The native parser is compared with it
on every case.
"""

from __future__ import annotations

import json
import typing
from pathlib import Path
from typing import TYPE_CHECKING, Any

from frame_engine_plan_cases import plan_cases
from frame_engine_source_cases import FAULTS as SOURCE_FAULTS, message, source_cases


if TYPE_CHECKING:
    from collections.abc import Mapping


SCRIPT_REL = 'scripts/codegen/export_api_contracts.py'
MODELS_DIR = Path(__file__).resolve().parents[2] / 'models'
SOURCES = [
    'src/domain/frame_engine_wire.py',
    'src/domain/frame_engine_outputs.py',
    'src/domain/frame_engine_derived.py',
    'src/domain/frame_engine_detectors.py',
    'src/domain/frame_engine_suppression.py',
    'src/domain/derived_keys.py',
    'src/domain/decode_route.py',
    'src/clients/frame_engine.py',
    'src/clients/pe_text_backends.py',
    'models/<name>/config.pbtxt',
    'engine/crates/frame_engine/src/front/tensor.rs',
    'engine/crates/frame_engine/src/front/mod.rs',
    'scripts/codegen/frame_engine_plan_cases.py',
    'scripts/codegen/frame_engine_source_cases.py',
]

#: Tensor shapes (``-1`` is a free dimension), the table the engine's front
#: (``engine/crates/frame_engine/src/front/mod.rs``) serves in ``ModelMetadata``. Written out here;
#: ``tests/native/test_native_front_contract.py`` compares it with the front's answer.
SHAPES: dict[str, list[int]] = {
    'image': [1],
    'plan': [1],
    'boxes': [-1, 4],
    'derived': [1],
    'status': [1],
    'decode_route': [1],
    'branch_status': [1],
    'size': [2],
    'frame': [1],
    'det_boxes': [-1, 4],
    'det_scores': [-1],
    'det_classes': [-1],
    'det_source': [-1],
    'letterbox': [3],
    'det_letterbox': [-1, 3],
    'detector_errors': [1],
    'whole_embedding': [-1],
    'crop_embeddings': [-1, -1],
    'crop_embedded': [-1],
    'blur_sums': [-1, 3],
    'box_exposure': [-1, 3],
    'crop_jpegs': [-1],
    'face_boxes': [-1, 4],
    'face_scores': [-1],
    'face_landmarks': [-1, 10],
    'face_blur_sums': [-1, 3],
    'face_overflow': [1],
    'face_embeddings': [-1, -1],
    'face_embedded': [-1],
    'face_expressions': [-1, 2],
    'face_expressed': [-1],
    'ocr_quads': [-1, 8],
    'ocr_texts': [-1],
    'ocr_scores': [-1],
    'ocr_char_min': [-1],
    'ocr_det_scores': [-1],
    'ocr_overflow': [1],
    'region_boxes': [-1, 4],
    'region_scores': [-1],
    'region_classes': [-1],
    'region_counts': [-1],
    'derivative_jpegs': [-1],
    'derived_names': [-1],
    'thumbhash': [-1],
    'quality_sums': [1, 5],
    'colour_counts': [2, 12],
    'sharpness_grid': [-1, -1, 3],
    'pose_boxes': [-1, 4],
    'pose_keypoints': [-1, -1],
    'pose_scores': [-1],
    'pose_classes': [-1],
    'obb_corners': [-1, 8],
    'obb_boxes': [-1, 4],
    'obb_scores': [-1],
    'obb_classes': [-1],
    'crop_class_ids': [-1, -1],
    'crop_class_scores': [-1, -1],
    'crop_classified': [-1],
}

#: ``ModelInfer`` checks in the order the engine's front (``engine/crates/frame_engine/src/front/mod.rs``) runs them; the first that fails
#: answers. Pinned by ``tests/test_frame_engine_contract.py``.
CHECK_ORDER: list[dict[str, str]] = [
    {'check': 'unknown_model', 'status': 'NOT_FOUND'},
    {'check': 'request_and_plan', 'status': 'INVALID_ARGUMENT'},
    {'check': 'not_ready', 'status': 'UNAVAILABLE'},
    {'check': 'in_flight_cap', 'status': 'RESOURCE_EXHAUSTED'},
]

#: The refusals of a tensor ``ModelInfer`` (``engine/crates/frame_engine/src/front/tensor.rs``): each
#: answers ``INVALID_ARGUMENT`` with the message as its detail; ``{model}``, ``{name}``, ``{got}``,
#: ``{want}``, ``{max}`` and ``{expected}`` are filled in by the front. The wording follows the frame engine's,
#: the status is the contract.
TENSOR_REQUEST_RULES: list[dict[str, str]] = [
    {'id': 'tensor_input_count',
     'message': "expected {expected} inputs but got {got} inputs for model '{model}'"},
    {'id': 'tensor_unknown_input',
     'message': "unexpected inference input '{name}' for model '{model}'"},
    {'id': 'tensor_missing_input',
     'message': "missing inference input '{name}' for model '{model}'"},
    {'id': 'tensor_unknown_output',
     'message': "unexpected inference output '{name}' for model '{model}'"},
    {'id': 'tensor_datatype',
     'message': "inference input data-type is '{got}', model expects '{want}' for '{name}'"},
    {'id': 'tensor_shape',
     'message': "unexpected shape for input '{name}' for model '{model}'. "
                'Expected {want}, got {got}'},
    {'id': 'tensor_batch_size',
     'message': "inference request batch-size must be from 1 to {max} for '{model}'"},
    {'id': 'tensor_batch_mismatch',
     'message': "input '{name}' batch size does not match the other inputs for '{model}'"},
    {'id': 'tensor_byte_size',
     'message': "input byte size mismatch for input '{name}' for model '{model}'. "
                'Expected {want}, got {got}'},
]  # fmt: skip

#: The checks of a tensor ``ModelInfer``, in the order the front runs them (no in-flight cap: a
#: tensor call is not a photo; the model's own bounded queue answers ``RESOURCE_EXHAUSTED``).
TENSOR_CHECK_ORDER: list[dict[str, str]] = [
    {'check': 'unknown_model', 'status': 'NOT_FOUND'},
    {'check': 'request', 'status': 'INVALID_ARGUMENT'},
    {'check': 'not_ready', 'status': 'UNAVAILABLE'},
]


def _config_tensors(entries: Any, datatypes: Any) -> list[dict[str, Any]]:
    return [
        {
            'name': entry.name,
            'datatype': datatypes.Name(entry.data_type).removeprefix('TYPE_'),
            'shape': list(entry.dims),
        }
        for entry in entries
    ]


def tensor_models(models_dir: Path = MODELS_DIR) -> list[dict[str, Any]]:
    """The models whose ``ModelInfer`` is one plain tensor call, answered beside ``frame_engine``
    (cards P4.4 and the tensor front of every family): one entry for each tracked
    ``models/<name>/config.pbtxt`` (the two text towers, the detectors, SCRFD, ArcFace, the PP-OCR
    pair, the PE and MobileCLIP image encoders, the plate reader), read with the frame engine's own
    ``ModelConfig`` message (``tritonclient.grpc.model_config_pb2``, the proto the server parses
    ``config.pbtxt`` with) in name order. ``shape`` leaves out the batch dimension, as a
    ``config.pbtxt`` does (``-1`` is a free dimension); a request's first dimension is the batch,
    from 1 to ``max_batch_size``. Pinned to each file by ``tests/test_frame_engine_contract.py``."""
    from google.protobuf import text_format
    from tritonclient.grpc import model_config_pb2

    datatypes = model_config_pb2.DataType
    found: list[dict[str, Any]] = []
    for path in sorted(models_dir.glob('*/config.pbtxt')):
        config = text_format.Parse(path.read_text(encoding='utf-8'), model_config_pb2.ModelConfig())
        found.append(
            {
                'name': config.name,
                'max_batch_size': config.max_batch_size,
                'inputs': _config_tensors(config.input, datatypes),
                'outputs': _config_tensors(config.output, datatypes),
            }
        )
    return found


#: The request faults of ``parse_request`` (``engine/crates/frame_engine/src/wire/request.rs``). Every one answers
#: ``INVALID_ARGUMENT`` with the message below as its detail (``{name}`` is the input's name); the
#: status is the contract, the wording is what the Python engine says. A plan that does not parse
#: answers the same status with its fault name first (``frame_engine_plan_cases.json``).
REQUEST_RULES: list[dict[str, str]] = [
    {'id': 'raw_contents_count', 'message': 'every input must travel in raw_input_contents'},
    {'id': 'unknown_input', 'message': "unknown input '{name}'"},
    {'id': 'missing_input', 'message': "missing input '{name}'"},
    {'id': 'bytes_input_shape', 'message': '{name} must be BYTES [1]'},
    {'id': 'bytes_input_one_element', 'message': '{name} must hold one element'},
    {'id': 'bytes_length_prefix', 'message': 'BYTES tensor ends inside a length prefix'},
    {'id': 'bytes_element_overrun', 'message': 'BYTES tensor element runs past the end'},
    {'id': 'boxes_datatype_shape', 'message': 'boxes must be FP64 [n, 4]'},
    {'id': 'boxes_byte_size', 'message': 'boxes byte size does not match its shape'},
]

#: The native engine's optional ``source`` input (plan 17, N2): the photo is named by a key and
#: the claim the server made for its file, and the engine reads the file itself from a read-only
#: root. Exactly one of ``image`` and ``source`` travels in a request. The Python engine does not
#: have the input (it refuses it as an unknown input; ``tests/test_frame_engine_contract.py``),
#: so nothing here is in ``inputs`` or ``request_rules`` above, which the Python front is held to.
READ_BY_KEY: dict[str, Any] = {
    'supported_by': ['native'],
    'input': {'name': 'source', 'datatype': 'BYTES', 'shape': [1], 'required': False},
    'replaces_input': 'image',
    'document_fields': [
        {'name': 'key', 'type': 'string'},
        {'name': 'size', 'type': 'integer', 'min': 0, 'max': 2**53 - 1},
        {'name': 'imohash', 'type': 'string', 'form': '32 lowercase hexadecimal characters'},
    ],
    'local_roots': ['landing', 'source', 'projects/<project key>/originals'],
    # the only two derived files the engine reads: the kept still of a video frame (the face of a
    # video is cut from it) and a rendition of a video's poster. A local store directory only
    # (a bucket answers root_not_configured), and the request must carry a ``derived`` input of the
    # same project, or it is refused as ``source_project: '<key>'``
    'derived_sources': [
        'projects/<project key>/derived/video/<video id>/stills/<nine digits>.jpg',
        'projects/<project key>/derived/thumbs/<image id>/<rendition>.jpg',
    ],
    'size_limit': 'OP_FRAME_ENGINE_MAX_MESSAGE_MIB',
    'request_rules': [
        {'id': 'image_and_source', 'message': 'image and source are exclusive: send one'},
        {'id': 'image_or_source_missing', 'message': "missing input 'image' or 'source'"},
    ],
    # every one answers INVALID_ARGUMENT with "<fault>: <repr of the subject>"; the first five are
    # the document's, in the order the checks run, the last one is the engine's settings
    'source_faults': [*SOURCE_FAULTS, 'root_not_configured'],
    # answered as the photo's ``status`` (the answer is a normal one, no gRPC error)
    'photo_statuses': [
        {'status': 'missing', 'when': 'no file has the key under the configured root'},
        {'status': 'changed', 'when': 'the file has another size than the claim, or the claimed '
                                      'size and another sampled hash'},
        {'status': 'too_large', 'when': 'the claimed size is above the message limit; '
                                        'nothing is opened'},
        {'status': 'unreadable', 'when': 'the key resolves outside its root, names no regular '
                                         'file, or the read fails'},
    ],
}  # fmt: skip

#: The server side of the ping policy (the server options of ``engine/crates/frame_engine/src/front/serve.rs``; pinned by
#: ``tests/test_frame_engine_contract.py``): it accepts a ping with no call in flight, this far
#: apart, a third of the API's period.
SERVER_MIN_PING_INTERVAL_MS = 10000

#: The stages a request's seconds are counted in (``engine/crates/frame_engine/src/metrics.rs``, and the
#: label values of ``op_frame_engine_stage_seconds_total``). Pinned by
#: ``tests/test_frame_engine_contract.py``.
STAGES: list[str] = [
    'queue', 'budget', 'decode', 'letterbox', 'detect', 'embed_frame', 'embed_crops',
    'embed_pe_frame', 'embed_pe_crops', 'crop_copy', 'crop_jpeg', 'blur', 'face_letterbox', 'face_detect', 'face_align', 'face_embed',
    'face_blur', 'expression_crop', 'expression_landmarks', 'expression_scores', 'ocr_prep',
    'ocr_detect', 'ocr_boxes', 'ocr_crops', 'ocr_rec', 'ocr_decode', 'derivative_render',
    'derivative_jpeg', 'signals', 'region', 'pose', 'classify_crops', 'obb',
]  # fmt: skip

#: What each stage belongs to in a cost table: the plan branch whose work it is, ``always`` for the
#: work every photo does, or ``derivatives`` for the renditions. ``crop_copy`` and ``crop_jpeg`` are
#: also the stages of a request's own crop cuts and count under ``detect`` with the detection
#: crops; ``blur`` is the detection boxes' sharpness. Mirrored by ``STAGE_BRANCH`` in
#: ``engine/crates/frame_engine/src/photo/clock.rs`` (a test of each pins it to this one) and read by
#: ``scripts/bench/stage_cost.py``.
STAGE_BRANCH: dict[str, str] = {
    'queue': 'always', 'budget': 'always', 'decode': 'always',
    'letterbox': 'detect', 'detect': 'detect', 'crop_copy': 'detect', 'crop_jpeg': 'detect',
    'blur': 'detect',
    'embed_frame': 'embed_frame', 'embed_pe_frame': 'embed_frame',
    'embed_crops': 'embed_crops', 'embed_pe_crops': 'embed_crops',
    'face_letterbox': 'faces', 'face_detect': 'faces', 'face_blur': 'faces',
    'face_align': 'face_embed', 'face_embed': 'face_embed',
    'ocr_prep': 'ocr', 'ocr_detect': 'ocr', 'ocr_boxes': 'ocr', 'ocr_crops': 'ocr',
    'ocr_rec': 'ocr', 'ocr_decode': 'ocr',
    'derivative_render': 'derivatives', 'derivative_jpeg': 'derivatives',
    'signals': 'signals', 'region': 'region', 'pose': 'pose', 'classify_crops': 'classify_crops',
    'obb': 'obb',
    'expression_crop': 'expressions', 'expression_landmarks': 'expressions',
    'expression_scores': 'expressions',
}  # fmt: skip

#: Every series of the engine's metrics endpoint (``engine/crates/frame_engine/src/metrics.rs``):
#: the family name (a counter's exposition adds ``_total``), its kind and its labels. The release
#: acceptance and the dashboards read these names. Pinned by ``tests/test_frame_engine_contract.py``.
METRICS: list[dict[str, Any]] = [
    {'name': 'op_frame_engine_stage_seconds', 'type': 'counter', 'labels': ['stage']},
    {'name': 'op_frame_engine_stage_observations', 'type': 'counter', 'labels': ['stage']},
    {'name': 'op_frame_engine_plan_photos', 'type': 'counter', 'labels': ['plan']},
    {'name': 'op_frame_engine_plan_seconds', 'type': 'counter', 'labels': ['plan']},
    {'name': 'op_frame_engine_in_flight', 'type': 'gauge', 'labels': []},
    {'name': 'op_frame_engine_slab_in_use_bytes', 'type': 'gauge', 'labels': []},
    {'name': 'op_frame_engine_slab_peak_bytes', 'type': 'gauge', 'labels': []},
    {'name': 'op_frame_engine_slab_waits', 'type': 'gauge', 'labels': []},
    {'name': 'op_frame_engine_budget_in_use_bytes', 'type': 'gauge', 'labels': []},
    {'name': 'op_frame_engine_budget_waits', 'type': 'counter', 'labels': ['outcome']},
    {'name': 'op_frame_engine_model_call_errors', 'type': 'counter',
     'labels': ['model', 'code', 'reason']},
    {'name': 'op_frame_engine_request_deadlines', 'type': 'counter', 'labels': ['stage']},
    {'name': 'op_frame_engine_images', 'type': 'counter', 'labels': ['status', 'decode_route']},
    {'name': 'op_frame_engine_context_lost', 'type': 'counter', 'labels': ['code']},
    {'name': 'op_frame_engine_overloads', 'type': 'counter', 'labels': ['cause']},
    {'name': 'op_frame_engine_colour', 'type': 'counter', 'labels': ['outcome']},
    {'name': 'op_frame_engine_colour_table_bytes', 'type': 'gauge', 'labels': []},
    {'name': 'op_frame_engine_video_frames', 'type': 'counter', 'labels': ['kind']},
    {'name': 'op_frame_engine_video_stage_seconds', 'type': 'counter', 'labels': ['stage']},
    {'name': 'op_frame_engine_video_stage_calls', 'type': 'counter', 'labels': ['stage']},
    {'name': 'op_frame_engine_video_blocking_calls', 'type': 'counter', 'labels': ['thread']},
    {'name': 'op_frame_engine_video_decode_errors', 'type': 'counter', 'labels': []},
    {'name': 'op_frame_engine_video_runs', 'type': 'counter', 'labels': ['outcome']},
    {'name': 'op_frame_engine_video_slots_busy', 'type': 'gauge', 'labels': []},
    {'name': 'op_frame_engine_video_ring_slots', 'type': 'gauge', 'labels': []},
    {'name': 'op_frame_engine_video_lookahead', 'type': 'gauge', 'labels': []},
    {'name': 'process_virtual_memory_bytes', 'type': 'gauge', 'labels': []},
    {'name': 'process_resident_memory_bytes', 'type': 'gauge', 'labels': []},
    {'name': 'process_start_time_seconds', 'type': 'gauge', 'labels': []},
    {'name': 'process_cpu_seconds', 'type': 'counter', 'labels': []},
    {'name': 'process_open_fds', 'type': 'gauge', 'labels': []},
    {'name': 'process_max_fds', 'type': 'gauge', 'labels': []},
]  # fmt: skip

#: How engine failures map to gRPC statuses (``FrontService.ModelInfer``).
FAILURE_STATUSES: list[dict[str, str]] = [
    {'failure': 'overload', 'status': 'RESOURCE_EXHAUSTED'},
    {'failure': 'model_server_unavailable', 'status': 'UNAVAILABLE'},
    {'failure': 'cuda_context_lost', 'status': 'UNAVAILABLE'},
    {'failure': 'request_deadline', 'status': 'DEADLINE_EXCEEDED'},
    {'failure': 'engine_error', 'status': 'INTERNAL'},
]


def _dump(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + '\n'


def _tensors(datatypes: Mapping[str, str]) -> list[dict[str, Any]]:
    return [{'name': n, 'datatype': d, 'shape': SHAPES[n]} for n, d in datatypes.items()]


def render_protocol() -> dict[str, Any]:
    from src.clients import frame_engine as client
    from src.domain import (
        decode_route,
        derived_keys,
        frame_engine_outputs as engine_out,
        frame_engine_wire as wire,
    )
    from src.domain.image_geometry import CROP_FILL
    from src.domain.processing_plan import CONDITIONAL
    from src.domain.suppression import MAX_DET

    model_version = str(wire.PROTOCOL_VERSION)
    input_tensors = _tensors(wire.INPUT_DATATYPES)
    for tensor in input_tensors:
        tensor['required'] = tensor['name'] not in wire.OPTIONAL_INPUTS
    return {
        'generated_by': SCRIPT_REL,
        'sources': SOURCES,
        'model': {
            'name': wire.MODEL_NAME,
            'version': model_version,
            'platform': wire.MODEL_NAME,
            'protocol_version': wire.PROTOCOL_VERSION,
            'engine_error_prefix': wire.ENGINE_ERROR_PREFIX,
        },
        'inputs': input_tensors,
        'outputs': _tensors(engine_out.OUTPUT_DATATYPES),
        'always_present_outputs': [
            engine_out.STATUS,
            engine_out.DECODE_ROUTE,
            engine_out.BRANCH_STATUS,
        ],
        'size_output': engine_out.SIZE,
        'outputs_filter': {'applies_to_every_output': True, 'empty_request_means_all': True},
        'implemented_calls': sorted(
            ['ServerLive', 'ServerReady', 'ModelReady', 'ModelMetadata', 'ModelInfer']
        ),
        'unimplemented_calls_status': 'UNIMPLEMENTED',
        'model_ready': {
            'versions_accepted': ['', model_version],
            'false_when': ['unknown_model', 'unknown_version', 'not_ready', 'draining'],
        },
        'check_order': CHECK_ORDER,
        'request_rules': REQUEST_RULES,
        'tensor_models': tensor_models(),
        'tensor_request_rules': TENSOR_REQUEST_RULES,
        'tensor_check_order': TENSOR_CHECK_ORDER,
        'boxes_zero_rows_allowed': True,
        'read_by_key': READ_BY_KEY,
        'failure_statuses': FAILURE_STATUSES,
        'stages': STAGES,
        'stage_branch': STAGE_BRANCH,
        'metrics': METRICS,
        'photo_statuses': [
            wire.STATUS_OK,
            *decode_route.PREP_STATUSES,
            wire.STATUS_DERIVED_FAILED,
        ],
        # the faults of the optional ``derived`` input, in the order the engine checks them
        'derived_faults': list(wire.DERIVED_FAULTS),
        # the optional member of the ``derived`` input that picks the thumbnails' JPEG settings
        'derived_jpeg_class': {
            'field': 'jpeg_class',
            'default': derived_keys.PHOTO_JPEG,
            'classes': [c._asdict() for c in derived_keys.JPEG_CLASSES],
        },
        'decode_routes': [
            wire.DECODED_GPU,
            *(f'cpu_{reason}' for reason in decode_route.CPU_REASONS),
            wire.DECODED_NONE,
        ],
        'branches': list(wire.ENGINE_BRANCHES),
        'built_branches': sorted(wire.BUILT_BRANCHES),
        'branch_outputs': {name: list(names) for name, names in engine_out.BRANCH_OUTPUTS.items()},
        'boxes_crops_outputs': list(engine_out.BOXES_CROPS_OUTPUTS),
        'crops_inline_outputs': list(engine_out.CROPS_OUTPUTS),
        'derivatives': {
            'field': wire.DERIVATIVES,
            'output': engine_out.DERIVATIVE_JPEGS,
            'formats': list(wire.RENDITION_FORMATS),
            'side_range': list(wire.RENDITION_SIDE_RANGE),
            'default_quality': wire.DEFAULT_RENDITION_QUALITY,
        },
        'branch_states': list(typing.get_args(wire.BranchState)),
        'branch_error_reasons': [
            wire.UNSUPPORTED_BRANCH,
            wire.MODEL_ERROR,
            wire.DEPENDENCY_FAILED,
            wire.IMAGE_FAILED,
        ],
        'plan': {
            'faults': list(typing.get_args(wire.PlanFault)),
            'crops_modes': list(typing.get_args(wire.CropsMode)),
            'frame_recipes': list(wire.FRAME_RECIPES),
            'crop_recipes': list(wire.CROP_RECIPES),
            'crop_fill_default': CROP_FILL,
            'ocr_det_limits': list(wire.DET_LIMITS),
            'ocr_max_batch': wire.OCR_MAX_BATCH,
            'ocr_max_det_side': wire.OCR_MAX_DET_SIDE,
            'max_detectors': wire.MAX_DETECTORS,
            'suppression_max_det': MAX_DET,
            'conditional_branches': sorted(CONDITIONAL),
            'expression_columns': list(engine_out.FACE_EXPRESSION_COLUMNS),
            'max_given_faces': wire.MAX_GIVEN_FACES,
            'json_rules': {
                'version_is_the_integer': wire.PROTOCOL_VERSION,
                'nan_and_infinity_literals': 'bad_json',
                'duplicate_keys': 'bad_json',
                'version_other_than_the_integer': 'bad_version',
            },
        },
        'ping_policy': {
            'client_keepalive_time_ms': client.ENGINE_KEEPALIVE_TIME_MS,
            'client_pings_without_calls': True,
            'server_permits_pings_without_calls': True,
            'server_min_ping_interval_ms': SERVER_MIN_PING_INTERVAL_MS,
            'server_sends_goaway_too_many_pings': False,
        },
    }


def render_plan_cases() -> dict[str, Any]:
    from src.domain import frame_engine_wire as wire

    cases = []
    for case_id, text, has_boxes, derived_work in plan_cases():
        case: dict[str, Any] = {
            'id': case_id,
            'plan': text,
            'has_boxes': has_boxes,
            'derived_work': derived_work,
        }
        try:
            plan = wire.parse_plan(text, has_boxes=has_boxes, derived_work=derived_work)
        except wire.EnginePlanError as exc:
            case['fault'] = exc.fault
            if exc.fault != 'bad_json':
                # the text of a malformed document is the Python JSON decoder's own wording
                case['message'] = str(exc)
        else:
            case['parsed'] = json.loads(plan.to_json())
        cases.append(case)
    return {'generated_by': SCRIPT_REL, 'sources': SOURCES, 'cases': cases}


def render_source_cases() -> dict[str, Any]:
    cases = []
    for raw in source_cases():
        case = dict(raw)
        if 'fault' in case:
            detail = message(case)
            if detail is not None:
                case['message'] = detail
            case.pop('subject', None)
        else:
            case['built'] = json.dumps(
                {'imohash': case['imohash'], 'key': case['key'], 'size': case['size']},
                sort_keys=True,
            )
        cases.append(case)
    return {'generated_by': SCRIPT_REL, 'sources': SOURCES, 'cases': cases}


def render_protocol_json() -> str:
    return _dump(render_protocol())


def render_plan_cases_json() -> str:
    return _dump(render_plan_cases())


def render_source_cases_json() -> str:
    return _dump(render_source_cases())
