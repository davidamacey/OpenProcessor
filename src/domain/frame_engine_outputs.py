"""Frame engine protocol, version 1: the output tensors, their KServe datatypes and the outputs of
each branch, shared by the engine and the API.

The plan and its parser are :mod:`src.domain.frame_engine_wire`; this module holds only the names
an answer carries, so a reader of the answer needs no plan code. Pure constants, standard library
only, so the engine image carries this module without the API.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Mapping

# Outputs
STATUS = 'status'
DECODE_ROUTE = 'decode_route'
FRAME = 'frame'
BRANCH_STATUS = 'branch_status'
SIZE = 'size'
DET_BOXES = 'det_boxes'
DET_SCORES = 'det_scores'
DET_CLASSES = 'det_classes'
#: Per kept box, the index of the detector that gave it (0 is the main one).
DET_SOURCE = 'det_source'
LETTERBOX = 'letterbox'
#: One ``[scale, pad_w, pad_h]`` row per detector of the plan, in plan order (row 0 equals
#: ``letterbox``); a detector that failed has a zero row.
DET_LETTERBOX = 'det_letterbox'
#: A JSON list ``[{"detector": 2, "error": "<text>"}]`` of the later detectors that failed; ``[]``
#: when none did.
DETECTOR_ERRORS = 'detector_errors'
WHOLE_EMBEDDING = 'whole_embedding'
CROP_EMBEDDINGS = 'crop_embeddings'
CROP_EMBEDDED = 'crop_embedded'
BLUR_SUMS = 'blur_sums'
#: ``[pixels, dark, bright]`` per row of ``blur_sums``, same rows: the grey values at or below 5 and
#: at or above 250 inside the box (the frame's row first).
BOX_EXPOSURE = 'box_exposure'
CROP_JPEGS = 'crop_jpegs'
FACE_BOXES = 'face_boxes'
FACE_SCORES = 'face_scores'
FACE_LANDMARKS = 'face_landmarks'
FACE_BLUR_SUMS = 'face_blur_sums'
FACE_OVERFLOW = 'face_overflow'
FACE_EMBEDDINGS = 'face_embeddings'
FACE_EMBEDDED = 'face_embedded'
#: FP32 ``[n, 2]`` of the branch ``expressions``: per face, in the order of ``face_boxes`` (or of the
#: plan's ``expressions.given``), the columns :data:`FACE_EXPRESSION_COLUMNS` (``eyes_closed`` = the lower
#: of ``eyeBlinkLeft`` and ``eyeBlinkRight``, ``smile`` = the mean of ``mouthSmileLeft`` and
#: ``mouthSmileRight``, each 0 to 1); NaN in the rows of the faces not judged.
FACE_EXPRESSIONS = 'face_expressions'
#: BOOL ``[n]`` of the branch ``expressions``: whether the face was judged (it has the detector's five
#: points, both sides of its box are at least ``min_side_px``, and the landmarker found a face in its
#: crop). A face not judged has no score: absent, never zero.
FACE_EXPRESSED = 'face_expressed'
#: The columns of :data:`FACE_EXPRESSIONS`, in order.
FACE_EXPRESSION_COLUMNS = ('eyes_closed', 'smile')
OCR_QUADS = 'ocr_quads'
OCR_TEXTS = 'ocr_texts'
OCR_SCORES = 'ocr_scores'
OCR_CHAR_MIN = 'ocr_char_min'
OCR_DET_SCORES = 'ocr_det_scores'
OCR_OVERFLOW = 'ocr_overflow'
REGION_BOXES = 'region_boxes'
REGION_SCORES = 'region_scores'
REGION_CLASSES = 'region_classes'
REGION_COUNTS = 'region_counts'
DERIVATIVE_JPEGS = 'derivative_jpegs'
DERIVED_NAMES = 'derived_names'
#: One element: the photo's ThumbHash placeholder (at most 100 bytes), made from the frame the
#: engine holds and answered only with ``derived``; left out when the photo cannot give one.
THUMBHASH = 'thumbhash'
#: INT64 ``[1, 5]`` of the branch ``signals``: pixels, Laplacian sum, Laplacian sum of squares, dark
#: count (grey <= 5) and bright count (grey >= 250) of the photo's picture at a long edge of at
#: most 1024 px (run R5's definitions, the grey of ``lap_sums``). The reader reduces it: sharpness =
#: ``(n * squares - sum^2) / n^2`` (0.0 under 2 pixels on a side, as R5's ``laplacian_variance``);
#: low = dark / n; high = bright / n; exposure = ``max(low, high)``, so ``exposure > 0.25`` is R5's
#: "exposure bad".
QUALITY_SUMS = 'quality_sums'
#: INT64 ``[2, 12]`` of the branch ``signals``: the pixels of the same picture in each class, the eleven
#: basic colours in :data:`src.domain.colours.PALETTE` order and then unnamed; row 0 is the whole picture,
#: row 1 its centre box. The reader keeps up to three colours (``pick_colours``).
COLOUR_COUNTS = 'colour_counts'
#: INT64 ``[rows, cols, 3]`` of the branch ``signals``: the same picture cut into a grid of cells,
#: each ``pixels, Laplacian sum, Laplacian sum of squares`` with the Laplacian mirrored at the cell's
#: own edge (``lap_sums`` of each rectangle, so the cells do not add up to ``quality_sums``). The
#: long side has 32 cells (fewer when it has fewer pixels), the short side ``round(32 * short /
#: long)`` (half up, at least 1, at most its pixels); cell ``k`` of an axis of ``n`` cells over
#: ``side`` pixels spans ``k * side // n`` to ``(k + 1) * side // n``. Rows run top to bottom.
SHARPNESS_GRID = 'sharpness_grid'
#: FP32 ``[n, 4]`` of the branch ``pose``: each person box as ``x1, y1, x2, y2``, normalized to the
#: displayed photo (after orientation), each value clamped to 0 to 1.
POSE_BOXES = 'pose_boxes'
#: FP32 ``[n, K * 3]`` of the branch ``pose``: the ``K`` key points of each box in the model's order
#: (``K`` is the model's ``kpt_shape[0]``), as ``x, y, visibility`` triples; ``x`` and ``y`` are
#: normalized to the displayed photo and clamped to 0 to 1, visibility is the model's, 0 to 1.
POSE_KEYPOINTS = 'pose_keypoints'
#: FP32 ``[n]`` of the branch ``pose``: each box's score.
POSE_SCORES = 'pose_scores'
#: INT32 ``[n]`` of the branch ``pose``: each box's class id in the pose model's own classes.
POSE_CLASSES = 'pose_classes'

#: FP32 ``[n, 8]`` of the branch ``obb``: per box four corners as ``x1, y1, .., x4, y4``, normalized
#: to the displayed photo (after orientation) and NOT clamped (a corner of a box at the edge may lie
#: outside 0 to 1). The box is taken to its canonical form first (the longer side is the width, the
#: angle is in ``[-pi/4, 3pi/4)``, a square's in ``[-pi/4, pi/4)``), and the corners are in the order
#: of Ultralytics ``ops.xywhr2xyxyxyxy``: with ``u`` half the width along the angle and ``v`` half the
#: height across it, ``c+u+v``, ``c+u-v``, ``c-u-v``, ``c-u+v`` (at angle 0 bottom-right, top-right,
#: top-left, bottom-left).
OBB_CORNERS = 'obb_corners'
#: FP32 ``[n, 4]``: each box's upright bounds ``x1, y1, x2, y2``, normalized and clamped to 0 to 1.
#: A box with a clamped side under 2e-6 of the displayed photo's is in none of the four outputs: it has
#: no area, or would have none once the API rounds it to six decimals. The four outputs' rows are
#: aligned and come best score first, at most the plan's ``max_det`` of them, 300 when it gives none.
OBB_BOXES = 'obb_boxes'
#: FP32 ``[n]`` of the branch ``obb``: each box's score.
OBB_SCORES = 'obb_scores'
#: INT32 ``[n]`` of the branch ``obb``: each box's class id in the rotated-box model's own classes.
OBB_CLASSES = 'obb_classes'

#: INT32 ``[n, top_k]`` of the branch ``classify_crops``: the best classes of each box of the crop
#: list (the detectors' boxes, then the pose model's, then the rotated boxes' bounds, or the given
#: boxes), best first, ties to the lower
#: class number; the numbers are the classifier's own.
CROP_CLASS_IDS = 'crop_class_ids'
#: FP32 ``[n, top_k]``: the probability of each class of :data:`CROP_CLASS_IDS`.
CROP_CLASS_SCORES = 'crop_class_scores'
#: BOOL ``[n]``: whether the box was sent to the classifier. A box not sent has zero rows above.
CROP_CLASSIFIED = 'crop_classified'

OUTPUT_DATATYPES: Mapping[str, str] = {
    STATUS: 'BYTES',
    DECODE_ROUTE: 'BYTES',
    BRANCH_STATUS: 'BYTES',
    SIZE: 'INT32',
    FRAME: 'INT32',
    DET_BOXES: 'FP32',
    DET_SCORES: 'FP32',
    DET_CLASSES: 'INT32',
    DET_SOURCE: 'INT32',
    LETTERBOX: 'FP64',
    DET_LETTERBOX: 'FP64',
    DETECTOR_ERRORS: 'BYTES',
    WHOLE_EMBEDDING: 'FP32',
    CROP_EMBEDDINGS: 'FP32',
    CROP_EMBEDDED: 'BOOL',
    BLUR_SUMS: 'INT64',
    BOX_EXPOSURE: 'INT64',
    CROP_JPEGS: 'BYTES',
    FACE_BOXES: 'FP32',
    FACE_SCORES: 'FP32',
    FACE_LANDMARKS: 'FP32',
    FACE_BLUR_SUMS: 'INT64',
    FACE_OVERFLOW: 'INT32',
    FACE_EMBEDDINGS: 'FP32',
    FACE_EMBEDDED: 'BOOL',
    FACE_EXPRESSIONS: 'FP32',
    FACE_EXPRESSED: 'BOOL',
    OCR_QUADS: 'FP32',
    OCR_TEXTS: 'BYTES',
    OCR_SCORES: 'FP32',
    OCR_CHAR_MIN: 'FP32',
    OCR_DET_SCORES: 'FP32',
    OCR_OVERFLOW: 'INT32',
    REGION_BOXES: 'FP64',
    REGION_SCORES: 'FP64',
    REGION_CLASSES: 'INT32',
    REGION_COUNTS: 'INT32',
    DERIVATIVE_JPEGS: 'BYTES',
    DERIVED_NAMES: 'BYTES',
    THUMBHASH: 'BYTES',
    QUALITY_SUMS: 'INT64',
    COLOUR_COUNTS: 'INT64',
    SHARPNESS_GRID: 'INT64',
    POSE_BOXES: 'FP32',
    POSE_KEYPOINTS: 'FP32',
    POSE_SCORES: 'FP32',
    POSE_CLASSES: 'INT32',
    OBB_CORNERS: 'FP32',
    OBB_BOXES: 'FP32',
    OBB_SCORES: 'FP32',
    OBB_CLASSES: 'INT32',
    CROP_CLASS_IDS: 'INT32',
    CROP_CLASS_SCORES: 'FP32',
    CROP_CLASSIFIED: 'BOOL',
}

BRANCH_OUTPUTS: Mapping[str, tuple[str, ...]] = {
    # boxes of every detector, the main one's first, each in the letterboxed input pixels of its own
    # detector (``det_source`` names it, ``det_letterbox`` has its letterbox); ``detector_errors``
    # names the later detectors that failed. A one-detector plan answers them too.
    'detect': (
        DET_BOXES,
        DET_SCORES,
        DET_CLASSES,
        LETTERBOX,
        BLUR_SUMS,
        BOX_EXPOSURE,
        DET_SOURCE,
        DET_LETTERBOX,
        DETECTOR_ERRORS,
    ),
    # the pose model's boxes of the whole photo; with ``embed_crops`` or ``crops: inline`` the
    # crop list is the detector's boxes and then these, in this order (``crop_embeddings`` and
    # ``crop_jpegs`` rows follow it)
    'pose': (POSE_BOXES, POSE_KEYPOINTS, POSE_SCORES, POSE_CLASSES),
    # the rotated boxes of the whole photo; their upright bounds follow the pose model's boxes in the
    # crop list
    'obb': (OBB_CORNERS, OBB_BOXES, OBB_SCORES, OBB_CLASSES),
    'embed_frame': (WHOLE_EMBEDDING,),
    'embed_crops': (CROP_EMBEDDINGS, CROP_EMBEDDED),
    'classify_crops': (CROP_CLASS_IDS, CROP_CLASS_SCORES, CROP_CLASSIFIED),
    # boxes [n, 4] and landmarks [n, 10] (five x, y) in source pixels of the oriented frame, best
    # score first; blur sums [n, 3] as ``blur_sums``; overflow [1]: faces past ``max_faces``
    'faces': (FACE_BOXES, FACE_SCORES, FACE_LANDMARKS, FACE_BLUR_SUMS, FACE_OVERFLOW),
    # vectors [m, dim] of the faces marked in ``face_embedded`` [n] (a degenerate landmark set is not)
    'face_embed': (FACE_EMBEDDINGS, FACE_EMBEDDED),
    # eyes-closed and smile per face, and which faces were judged (no landmark is answered)
    'expressions': (FACE_EXPRESSIONS, FACE_EXPRESSED),
    # One row per text line, in reading order: ``ocr_quads`` [n, 8] (x, y of the top-left,
    # top-right, bottom-right, bottom-left corner, pixels of the oriented frame), ``ocr_texts`` [n],
    # ``ocr_scores`` [n] (mean probability of the decoded characters), ``ocr_char_min`` [n] (the
    # lowest), ``ocr_det_scores`` [n] (the detector's mean map value in the box); ``ocr_overflow``
    # [1]: lines past ``max_lines`` that were detected and dropped (the lowest detector scores).
    'ocr': (OCR_QUADS, OCR_TEXTS, OCR_SCORES, OCR_CHAR_MIN, OCR_DET_SCORES, OCR_OVERFLOW),
    # the detector run inside each given box (the request input ``boxes``): rows of 4 normalised to
    # the given box, a score and a class each, and how many rows each given box has
    'region': (REGION_BOXES, REGION_SCORES, REGION_CLASSES, REGION_COUNTS),
    # the quality picture's five sums, its colour counts, one row each, and its sharpness grid
    'signals': (QUALITY_SUMS, COLOUR_COUNTS, SHARPNESS_GRID),
}
CROPS_OUTPUTS: tuple[str, ...] = (CROP_JPEGS,)
#: The frame's blur and exposure rows, then one per given box in input order (``detect::blur_sums``,
#: ``detect::box_exposure``), answered by a plan that cuts crops from the request's ``boxes`` (it runs
#: ``embed_crops`` or has ``crops: inline``, and not ``detect``, whose answer already holds them).
BOXES_CROPS_OUTPUTS: tuple[str, ...] = (BLUR_SUMS, BOX_EXPOSURE)
