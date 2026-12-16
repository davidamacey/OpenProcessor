"""Detection-cascade heuristics and Triton model wiring, as data.

Replaces hardcoded per-domain constants in the detection cascade and
verification modules (see ``docs/design/curation_design_rationale.md``
§2.3 for the design rationale, including known gaps in how generic the
shipped defaults are today). A ``DetectionProfile`` instance describes
one detectable "region of interest" type (a barcode, a
defect on a manufactured part, a tag on livestock, …); a deployment constructs its own
instance — or loads one from a profile file (see
``examples/region_profiles/``) — instead of forking the
detection-cascade code. No region type ships built in: with no active
profile configured, region detection stays off.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any

from src.config.env import (
    EnvError,
    env_names_with_prefix,
    env_raw,
    parse_bool,
    parse_float,
    parse_int,
)


if TYPE_CHECKING:
    from collections.abc import Mapping


#: The ``text_recognizer`` values: ``ocr`` is the text detector plus recogniser of the engine's
#: ``ocr`` branch (today's reader); ``line_reader`` reads the whole region cut as one line with the
#: model ``text_line_reader_model``; ``pair`` reads the cut with both, PP-OCR and the line reader, and
#: folds the two readings into one text with an agreement (``resolve_reader_pair``). Unlike
#: ``line_reader``, a ``pair`` profile still works when the line reader is not installed: it reads
#: with PP-OCR alone.
TEXT_RECOGNIZERS: tuple[str, ...] = ('ocr', 'line_reader', 'pair')

#: The ``text_vote_method`` values: ``off`` writes no vote; ``best_frame`` gives every frame of a group
#: the reading with the highest weakest-character confidence; ``aligned_vote`` is the
#: confidence-weighted vote over readings aligned to their medoid (``src/domain/region_text.py``).
TEXT_VOTE_METHODS: tuple[str, ...] = ('off', 'best_frame', 'aligned_vote')
#: The ``text_vote_basis`` values: which photos count as frames of one object. ``near_dup`` is the
#: current item-level near-duplicate group; ``capture_window`` is that group cut where two photos
#: were taken more than ``text_vote_window_s`` apart.
TEXT_VOTE_BASES: tuple[str, ...] = ('near_dup', 'capture_window')


@dataclass(frozen=True)
class DetectionProfile:
    """Aspect/area heuristics and Triton model identity for one region type.

    ``text_pattern`` is a plain ``str``, not a compiled ``re.Pattern`` —
    a frozen dataclass holding a compiled pattern is not cleanly
    serializable and breaks dataclass equality in tests. Compile it once
    at module scope in the consumer instead.
    """

    name: str
    detector_model: str = ''
    detector_version: str = '1'
    input_size: int = 640
    confidence_floor: float = 0.4
    batch_limit: int = 16
    # Multi-box candidate selection (src/services/detection/
    # region_candidates.py select_region_candidates): greedy class-
    # agnostic NMS IoU threshold across an item's candidates, and the
    # max candidates kept per item after NMS. ``confidence_floor``
    # above doubles as the selection floor (``min_score``) -- one
    # per-detector-leg threshold, not a second one.
    #
    # default is 1, matching
    # the opt-in rule: multi-box is opt-in per profile,
    # never silently on. The spec's field name is ``max_regions_per_item``
    # (a deployment sets it > 1 explicitly to enable multi-box).
    region_nms_iou: float = 0.5
    max_regions_per_item: int = 1
    letterbox_fill: tuple[int, int, int] = (114, 114, 114)
    text_hint_aspect_min: float = 1.5
    text_hint_aspect_max: float = 7.0
    text_hint_rec_floor: float = 0.70
    text_hint_len_min: int = 4
    text_hint_len_max: int = 10
    # OCR text-hint re-pass after a segmenter miss: locate text on the item
    # crop and re-prompt the segmenter on a sub-crop around it. Runs only
    # when this is on and the segmenter leg is enabled (see ``text_hint_active``).
    # Independent of ``text_reader``: the hint can locate a text-bearing region
    # without storing its text.
    text_hint_enabled: bool = True
    # Require both a letter and a digit in a text-hint candidate's text.
    # Off by default; a profile whose region text always mixes the two
    # turns it on to reject lettering-only / number-only matches.
    text_hint_require_letters_and_digits: bool = False
    auto_confirm_aspect: tuple[float, float] = (0.5, 7.0)
    auto_confirm_area_frac: tuple[float, float] = (0.001, 0.40)
    text_pattern: str = r'[A-Z0-9 -]{2,}'

    # Detector identity strings.
    segmenter_name: str = 'sam3'
    segmenter_version: str = '1'
    human_detector_name: str = 'human'
    human_detector_version: str = '1'

    # OCR wiring.
    ocr_rec_model: str = 'paddleocr_rec_trt_uint8'
    ocr_rec_version: str = '1'
    # Which recogniser reads a region cut (``TEXT_RECOGNIZERS``). ``line_reader`` and ``pair`` need a
    # model and a version below; both stay empty otherwise. ``pair`` ignores ``text_confident_char_min``
    # (the tier comes from the two readers' agreement).
    text_recognizer: str = 'ocr'
    text_line_reader_model: str = ''
    text_line_reader_version: str = ''
    # Region-text reader (src/services/detection/region_text.py). Which
    # reader fills ``region_text``: 'vlm' (the verify call's reading),
    # 'ocr' (the OCR pipeline on the region crop), 'vlm_then_ocr' (OCR
    # when the VLM read nothing), 'both' (store both readings and flag a
    # disagreement), 'none' (a text-free region: no reader runs and no
    # region text is stored). With no VLM configured every text-reading
    # mode reads via OCR.
    text_reader: str = 'vlm_then_ocr'
    # Region crop fed to the OCR reader: the region box grown by this
    # fraction of its width/height on each side, clipped to the item crop.
    text_crop_margin: float = 0.05
    # Region crops shorter than this are upscaled to it (and centered on
    # a detector-sized canvas) before OCR; small text otherwise blurs past
    # what the text detector finds.
    text_crop_min_height: int = 56
    # Dominant-text selection: keep lines at least this fraction of the
    # tallest line's height; drop lines centered in this outer band of
    # the crop.
    text_min_height_ratio: float = 0.6
    text_border_margin: float = 0.08
    # Normalization: uppercase, then keep only characters matching the
    # one-character regex ``text_charset`` ('' keeps every non-space
    # character); kept pieces are joined with ``text_join``.
    text_uppercase: bool = False
    text_charset: str = ''
    text_join: str = ' '
    # Accepted reading length (after normalization, spaces not counted);
    # text_len_max=0 means unbounded.
    text_len_min: int = 1
    text_len_max: int = 0
    # Words dropped from every line before selection (compared normalized).
    text_stopwords: frozenset[str] = field(default_factory=frozenset)
    # Minimum recognition score of the weakest kept line.
    text_min_confidence: float = 0.0
    # Reading validity (src/services/detection/region_text_rules.py),
    # applied to every reader's reading before one is chosen. A reading
    # failing a rule is no reading at all. ``text_format``: optional regex
    # the normalized reading must fully match ('' = any).
    # ``text_placeholders``: readings that are never real text (e.g. a
    # prompt's example value; the active prompt pack's quoted examples are
    # added automatically). ``text_reject_sequences``: reject a reading
    # that is one repeated character or one ascending / descending run
    # ("999", "123456", "XYZ") -- stock "I can't read it" answers.
    text_format: str = ''
    text_placeholders: frozenset[str] = field(default_factory=frozenset)
    text_reject_sequences: bool = False
    # Fold map for matching only (``src/domain/region_text.py``): characters a
    # reader confuses (O and 0), upper-case, one character each. Never rewrites
    # the shown text.
    text_confusables: dict[str, str] = field(default_factory=dict)
    # Plate text: the profile's regions carry plate text, so the library's mode
    # (``OP_PLATE_TEXT_MAX_MODE`` and the project's policy) decides whether a reading is read,
    # stored and shown. ``text_confident_char_min`` is the per-character minimum probability from
    # which a reading is ``confident``; 0.0 means the profile has no confident tier.
    plate_text: bool = False
    text_confident_char_min: float = 0.0
    # The vote over the frames of one object (``TEXT_VOTE_METHODS``, ``TEXT_VOTE_BASES``). ``off``
    # keeps every frame's own reading (run R7 did not measure a gain). ``text_vote_window_s`` only
    # applies to the ``capture_window`` basis; a group needs ``text_vote_min_frames`` photos with a
    # reading to vote.
    text_vote_method: str = 'off'
    text_vote_basis: str = 'capture_window'
    text_vote_window_s: float = 5.0
    text_vote_min_frames: int = 2
    # Searchable per-item text (``src/domain/item_text.py``): whether the worker stores every OCR
    # line read on an item crop (``GET /crops?item_text=``), and the recognition score under which a
    # line is not stored. Effective only while the profile reads text (``text_reader`` is not
    # ``none``).
    item_text_enabled: bool = True
    item_text_min_confidence: float = 0.5
    segmenter_text_prompt: str = ''
    secondary_shape_groups: frozenset[str] = field(default_factory=frozenset)
    # Region profiles only: the item class names (matched against an item's
    # ``class_name`` or ``proposal_name``, case-insensitively) that get the
    # region stage. Empty = every item.
    parent_classes: frozenset[str] = field(default_factory=frozenset)
    # Region profiles only: learned per-class hit-rate gate on the segmenter
    # (tier 3 of ``segmenter_gate.decide``; off by default). After
    # ``gate_hit_miss_threshold`` misses in an item class's last
    # ``gate_hit_window`` segmenter calls the class is only SAMPLED at
    # ``gate_hit_sample_floor`` so it can recover; every skip is stamped on
    # the item. Never applies to an item whose class a human owns or validated.
    gate_hit_rate: bool = False
    gate_hit_window: int = 20
    gate_hit_miss_threshold: int = 15
    gate_hit_sample_floor: float = 0.1
    # Ingest primary only: does this model's class space *be* the class
    # registry? False (the default) = it is a generic proposer (e.g. COCO)
    # whose class ids mean nothing in the registry, so its detections are
    # always unlabeled proposals and a secondary / VLM / human assigns the
    # class. True = confident detections take their class id from the
    # registry directly.
    assigns_class: bool = False
    # Ingest primary only: labels.txt-style file naming the model's own
    # classes (line index = class id), recorded as the proposal name.
    labels_path: str = ''
    # The registry class name this profile's detections should be treated
    # as (e.g. 'defect'), so generic code (class merge guards,
    # training presets, export pairing scans) can special-case "the
    # region class" without hardcoding a domain name. '' (default) means
    # no region class name is configured -- callers must degrade to "not
    # applicable" rather than assume any particular class.
    region_class_name: str = ''
    # Human-readable label for UI surfaces that mention "the region type"
    # (e.g. the review-queue tab title). '' (default) means the caller
    # falls back to a generic label such as "Regions".
    display_name: str = ''
    # The same label for one region (e.g. "Plate" for "Confirm Plate").
    # '' (default) means the caller falls back to "Region".
    display_name_singular: str = ''

    @property
    def reads_text(self) -> bool:
        """``False`` for a text-free profile (``text_reader='none'``)."""
        return self.text_reader != 'none'

    def text_hint_active(self, segmenter_enabled: bool) -> bool:
        """Whether the OCR text-hint re-pass runs for this profile."""
        return self.text_hint_enabled and segmenter_enabled

    @classmethod
    def from_env(
        cls,
        prefix: str,
        *,
        name: str = 'region',
        base: DetectionProfile | None = None,
    ) -> DetectionProfile:
        """Build a :class:`DetectionProfile` from the ``{prefix}*`` process environment, as
        :meth:`from_values` reads them.

        Prefixes in use: ``OP_INGEST_PRIMARY_`` / ``OP_INGEST_SECONDARY_`` (ingest item detectors,
        ``routers/curation/ingest.py``).
        """
        values = {var: env_raw(var) or '' for var in env_names_with_prefix(prefix)}
        return cls.from_values(values, prefix, name=name, base=base)

    @classmethod
    def from_values(
        cls,
        values: Mapping[str, str],
        prefix: str,
        *,
        name: str = 'region',
        base: DetectionProfile | None = None,
    ) -> DetectionProfile:
        """Build a :class:`DetectionProfile` from ``{prefix}<FIELD>`` entries of ``values`` (the
        environment, or the values the upgrade imports).

        Every field is optional; a missing entry falls back to the dataclass default for that
        field. ``name`` has no dataclass default (it is the one required field), so it falls back to
        the ``name`` keyword argument instead when ``{prefix}NAME`` is missing.

        Non-``str`` fields are parsed from their entry's string value by inspecting the *default*
        value's type: ``bool`` from ``1/true/yes/on``, ``int``/``float`` via their constructors, a
        ``tuple`` from a comma-separated list (each element converted to the tuple's own element
        type), and a ``frozenset`` from a comma-separated list of strings. A blank entry of a
        number or boolean keeps the default. An entry that cannot be read raises :class:`EnvError`
        naming it.

        ``base``, when given, supplies the fallback value for every field instead of the dataclass
        defaults (including ``name``) -- used to layer overrides on top of a selected profile.
        """
        defaults = base if base is not None else cls(name=name)
        overrides: dict[str, Any] = {'name': defaults.name}
        for f in fields(defaults):
            var = f'{prefix}{f.name.upper()}'
            raw = values.get(var)
            if raw is None:
                continue
            current = getattr(defaults, f.name)
            text = raw.strip()
            if isinstance(current, bool):
                overrides[f.name] = parse_bool(var, text) if text else current
            elif isinstance(current, int):
                overrides[f.name] = parse_int(var, text) if text else current
            elif isinstance(current, float):
                overrides[f.name] = parse_float(var, text) if text else current
            elif isinstance(current, tuple):
                item_type = type(current[0]) if current else str
                overrides[f.name] = tuple(_list_items(var, raw, item_type, keep_empty=True))
            elif isinstance(current, dict):
                overrides[f.name] = _json_str_map(var, raw)
            elif isinstance(current, frozenset):
                # Element type from the annotation (an empty default carries
                # none): ``frozenset[int]`` fields parse ints.
                elem = int if 'int' in str(f.type) else str
                overrides[f.name] = frozenset(_list_items(var, raw, elem, keep_empty=False))
            else:
                overrides[f.name] = raw
        return replace(defaults, **overrides)


def _json_str_map(var: str, raw: str) -> dict[str, str]:
    """``raw`` as a JSON object of string pairs; anything else raises :class:`EnvError`."""
    import json

    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise EnvError(var, raw, 'must be a JSON object of strings') from exc
    if not isinstance(value, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    ):
        raise EnvError(var, raw, 'must be a JSON object of strings')
    return value


def _list_items(var: str, raw: str, item_type: type, *, keep_empty: bool) -> list[Any]:
    """The comma-separated ``raw`` as ``item_type`` items; a bad item raises
    :class:`EnvError` naming ``var``."""
    parts = [part.strip() for part in raw.split(',')]
    try:
        return [item_type(part) for part in parts if keep_empty or part]
    except ValueError as exc:
        raise EnvError(var, raw, f'items must be {item_type.__name__}') from exc


LEGACY_DETECTION_ENV_PREFIX = 'OP_DETECTION_'


def reject_legacy_detection_env() -> None:
    """Fail loudly if any retired ``OP_DETECTION_*`` var is still set.

    ``OP_DETECTION_*`` used to configure the ingest item detector while
    reading like the region detector's config; a deployment setting both
    meanings at once got one silently applied to the other. It is split
    into ``OP_INGEST_PRIMARY_*`` (ingest) and the region profile documents. Leftover vars raise rather
    than being silently ignored or reinterpreted.
    """
    stale = env_names_with_prefix(LEGACY_DETECTION_ENV_PREFIX)
    if stale:
        msg = (
            f'retired env var(s) {stale}: OP_DETECTION_* was split into '
            'OP_INGEST_PRIMARY_* (ingest item detector) and the region profile documents '
            '(region detection) -- rename them'
        )
        raise ValueError(msg)
