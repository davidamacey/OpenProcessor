"""The video choice: which tasks run on a library's videos, and the fail-closed rules.

The stage rules are the shared core (:mod:`src.domain.stage_choice`); this module is the video family of it and
what photos do not have: the object detector a video runs and the classes kept from it, the still interval, the
kept stills, what the engine and the still plan are told for a choice, and what a re-analysis may do to the outputs
already stored (:func:`reanalysis_plan`, which never drops one unasked). Pure rules: no I/O, no pydantic; what
needs the model repository or the settings (:class:`VideoFacts`) is gathered by the service layer and passed in.

Faces and plates are switches, as for photos: a switched stage (``faces``, ``plates``) is on only while the library's setting and the deployment's
are both on (``on`` and ``allowed``), the stored document never holds it, and a stage set that names it past either is
refused with ``faces_disabled`` or ``plates_disabled``. A preset means its stages this server can run. ``plates`` also
needs a vehicle: it runs only while the detector finds cars, trucks, buses or motorcycles and the classes kept (when
narrowed) keep one (:func:`can_read_plates`); a stage set naming it otherwise is refused ``no_vehicle_class``, and a read
does not add it.

The kept stills are the third thing a choice carries beside its stages and its interval: ``keep_stills`` keeps the
stills that hold boxes, so they can be sent to a labeling project. The preset ``label_objects`` is ``detect`` alone
with the stills kept, so a stage set equal to it is that preset only while ``keep_stills`` is on (with it off the same
set is ``custom``), and a preset ask sets the switch. ``pose`` and ``open_vocab`` find nothing a person can label
without the stills they are found in, so a set naming either is refused (``missing_dependency``) while ``keep_stills``
is off; the switch is never turned on to make a set valid.

``detector`` is the object model of the ``detect`` stage (``None``: the deployment's default) and is ignored,
and not kept, while ``detect`` is off. ``classes`` narrow what is stored, not what the detector runs (the tracker
needs every box), and are class names, never indexes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final, Literal, get_args

from src.config.library_plates import VEHICLE_CLASSES
from src.domain import stage_choice
from src.domain.processing_plan import BRANCHES, Branch
from src.domain.stage_choice import ChoiceError, ChoiceErrorReason, StageFamily, Switch
from src.domain.video_analysis import SAMPLE_EVERY_S
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

VideoStage = Literal['detect', 'faces', 'embed_frame', 'ocr', 'plates', 'pose', 'open_vocab']
VideoPresetName = Literal['full', 'find_in_videos', 'label_objects', 'custom']
LossKind = Literal['stage_not_runnable', 'faces_off', 'detector_replaced', 'classes_narrowed']

VIDEO_STAGES: Final[tuple[VideoStage, ...]] = get_args(VideoStage)
SAMPLE_INTERVALS_S: Final = (1.0, 2.0, 5.0, 10.0)
DEFAULT_SAMPLE_EVERY_S: Final = SAMPLE_EVERY_S

FEATURE_NEEDS: Final[Mapping[str, tuple[VideoStage, ...]]] = {
    'video_objects': ('detect',),
    'video_people': ('faces',),
    'video_meaning': ('embed_frame',),
    'video_text': ('ocr',),
    'video_plates': ('plates',),
    'video_following': ('detect',),
    'video_poses': ('pose',),
    'video_prompts': ('open_vocab',),
}
"""What each video feature needs, by stage. The words are in :mod:`src.domain.processing_words`."""

VIDEO: Final[StageFamily[VideoStage, VideoPresetName]] = StageFamily(
    stages=VIDEO_STAGES,
    presets={
        'full': frozenset({'detect', 'faces', 'embed_frame', 'ocr'}),
        'find_in_videos': frozenset({'faces', 'embed_frame', 'ocr'}),
        'label_objects': frozenset({'detect'}),
    },
    requires={'plates': ('detect',)},
    feature_needs=FEATURE_NEEDS,
    switched={'faces': 'faces', 'plates': 'plates'},
    allowed=frozenset(VIDEO_STAGES),
    built=frozenset(VIDEO_STAGES),
    default='full',
    custom='custom',
)
"""The video stages; every one is built. ``open_vocab`` runs as a follow-up job on the kept stills."""

LABEL_OBJECTS: Final = 'label_objects'
KEEP_STILLS: Final = 'keep_stills'
"""The name a refusal gives for the switch (the stage-shaped field of ``missing_dependency``)."""
NEEDS_KEPT_STILLS: Final[frozenset[VideoStage]] = frozenset({'pose', 'open_vocab'})
"""The stages whose results are boxes on a kept still: without the stills there is nothing to label."""

_VEHICLES: Final = frozenset(normalize_class_name(c) for c in VEHICLE_CLASSES)


_EXTRA_KEYS: Final = frozenset({'detector', 'classes', 'sample_every_s', 'keep_stills'})

# The photo-engine branches a still runs for a stage; the quality signals run on every still.
_STILL_BRANCHES: Final[Mapping[VideoStage, tuple[Branch, ...]]] = {
    'embed_frame': ('embed_frame',),
    'ocr': ('ocr',),
    'faces': ('faces', 'face_embed'),
    'pose': ('pose',),
}


@dataclass(frozen=True)
class VideoChoice:
    """What a video runs. ``preset`` is derived from ``stages``, so it never disagrees."""

    preset: VideoPresetName
    stages: frozenset[VideoStage]
    detector: str | None
    """The object model of ``detect``; ``None``: the deployment's default. ``None`` while ``detect`` is off."""
    classes: tuple[str, ...]
    """Normalized class names kept from the detector, sorted; empty: every class. Empty while ``detect`` is off."""
    sample_every_s: float
    keep_stills: bool
    """Keep boxed stills for labeling."""

    def runs(self, stage: VideoStage) -> bool:
        return stage in self.stages


@dataclass(frozen=True)
class VideoFacts:
    """What the server can run, gathered by the service layer: the domain reads nothing."""

    default_detector: str
    detectors: Mapping[str, tuple[str, ...]]
    """The detector models a person may name that are installed and detect boxes, with their class names."""
    not_detect: frozenset[str]
    """The models a person may name that are installed but do another task."""
    pose_installed: bool
    segmenter_configured: bool
    more_detectors_not_listed: bool = False
    """More detectors are allowed than ``detectors`` holds: the offer is cut at its bound."""
    off: frozenset[VideoStage] = frozenset()
    """The stages a turned-off model takes away."""


@dataclass(frozen=True)
class EngineTasks:
    """What the video engine is told to run for a video (the task statement of its ``Analyse`` request)."""

    object_model: str | None
    """The detector, or ``None`` when ``detect`` is off."""
    classes: tuple[str, ...]
    faces: bool
    sample_every_s: float


@dataclass(frozen=True)
class ReanalysisLoss:
    """A stored output a re-analysis would replace or drop."""

    kind: LossKind
    stage: VideoStage


def family_for(facts: VideoFacts | None) -> StageFamily[VideoStage, VideoPresetName]:
    """:data:`VIDEO` while the stages of ``facts.off`` have their model turned off (``facts`` left out: none)."""
    return VIDEO if facts is None else replace(VIDEO, off=facts.off)


def _normalized_classes(names: Iterable[str]) -> tuple[str, ...]:
    out: set[str] = set()
    for name in names:
        slug = normalize_class_name(name)
        if not slug:
            raise ChoiceError('unknown_class', name)
        out.add(slug)
    return tuple(sorted(out))


def can_read_plates(detector: str | None, classes: Iterable[str], facts: VideoFacts | None) -> bool:
    """Whether plates can be read from the video's detections: the classes kept (empty: every class) include a
    vehicle and, when ``facts`` are known, the detector finds at least one (``detector`` ``None``: the default).
    ``facts`` left out checks the kept classes alone, for a reader that has not gathered them."""
    kept = tuple(classes)
    if kept and not _VEHICLES.intersection(kept):
        return False
    if facts is None:
        return True
    found = facts.detectors.get(detector or facts.default_detector, ())
    return any(normalize_class_name(name) in _VEHICLES for name in found)


def preset_of(
    stages: frozenset[VideoStage], keep_stills: bool, facts: VideoFacts | None = None
) -> VideoPresetName:
    """The preset whose stages and kept stills ``stages`` and ``keep_stills`` are, else ``custom``. A set equal to
    ``label_objects`` is that preset only while the stills are kept."""
    name = stage_choice.preset_named(family_for(facts), stages)
    return VIDEO.custom if name == LABEL_OBJECTS and not keep_stills else name


def check_stills_kept(stages: frozenset[VideoStage], keep_stills: bool) -> None:
    """Refuse a set that names a stage of :data:`NEEDS_KEPT_STILLS` while the stills are not kept.

    Raises:
        ChoiceError: ``missing_dependency`` on ``keep_stills``.
    """
    if not keep_stills and stages & NEEDS_KEPT_STILLS:
        raise ChoiceError('missing_dependency', KEEP_STILLS)


def unrunnable(
    facts: VideoFacts, *, detector: str | None, allowed: frozenset[Switch]
) -> dict[VideoStage, ChoiceErrorReason]:
    """The stages this server cannot run now and why: not built or its model turned off, past a switch the deployment has off, a model
    that is not installed (``detector`` is the model of ``detect``; ``None``: the default)."""
    out: dict[VideoStage, ChoiceErrorReason] = {}
    for stage in VIDEO_STAGES:
        switch = VIDEO.switched.get(stage)
        if stage not in VIDEO.built or stage in facts.off:
            out[stage] = 'stage_not_built'
        elif switch is not None and switch not in allowed:
            out[stage] = stage_choice.DISABLED_REASON[switch]
        elif stage == 'plates' and not can_read_plates(detector, (), facts):
            out[stage] = 'no_vehicle_class'
        elif (
            (stage == 'detect' and (detector or facts.default_detector) not in facts.detectors)
            or (stage == 'pose' and not facts.pose_installed)
            or (stage == 'open_vocab' and not facts.segmenter_configured)
        ):
            out[stage] = 'model_missing'
    return out


def resolve_video_choice(
    *,
    preset: VideoPresetName | None = None,
    stages: Iterable[str] | None = None,
    detector: str | None = None,
    classes: Iterable[str] = (),
    sample_every_s: float = DEFAULT_SAMPLE_EVERY_S,
    keep_stills: bool | None = None,
    allowed: frozenset[Switch],
    facts: VideoFacts,
) -> VideoChoice:
    """The choice a write asks for. Exactly one of ``preset`` and ``stages`` is given. A preset gives its stages
    this server can run; a stage set is taken as written and refused, never trimmed. ``keep_stills`` left out
    (``None``) is off, except for the preset ``label_objects``, whose stills are the point and so are kept; stated
    off with that preset it is refused, never switched on.

    Raises:
        ChoiceError: the choice cannot run exactly as written: a core rule (``preset_not_supported``,
            ``stage_not_supported``, ``stage_not_built``, ``faces_disabled``, ``plates_disabled``, ``missing_dependency``,
            ``no_vehicle_class``),
            ``bad_interval``, ``model_missing`` (a stage whose model is not installed, or a detector that is not
            offered), ``detector_not_detect`` or ``unknown_class`` (a name the detector does not have).
        ValueError: both or neither of ``preset`` and ``stages`` were given (the wire model refuses it first).
    """
    _, chosen = stage_choice.resolve(
        family_for(facts), preset=preset, stages=stages, allowed=allowed
    )
    if preset == LABEL_OBJECTS and keep_stills is False:
        raise ChoiceError('missing_dependency', KEEP_STILLS)
    keep_stills = bool(keep_stills) or preset == LABEL_OBJECTS
    check_stills_kept(chosen, keep_stills)
    if sample_every_s not in SAMPLE_INTERVALS_S:
        raise ChoiceError('bad_interval', str(sample_every_s))
    wanted: tuple[str, ...] = ()
    if 'detect' not in chosen:
        detector = None
    else:
        model = detector or facts.default_detector
        if model in facts.not_detect:
            raise ChoiceError('detector_not_detect', model)
        if model not in facts.detectors:
            raise ChoiceError('model_missing', 'detect')
        wanted = _normalized_classes(classes)
        known = {normalize_class_name(c) for c in facts.detectors[model]}
        unknown = next((c for c in wanted if c not in known), None)
        if unknown is not None:
            raise ChoiceError('unknown_class', unknown)
        if 'plates' in chosen and not can_read_plates(model, wanted, facts):
            raise ChoiceError('no_vehicle_class', 'plates')
    problems = unrunnable(facts, detector=detector, allowed=allowed)
    missing = next(
        (s for s in VIDEO_STAGES if s in chosen and problems.get(s) == 'model_missing'), None
    )
    if missing is not None:
        raise ChoiceError('model_missing', missing)
    name = preset_of(chosen, keep_stills, facts)
    return VideoChoice(name, chosen, detector, wanted, float(sample_every_s), keep_stills)


def stored_video_form(choice: VideoChoice) -> dict[str, Any]:
    """The document written to ``project_settings.video_processing`` for ``choice``."""
    return {
        **stage_choice.stored_form(VIDEO, choice.preset, choice.stages),
        'detector': choice.detector,
        'classes': list(choice.classes),
        'sample_every_s': choice.sample_every_s,
        'keep_stills': choice.keep_stills,
    }


def stored_video_choice(
    stored: Mapping[str, object] | None,
    *,
    allowed: frozenset[Switch],
    on: frozenset[Switch],
    facts: VideoFacts | None = None,
) -> VideoChoice:
    """The choice a library's videos run: its stored document, or ``full`` with the default detector, every
    class and the default interval when it has none. A switched stage is on only when its switch is in both
    ``on`` (the library's settings) and ``allowed`` (the deployment's), and ``plates`` only while the detector can give a
    vehicle (:func:`can_read_plates`; ``facts`` left out checks the kept classes alone). The stored ``preset`` is not
    trusted. Whether the models are installed is not read here: a choice that later loses its model is not repaired,
    the job refuses it.

    Raises:
        ChoiceError: ``stored_malformed`` for a document of the wrong shape, ``bad_interval``,
            or the core's rule a stored set breaks. Never repaired.
    """
    name, chosen = stage_choice.stored_stages(
        family_for(facts),
        stored,
        allowed=allowed,
        on=on,
        extra_keys=_EXTRA_KEYS,
    )
    if stored is None:
        return VideoChoice(
            name,
            _readable(chosen, None, (), facts),
            None,
            (),
            DEFAULT_SAMPLE_EVERY_S,
            False,
        )
    detector, wanted = _checked_detector(stored['detector']), _checked_classes(stored['classes'])
    interval, keep = stored['sample_every_s'], stored['keep_stills']
    if (
        isinstance(interval, bool)
        or not isinstance(interval, int | float)
        or not isinstance(keep, bool)
    ):
        raise ChoiceError('stored_malformed')
    if interval not in SAMPLE_INTERVALS_S:
        raise ChoiceError('bad_interval', str(interval))
    if 'detect' not in chosen and (detector is not None or wanted):
        raise ChoiceError('stored_malformed')
    check_stills_kept(chosen, keep)
    name = preset_of(chosen, keep, facts)
    return VideoChoice(
        name, _readable(chosen, detector, wanted, facts), detector, wanted, float(interval), keep
    )


def narrow_video(choice: VideoChoice, override: Mapping[str, bool]) -> VideoChoice:
    """``choice`` for one file at ingest: a ``False`` drops that stage (and what needs it), a ``True`` for a
    stage that is on is a no-op. A file never widens the library's choice.

    Raises:
        ChoiceError: ``stage_not_supported`` for a name that is no stage; ``stage_not_in_choice`` for a ``True``
            on a stage that is off.
    """
    narrowed = stage_choice.narrow(VIDEO, choice.stages, override)
    detect = 'detect' in narrowed.stages
    return VideoChoice(
        preset_of(narrowed.stages, choice.keep_stills),
        narrowed.stages,
        choice.detector if detect else None,
        choice.classes if detect else (),
        choice.sample_every_s,
        choice.keep_stills,
    )


def engine_tasks(choice: VideoChoice, *, default_detector: str) -> EngineTasks:
    """The task statement of ``choice``. ``default_detector`` is the deployment's detector, named in every
    request so the engine's own default never decides what a request runs."""
    return EngineTasks(
        object_model=(choice.detector or default_detector) if choice.runs('detect') else None,
        classes=choice.classes,
        faces=choice.runs('faces'),
        sample_every_s=choice.sample_every_s,
    )


def is_fixed_set(tasks: EngineTasks, default_detector: str) -> bool:
    """Whether ``tasks`` are the one set an engine of ``tasks_version`` 0 runs: the deployment's detector on every
    class (faces and the interval are fields it takes). Anything else must be stated."""
    return tasks.object_model == default_detector and not tasks.classes


def still_branches(choice: VideoChoice) -> tuple[Branch, ...]:
    """The photo-engine branches each still of a video runs, in canonical order: the stages' own, and the
    quality signals the poster pick reads on every still."""
    wanted: set[Branch] = {'signals'}
    for stage in choice.stages:
        wanted.update(_STILL_BRANCHES.get(stage, ()))
    return tuple(b for b in BRANCHES if b in wanted)


def engine_class_labels(classes: Iterable[str], labels: Iterable[str]) -> tuple[str, ...]:
    """The detector's own labels of the class names a choice keeps. A choice keeps normalized names
    (``traffic_light``); the engine filters on the labels the detector prints (``traffic light``), so the request
    carries those.

    Raises:
        ChoiceError: ``unknown_class`` for a name the detector has no label for.
    """
    by_name = {normalize_class_name(label): label for label in labels}
    out: list[str] = []
    for name in classes:
        if name not in by_name:
            raise ChoiceError('unknown_class', name)
        out.append(by_name[name])
    return tuple(out)


def analysed_form(choice: VideoChoice, tasks: EngineTasks) -> dict[str, Any]:
    """The document ``library_videos.analysed_choice`` keeps for a run: the choice as a library stores it and the
    object model that ran (``models.object``, ``None`` while ``detect`` is off)."""
    return {**stored_video_form(choice), 'models': {'object': tasks.object_model}}


def analysed_video_choice(
    stages: Sequence[str],
    stored: Mapping[str, object] | None,
    sample_every_s: float | None,
) -> VideoChoice:
    """The choice of a run already started, from what its first window stored (``analysed_stages``,
    ``analysed_choice``, ``sample_every_s``). A run that stored no stages began before choices were recorded and
    runs the default choice (:func:`stored_video_choice` of ``None``).

    Raises:
        ChoiceError: ``stage_not_supported`` for a stored stage that is none, ``stored_malformed`` or
            ``bad_interval`` for a document that is not a choice.
    """
    unknown = next((s for s in stages if s not in VIDEO_STAGES), None)
    if unknown is not None:
        raise ChoiceError('stage_not_supported', unknown)
    chosen = frozenset(s for s in VIDEO_STAGES if s in stages)
    stage_choice.check_runnable(VIDEO, chosen)
    detector, wanted = _kept_detector_and_classes(stored)
    interval = DEFAULT_SAMPLE_EVERY_S if sample_every_s is None else float(sample_every_s)
    if interval not in SAMPLE_INTERVALS_S:
        raise ChoiceError('bad_interval', str(interval))
    keep = (stored or {}).get('keep_stills', False)
    if not isinstance(keep, bool):
        raise ChoiceError('stored_malformed')
    check_stills_kept(chosen, keep)
    return VideoChoice(
        preset_of(chosen, keep),
        chosen,
        detector if 'detect' in chosen else None,
        wanted if 'detect' in chosen else (),
        interval,
        keep,
    )


def reanalysis_plan(
    asked: VideoChoice,
    stored_stages: frozenset[VideoStage] | None,
    stored_choice: Mapping[str, object] | None,
    *,
    allowed: frozenset[Switch],
    facts: VideoFacts,
) -> tuple[VideoChoice, tuple[ReanalysisLoss, ...]]:
    """What a re-analysis runs, and which stored outputs it would still replace or drop.

    Every re-analysis runs the stages asked plus every stage already stored that this server can still run, so a
    narrower ask loses nothing: the frames are the spine of every output and a new pass samples new frames.
    ``stored_stages`` is the video's ``analysed_stages`` (``None``: never analysed) and ``stored_choice`` its
    ``analysed_choice`` (``None``: analysed before choices were recorded, with the default detector and every
    class). The detector and classes are the asked ones when the ask names ``detect``, else the stored ones; the
    interval is always the asked one (the outputs are made again at it, which is not a loss).

    A loss is a stored stage this server cannot run now (``stage_not_runnable``; ``faces_off`` for faces past the
    switch), a different detector for stored ``detect`` (``detector_replaced``) and classes narrower than the
    stored ones (``classes_narrowed``). Callers confirm them or skip the video.

    Raises:
        ChoiceError: ``stored_malformed`` for a stored record that is not a choice, and ``missing_dependency`` on
            ``keep_stills`` when the stages the run keeps include ``pose`` or ``open_vocab`` and the ask has the
            stills off (the switch is the ask's, never turned on here).
    """
    if stored_stages is None:
        return asked, ()
    stored_raw, stored_classes = _kept_detector_and_classes(stored_choice)
    default = facts.default_detector
    stored_effective = stored_raw or default
    stored_detect = 'detect' in stored_stages
    asked_detect = asked.runs('detect')
    named = asked_detect and asked.detector is not None
    if named:
        run_raw = asked.detector
    elif asked_detect and not (stored_detect and stored_effective in facts.detectors):
        run_raw = None  # a kept detector that is gone is never kept: the default runs, and the loss is said
    else:
        run_raw = stored_raw
    problems = unrunnable(facts, detector=run_raw, allowed=allowed)
    stages = asked.stages | {s for s in stored_stages if s not in problems}
    losses: list[ReanalysisLoss] = [
        ReanalysisLoss('faces_off' if s == 'faces' else 'stage_not_runnable', s)
        for s in VIDEO_STAGES
        if s in stored_stages and s in problems
    ]
    # the classes belong to the detector they were checked against: the asked ones apply only while that is the
    # detector this run keeps
    run_effective = run_raw or default
    run_classes = (
        asked.classes
        if asked_detect and run_effective == (asked.detector or default)
        else stored_classes
    )
    if stored_detect and 'detect' in stages:
        if run_effective != stored_effective:
            losses.append(ReanalysisLoss('detector_replaced', 'detect'))
        elif run_classes and (not stored_classes or not set(stored_classes) <= set(run_classes)):
            losses.append(ReanalysisLoss('classes_narrowed', 'detect'))
    detect = 'detect' in stages
    ordered = frozenset(s for s in VIDEO_STAGES if s in stages)
    check_stills_kept(ordered, asked.keep_stills)
    choice = VideoChoice(
        preset_of(ordered, asked.keep_stills),
        ordered,
        run_raw if detect else None,
        run_classes if detect else (),
        asked.sample_every_s,
        asked.keep_stills,
    )
    return choice, tuple(sorted(losses, key=lambda loss: VIDEO_STAGES.index(loss.stage)))


def _readable(
    stages: frozenset[VideoStage],
    detector: str | None,
    classes: tuple[str, ...],
    facts: VideoFacts | None,
) -> frozenset[VideoStage]:
    """``stages`` less ``plates`` when the detections cannot give a vehicle (a read does not add it)."""
    if 'plates' in stages and not can_read_plates(detector, classes, facts):
        return stages - {'plates'}
    return stages


def _checked_detector(value: object) -> str | None:
    """A stored detector: ``None`` (the default) or a name with something in it and no padding.

    Raises:
        ChoiceError: ``stored_malformed`` for anything else.
    """
    if value is None:
        return None
    if isinstance(value, str) and value and value == value.strip():
        return value
    raise ChoiceError('stored_malformed')


def _checked_classes(value: object) -> tuple[str, ...]:
    """Stored classes: a list of normalized class names (the form a write stores), sorted without repeats.

    Raises:
        ChoiceError: ``stored_malformed`` for anything else.
    """
    if not isinstance(value, list):
        raise ChoiceError('stored_malformed')
    names: set[str] = set()
    for name in value:
        if not isinstance(name, str) or not name or normalize_class_name(name) != name:
            raise ChoiceError('stored_malformed')
        names.add(name)
    return tuple(sorted(names))


def _kept_detector_and_classes(
    stored: Mapping[str, object] | None,
) -> tuple[str | None, tuple[str, ...]]:
    """The detector and the classes of a video's ``analysed_choice``. The detector is the model that ran
    (``models.object``, the effective name at the time), so a change of the deployment's default since is not read as
    the default having been used; a record without it gives the ``detector`` the choice named (``None``: the default).

    Raises:
        ChoiceError: ``stored_malformed`` for a detector or classes of the wrong shape.
    """
    kept = stored or {}
    detector = _checked_detector(kept.get('detector'))
    models = kept.get('models')
    if isinstance(models, Mapping):
        ran = _checked_detector(models.get('object'))
        if ran is not None:
            detector = ran
    return detector, _checked_classes(kept.get('classes', []))
