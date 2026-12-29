"""The processing choice: which stages of the photo pipeline a project runs, and the fail-closed rules.

A project has one choice, either a named preset or a custom set of stages. This module is the one
place that says what a choice may be. Pure rules: no I/O, no pydantic, and the only import is
:mod:`src.domain.processing_plan` (the frame-engine image reads that module and carries no
``src.config``, so this one stays importable next to it).

The rules, in the order they are checked:

1. **The preset exists for the kind.** ``photo_library`` needs a face and a text store, which a
   workspace has not (``preset_not_supported``). ``custom`` is not a set to pick: send the stages.
2. **The kind allows every stage** (:data:`KIND_ALLOWED`; ``stage_not_supported``).
3. **The server can run every stage** (``stage_not_built``): a stage whose model is turned off is left out of a
   preset and of a read, and a write that names it is refused (:func:`family_for`).
4. **A switched stage needs the deployment's switch** (``faces``: ``OP_FACES_ENABLED``,
   ``faces_disabled``; ``plates``: ``OP_PLATE_TEXT_MAX_MODE``, ``plates_disabled``). A stage set that
   names one is refused while its switch is off; a preset means its stages this server can run
   (:func:`src.domain.stage_choice.preset_stages`), so it leaves ``faces`` out, as the routes' default plans do
   (:func:`src.domain.processing_plan.resolve`); a read leaves a switched stage out too. The switch is
   deployment state, not part of the stored choice, so turning it off never makes a stored choice
   invalid, and no choice read on a server with a switch off ever runs that stage.
5. **Every stage's needs are on** (:data:`STAGE_REQUIRES`; ``missing_dependency``, naming the
   missing stage; ``embed_crops`` needs ``detect`` or ``pose``, :data:`STAGE_REQUIRES_ANY`, and names
   ``detect`` when both are off).

A request may only narrow the stored choice (:func:`narrow`): a stage the choice has off cannot be
turned on for one run (``stage_not_in_choice``).

Nothing is added or dropped to make a set valid: the person fixes the set. The stored choice of a
project is read by :func:`stored_choice` under rules 2 and 4 plus its shape, and a stored value
that breaks one is refused with :class:`ChoiceError`, never repaired (ingest then answers 409
``processing_invalid``).

A library's ``faces`` stage is the library setting ``faces_enabled`` and its ``plates`` stage the plate
mode of its privacy settings; the stored document never holds either (design section 3.5, plan 15 section
4.1). :func:`stored_choice` takes the switches from the caller. The ``expressions`` stage is stored, but runs only
while the faces switch is on (:data:`SWITCH_NEEDS`, plan 17 section 3.5).

The rules themselves are the shared core :mod:`src.domain.stage_choice`; this module is the photo family
of it (one per kind of project) with the photo-only parts: the kinds, the engine branches of a stage and
the ingest plan.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final, Literal, get_args

from src.domain import stage_choice
from src.domain.processing_plan import BRANCHES, Branch, ResolvedPlan, RouteKey, unmet_need
from src.domain.stage_choice import StageFamily, Switch


if TYPE_CHECKING:
    from collections.abc import Iterable


ProcessingStage = Literal[
    'detect',
    'pose',
    'obb',
    'open_vocab',
    'classify',
    'region',
    'embed_crops',
    'embed_frame',
    'faces',
    'expressions',
    'face_traits',
    'ocr',
    'plates',
    'near_duplicates',
    'signals',
    'clustering',
    'previews',
]
PresetName = Literal['detect_and_label', 'detect_cluster_label', 'full', 'photo_library', 'custom']
# Declared here and pinned equal to ``src.config.projects.ProjectKind`` by a test: the frame-engine
# image has no ``src.config``.
ChoiceKind = Literal['workspace', 'library']

STAGES: Final[tuple[ProcessingStage, ...]] = get_args(ProcessingStage)
PRESETS: Final[tuple[PresetName, ...]] = get_args(PresetName)
KINDS: Final[tuple[ChoiceKind, ...]] = get_args(ChoiceKind)

STAGE_REQUIRES: Final[Mapping[ProcessingStage, tuple[ProcessingStage, ...]]] = {
    'region': ('detect',),
    # a face counts for an item only inside the item's detection box (plan 17 section 3.6)
    'face_traits': ('detect',),
    'plates': ('detect',),
    'clustering': ('embed_crops',),
    'near_duplicates': ('embed_frame',),
}
STAGE_REQUIRES_ANY: Final[Mapping[ProcessingStage, tuple[ProcessingStage, ...]]] = {
    # a crop is cut from a detector's box, a pose model's person box or the upright bounds of a rotated box
    'embed_crops': ('detect', 'pose', 'obb'),
    'classify': ('detect', 'pose', 'obb'),
}
SWITCH_NEEDS: Final[Mapping[ProcessingStage, Switch]] = {
    'expressions': 'faces',
    'face_traits': 'faces',
}
"""The stages that are stored like any other but run only while a switch is on: the blink and smile scores are of the
faces the faces stage finds, so with faces off the stage is dropped on a read and its stored value comes back with
faces (:mod:`src.domain.stage_choice`). ``face_traits`` is a workspace's own opt-in to faces (plan 17 section 3.6)."""
SWITCH_SHOWN_BY: Final[Mapping[ProcessingStage, Switch]] = {'face_traits': 'faces'}
"""A workspace holds no ``faces`` stage (no people, no face vectors), so its read set shows the faces switch on
through ``face_traits``, which a read keeps only while the switch is on."""
KIND_ALLOWED: Final[Mapping[ChoiceKind, frozenset[ProcessingStage]]] = {
    'library': frozenset(STAGES) - {'face_traits'},
    'workspace': frozenset(
        {
            'detect',
            'pose',
            'obb',
            'open_vocab',
            'classify',
            'region',
            'embed_crops',
            'embed_frame',
            'face_traits',
            'near_duplicates',
            'clustering',
        }
    ),
}

_DETECT_AND_LABEL: Final = frozenset[ProcessingStage]({'detect', 'region'})
_DETECT_CLUSTER_LABEL: Final = frozenset[ProcessingStage](
    {'detect', 'region', 'embed_crops', 'clustering'}
)
_FULL_LIBRARY: Final = frozenset[ProcessingStage](
    {
        'detect',
        'region',
        'embed_crops',
        'embed_frame',
        'faces',
        'expressions',
        'ocr',
        'near_duplicates',
        'signals',
        'clustering',
    }
)
# ``pose``, ``obb``, ``open_vocab`` and ``classify`` are in no preset: a person turns them on (plan 13 sections 4.6
# and 4.7, plan 34 cards J5 and J7). ``plates``
# is in none either: it is switched (the library's plate mode), not chosen.
_FULL_WORKSPACE: Final = _FULL_LIBRARY & KIND_ALLOWED['workspace']
PRESET_STAGES: Final[
    Mapping[PresetName, Mapping[ChoiceKind, frozenset[ProcessingStage] | None]]
] = {
    'detect_and_label': {'library': _DETECT_AND_LABEL, 'workspace': _DETECT_AND_LABEL},
    'detect_cluster_label': {
        'library': _DETECT_CLUSTER_LABEL,
        'workspace': _DETECT_CLUSTER_LABEL,
    },
    'full': {'library': _FULL_LIBRARY, 'workspace': _FULL_WORKSPACE},
    # The photo library's work: whole-photo vectors, faces, text and duplicates, with previews at ingest.
    'photo_library': {
        'library': frozenset({'embed_frame', 'faces', 'ocr', 'near_duplicates', 'previews'}),
        'workspace': None,  # no face or text store
    },
    # not a set: the person names the stages
    'custom': {'library': None, 'workspace': None},
}
"""The stages of each preset for each kind. ``None`` is a preset the kind refuses."""

# The engine branches a stage runs. ``region`` only gates the region stage at ingest, and ``plates`` the follow-up
# plate job; ``near_duplicates``, ``clustering``, ``previews`` and ``open_vocab`` (the segmenter pass after the
# ingest) gate Python steps, so none of the six is an engine branch here.
_STAGE_BRANCHES: Final[Mapping[ProcessingStage, tuple[Branch, ...]]] = {
    'detect': ('detect',),
    'pose': ('pose',),
    'obb': ('obb',),
    'embed_crops': ('embed_crops',),
    'classify': ('classify_crops',),
    'embed_frame': ('embed_frame',),
    'faces': ('faces', 'face_embed'),
    'expressions': ('expressions',),
    # a workspace finds faces and judges eyes and smiles, and makes no face vector: no person, no face cluster
    'face_traits': ('faces', 'expressions'),
    'ocr': ('ocr',),
    'signals': ('signals',),
}

FEATURE_NEEDS: Final[Mapping[str, tuple[ProcessingStage, ...]]] = {
    'search_by_meaning': ('embed_frame',),
    'things': ('embed_frame',),
    'near_duplicate_stacks': ('near_duplicates',),
    'people': ('faces',),
    'eye_and_smile': ('expressions',),
    'text_search': ('ocr',),
    'colours_culling': ('signals',),
    'objects': ('detect',),
    'clusters': ('embed_crops', 'clustering'),
    'assist_loop': ('embed_crops', 'clustering'),
    'plates': ('plates',),
    'poses': ('pose',),
    'rotated_boxes': ('obb',),
    'prompt_objects': ('open_vocab',),
    'classification': ('classify',),
}
"""What each feature a person uses needs, by stage. The words (labels and sentences) are in
:mod:`src.domain.processing_words`; a feature is offered to a kind only when the kind allows all of
its stages."""


@dataclass(frozen=True)
class ProcessingChoice:
    """The stages a project runs. ``preset`` is derived from ``stages``, so it never disagrees."""

    kind: ChoiceKind
    preset: PresetName
    stages: frozenset[ProcessingStage]

    def runs(self, stage: ProcessingStage) -> bool:
        return stage in self.stages


def _family(kind: ChoiceKind) -> StageFamily[ProcessingStage, PresetName]:
    return StageFamily(
        stages=STAGES,
        presets={
            name: by_kind[kind] for name, by_kind in PRESET_STAGES.items() if name != 'custom'
        },
        requires=STAGE_REQUIRES,
        requires_any=STAGE_REQUIRES_ANY,
        feature_needs=FEATURE_NEEDS,
        switched={'faces': 'faces', 'plates': 'plates'},
        switch_needs=SWITCH_NEEDS,
        switch_shown_by=SWITCH_SHOWN_BY if kind == 'workspace' else {},
        allowed=KIND_ALLOWED[kind],
        built=frozenset(STAGES),
        default='full',
        custom='custom',
    )


FAMILIES: Final[Mapping[ChoiceKind, StageFamily[ProcessingStage, PresetName]]] = {
    kind: _family(kind) for kind in KINDS
}
"""The photo stages as one family for each kind of project."""


def switches_off(kind: ChoiceKind, off: frozenset[ProcessingStage]) -> frozenset[Switch]:
    """The switches of ``kind`` whose own stage is in ``off`` (a workspace's faces switch is its
    ``face_traits``)."""
    family = FAMILIES[kind]
    carriers = {**family.switched, **family.switch_shown_by}
    return frozenset(
        switch for stage, switch in carriers.items() if stage in family.allowed and stage in off
    )


def family_for(
    kind: ChoiceKind, off: frozenset[ProcessingStage] = frozenset()
) -> StageFamily[ProcessingStage, PresetName]:
    """``FAMILIES[kind]`` while the stages of ``off`` have their model turned off; a stage that needs a switch
    that went with one of them goes too (no faces are found, so no smile is scored)."""
    family = FAMILIES[kind]
    gone = switches_off(kind, off)
    needing = {stage for stage, switch in family.switch_needs.items() if switch in gone}
    return replace(family, off=off | needing)


def resolve_choice(
    kind: ChoiceKind,
    *,
    preset: PresetName | None = None,
    stages: Iterable[str] | None = None,
    allowed: frozenset[Switch],
    off: frozenset[ProcessingStage] = frozenset(),
) -> ProcessingChoice:
    """The choice a write asks for. ``allowed`` holds the switches the deployment allows, ``off`` the stages whose
    model is turned off.

    Exactly one of ``preset`` and ``stages`` is given. ``stages`` holds the effective stage set,
    switched stages included for a library. A preset gives its stages this server can run
    (:func:`src.domain.stage_choice.preset_stages`); a stage set is taken as written and refused, never trimmed.

    Raises:
        ChoiceError: the choice cannot run exactly as written.
        ValueError: both or neither of ``preset`` and ``stages`` were given (a caller bug; the wire
            model refuses it first).
    """
    name, chosen = stage_choice.resolve(
        family_for(kind, off), preset=preset, stages=stages, allowed=allowed
    )
    return ProcessingChoice(kind, name, chosen)


def stored_form(choice: ProcessingChoice) -> dict[str, Any]:
    """The document written to ``project_settings.processing`` for ``choice``."""
    return stage_choice.stored_form(FAMILIES[choice.kind], choice.preset, choice.stages)


def stored_choice(
    kind: ChoiceKind,
    stored: Mapping[str, object] | None,
    *,
    allowed: frozenset[Switch],
    on: frozenset[Switch],
    off: frozenset[ProcessingStage] = frozenset(),
) -> ProcessingChoice:
    """The choice a project runs: its stored document, or ``full`` when it has none.

    ``on`` is the switches the library's own settings turn on (a workspace has only ``faces``, on while the deployment
    allows it: anything else is a caller bug); ``allowed`` the deployment's. A switched stage is read as on only when its switch is
    in both, and its needs are met. A stage of ``off`` is not run. The stored ``preset`` is not trusted: the name comes from the set, so it
    cannot disagree with it after a switch moves on its own.

    Raises:
        ChoiceError: ``stored_malformed`` for a document of the wrong shape, ``stage_not_supported``
            or ``missing_dependency`` for a set the kind or the needs table refuse. Never repaired.
    """
    if kind == 'workspace' and on - {'faces'}:
        msg = 'a workspace has only the faces switch: its choice is read with no other on'
        raise ValueError(msg)
    name, chosen = stage_choice.stored_stages(family_for(kind, off), stored, allowed=allowed, on=on)
    return ProcessingChoice(kind, name, chosen)


@dataclass(frozen=True)
class Narrowed:
    """A choice narrowed for one run, and which stages the narrowing took away."""

    choice: ProcessingChoice
    dropped: tuple[ProcessingStage, ...]
    """The stages the run does not run that the stored choice does: the ones asked off and the ones
    that needed them, in stage order. Empty when the override changed nothing."""


def narrow(choice: ProcessingChoice, override: Mapping[str, bool]) -> Narrowed:
    """``choice`` for one run: a ``False`` drops that stage and every stage that needs it, a ``True``
    for a stage the choice has on is a no-op. A request never widens a project's choice.

    Raises:
        ChoiceError: ``stage_not_supported`` for a name that is no stage; ``stage_not_in_choice`` for
            a ``True`` on a stage the choice has off.
    """
    narrowed = stage_choice.narrow(FAMILIES[choice.kind], choice.stages, override)
    return Narrowed(
        ProcessingChoice(choice.kind, narrowed.preset, narrowed.stages), narrowed.dropped
    )


def stored_runs(stored: Mapping[str, object] | None, stage: ProcessingStage) -> bool:
    """Whether a stored document runs ``stage``, without the kind: a reader that only needs one stage
    (a gate on a background step) calls this on the settings row it already holds. ``None`` is ``full``.
    A switched stage is not stored (a library keeps it in its own settings), so it is refused.

    Raises:
        ChoiceError: the document is malformed (see :func:`stored_choice`).
        ValueError: ``stage`` is a switched stage (a caller bug).
    """
    if stage in FAMILIES['library'].switched:
        msg = f'{stage} is a switch of the library settings, not a stored stage'
        raise ValueError(msg)
    if stored is None:
        return stage in _FULL_LIBRARY
    return stage in stage_choice.stored_on(FAMILIES['library'], stored, frozenset())


def engine_branches(choice: ProcessingChoice) -> tuple[Branch, ...]:
    """The plan branches the engine runs for ``choice``, in canonical order. May be empty: a bare
    store (decode, thumbnail, metadata) is valid."""
    wanted = {b for s in choice.stages for b in _STAGE_BRANCHES.get(s, ())}
    # a stored ``expressions`` without ``faces`` (faces off for the library) has no face to judge: the plan never has it
    return tuple(b for b in BRANCHES if b in wanted and unmet_need(b, wanted) is None)


def ingest_plan(choice: ProcessingChoice) -> ResolvedPlan:
    """The plan of an ingest under ``choice``. ``resolve()`` refuses an empty plan (``empty_plan``),
    so a choice with no engine branch gets the bare-store plan directly, as the core recipe does."""
    route: RouteKey = 'library_ingest' if choice.kind == 'library' else 'curation_ingest'
    return ResolvedPlan(route, engine_branches(choice))
