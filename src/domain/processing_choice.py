"""The processing choice: which stages of the photo pipeline a project runs, and the fail-closed rules.

A project has one choice, either a named preset or a custom set of stages. This module is the one
place that says what a choice may be. Pure rules: no I/O, no pydantic, and the only import is
:mod:`src.domain.processing_plan` (the frame-engine image reads that module and carries no
``src.config``, so this one stays importable next to it).

The rules, in the order they are checked:

1. **The preset exists for the kind.** ``photo_library`` needs a face and a text store, which a
   workspace has not (``preset_not_supported``). ``custom`` is not a set to pick: send the stages.
2. **The kind allows every stage** (:data:`KIND_ALLOWED`; ``stage_not_supported``).
3. **Faces need the deployment's switch** (``OP_FACES_ENABLED``; ``faces_disabled``). A stage set
   that names ``faces`` is refused while it is off; a preset means its stages this server can run
   (:func:`preset_stages`), so it leaves ``faces`` out, as the routes' default plans do
   (:func:`src.domain.processing_plan.resolve`); a read leaves ``faces`` out too. The switch is
   deployment state, not part of the stored choice, so turning it off never makes a stored choice
   invalid, and no choice read on a server with faces off ever runs them.
4. **Every stage's needs are on** (:data:`STAGE_REQUIRES`; ``missing_dependency``, naming the
   missing stage; ``embed_crops`` needs ``detect`` or ``pose``, :data:`STAGE_REQUIRES_ANY`, and names
   ``detect`` when both are off).

A request may only narrow the stored choice (:func:`narrow`): a stage the choice has off cannot be
turned on for one run (``stage_not_in_choice``).

Nothing is added or dropped to make a set valid: the person fixes the set. The stored choice of a
project is read by :func:`stored_choice` under rules 2 and 4 plus its shape, and a stored value
that breaks one is refused with :class:`ChoiceError`, never repaired (ingest then answers 409
``processing_invalid``).

A library's ``faces`` stage is the library setting ``faces_enabled``; the stored document never
holds it (design section 3.5). :func:`stored_choice` takes it from the caller.

The rules themselves are the shared core :mod:`src.domain.stage_choice`; this module is the photo family
of it (one per kind of project) with the photo-only parts: the kinds, the engine branches of a stage and
the ingest plan.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, get_args

from src.domain import stage_choice
from src.domain.processing_plan import BRANCHES, Branch, ResolvedPlan, RouteKey
from src.domain.stage_choice import FeatureEffect, StageFamily


if TYPE_CHECKING:
    from collections.abc import Iterable


ProcessingStage = Literal[
    'detect',
    'pose',
    'open_vocab',
    'region',
    'embed_crops',
    'embed_frame',
    'faces',
    'ocr',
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
    'clustering': ('embed_crops',),
    'near_duplicates': ('embed_frame',),
}
STAGE_REQUIRES_ANY: Final[Mapping[ProcessingStage, tuple[ProcessingStage, ...]]] = {
    # a crop is cut from a detector's box or a pose model's person box
    'embed_crops': ('detect', 'pose'),
}
KIND_ALLOWED: Final[Mapping[ChoiceKind, frozenset[ProcessingStage]]] = {
    'library': frozenset(STAGES),
    'workspace': frozenset(
        {
            'detect',
            'pose',
            'open_vocab',
            'region',
            'embed_crops',
            'embed_frame',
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
        'ocr',
        'near_duplicates',
        'signals',
        'clustering',
    }
)
# ``pose`` and ``open_vocab`` are in no preset: a person turns them on (plan 13 section 4.6 and 4.7).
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

# The engine branches a stage runs. ``region`` only gates the region stage at ingest (the plate pass
# is the one branch use of it), and ``near_duplicates``, ``clustering``, ``previews`` and ``open_vocab``
# (the segmenter pass after the ingest) gate Python steps, so none of the five is an engine branch here.
_STAGE_BRANCHES: Final[Mapping[ProcessingStage, tuple[Branch, ...]]] = {
    'detect': ('detect',),
    'pose': ('pose',),
    'embed_crops': ('embed_crops',),
    'embed_frame': ('embed_frame',),
    'faces': ('faces', 'face_embed'),
    'ocr': ('ocr',),
    'signals': ('signals',),
}

FEATURE_NEEDS: Final[Mapping[str, tuple[ProcessingStage, ...]]] = {
    'search_by_meaning': ('embed_frame',),
    'things': ('embed_frame',),
    'near_duplicate_stacks': ('near_duplicates',),
    'people': ('faces',),
    'text_search': ('ocr',),
    'colours_culling': ('signals',),
    'objects': ('detect',),
    'clusters': ('embed_crops', 'clustering'),
    'assist_loop': ('embed_crops', 'clustering'),
    'plates': ('detect',),
    'poses': ('pose',),
    'prompt_objects': ('open_vocab',),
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
        faces_stage='faces',
        allowed=KIND_ALLOWED[kind],
        built=frozenset(STAGES),
        default='full',
        custom='custom',
    )


FAMILIES: Final[Mapping[ChoiceKind, StageFamily[ProcessingStage, PresetName]]] = {
    kind: _family(kind) for kind in KINDS
}
"""The photo stages as one family for each kind of project."""


def preset_stages(
    name: PresetName, kind: ChoiceKind, *, faces_enabled: bool
) -> frozenset[ProcessingStage] | None:
    """The stages of preset ``name`` for ``kind`` on this server: its set, less ``faces`` while the
    deployment switch is off. ``None`` for a preset the kind refuses (and for ``custom``)."""
    return stage_choice.preset_stages(FAMILIES[kind], name, faces_allowed=faces_enabled)


def preset_named(
    kind: ChoiceKind, stages: frozenset[ProcessingStage], *, faces_enabled: bool
) -> PresetName:
    """The preset whose set for ``kind`` on this server is exactly ``stages``, else ``custom``."""
    return stage_choice.preset_named(FAMILIES[kind], stages, faces_allowed=faces_enabled)


def needed_by(stage: ProcessingStage) -> tuple[ProcessingStage, ...]:
    """The stages that need ``stage`` (turning it off turns these off first)."""
    return stage_choice.needed_by(FAMILIES['library'], stage)


def resolve_choice(
    kind: ChoiceKind,
    *,
    preset: PresetName | None = None,
    stages: Iterable[str] | None = None,
    faces_enabled: bool,
) -> ProcessingChoice:
    """The choice a write asks for. ``faces_enabled`` is the deployment switch (``OP_FACES_ENABLED``).

    Exactly one of ``preset`` and ``stages`` is given. ``stages`` holds the effective stage set,
    ``faces`` included for a library. A preset gives its stages this server can run
    (:func:`preset_stages`); a stage set is taken as written and refused, never trimmed.

    Raises:
        ChoiceError: the choice cannot run exactly as written.
        ValueError: both or neither of ``preset`` and ``stages`` were given (a caller bug; the wire
            model refuses it first).
    """
    name, chosen = stage_choice.resolve(
        FAMILIES[kind], preset=preset, stages=stages, faces_allowed=faces_enabled
    )
    return ProcessingChoice(kind, name, chosen)


def stored_form(choice: ProcessingChoice) -> dict[str, Any]:
    """The document written to ``project_settings.processing`` for ``choice``."""
    return stage_choice.stored_form(FAMILIES[choice.kind], choice.preset, choice.stages)


def stored_choice(
    kind: ChoiceKind,
    stored: Mapping[str, object] | None,
    *,
    library_faces: bool | None,
    faces_enabled: bool,
) -> ProcessingChoice:
    """The choice a project runs: its stored document, or ``full`` when it has none.

    ``library_faces`` is the library setting ``faces_enabled`` for a library and ``None`` for a
    workspace (anything else is a caller bug). ``faces_enabled`` is the deployment switch: ``faces``
    is on only when both are, the rule of ``faces_on``. The stored ``preset`` is not trusted: the
    name comes from the set, so it cannot disagree with it after a faces switch moves on its own.

    Raises:
        ChoiceError: ``stored_malformed`` for a document of the wrong shape, ``stage_not_supported``
            or ``missing_dependency`` for a set the kind or the needs table refuse. Never repaired.
    """
    if (library_faces is None) != (kind == 'workspace'):
        msg = 'library_faces is the library setting: given for a library, None for a workspace'
        raise ValueError(msg)
    name, chosen = stage_choice.stored_stages(
        FAMILIES[kind], stored, library_faces=bool(library_faces), faces_allowed=faces_enabled
    )
    return ProcessingChoice(kind, name, chosen)


@dataclass(frozen=True)
class Narrowed:
    """A choice narrowed for one run, and which stages the narrowing took away."""

    choice: ProcessingChoice
    dropped: tuple[ProcessingStage, ...]
    """The stages the run does not run that the stored choice does: the ones asked off and the ones
    that needed them, in stage order. Empty when the override changed nothing."""


def narrow(
    choice: ProcessingChoice, override: Mapping[str, bool], *, faces_enabled: bool
) -> Narrowed:
    """``choice`` for one run (``faces_enabled`` is the deployment switch, which names the preset): a ``False`` drops that stage and every stage that needs it, a ``True``
    for a stage the choice has on is a no-op. A request never widens a project's choice.

    Raises:
        ChoiceError: ``stage_not_supported`` for a name that is no stage; ``stage_not_in_choice`` for
            a ``True`` on a stage the choice has off.
    """
    narrowed = stage_choice.narrow(
        FAMILIES[choice.kind], choice.stages, override, faces_allowed=faces_enabled
    )
    return Narrowed(
        ProcessingChoice(choice.kind, narrowed.preset, narrowed.stages), narrowed.dropped
    )


def stored_runs(stored: Mapping[str, object] | None, stage: ProcessingStage) -> bool:
    """Whether a stored document runs ``stage``, without the kind: a reader that only needs one stage
    (a gate on a background step) calls this on the settings row it already holds. ``None`` is ``full``.
    ``faces`` is not stored (a library keeps it in its own setting), so it is refused.

    Raises:
        ChoiceError: the document is malformed (see :func:`stored_choice`).
        ValueError: ``stage`` is ``faces`` (a caller bug).
    """
    if stage == 'faces':
        msg = 'faces is the library setting faces_enabled, not a stored stage'
        raise ValueError(msg)
    if stored is None:
        return stage in _FULL_LIBRARY
    return stage in stage_choice.stored_on(FAMILIES['library'], stored, frozenset())


def engine_branches(choice: ProcessingChoice) -> tuple[Branch, ...]:
    """The plan branches the engine runs for ``choice``, in canonical order. May be empty: a bare
    store (decode, thumbnail, metadata) is valid."""
    wanted = {b for s in choice.stages for b in _STAGE_BRANCHES.get(s, ())}
    return tuple(b for b in BRANCHES if b in wanted)


def ingest_plan(choice: ProcessingChoice) -> ResolvedPlan:
    """The plan of an ingest under ``choice``. ``resolve()`` refuses an empty plan (``empty_plan``),
    so a choice with no engine branch gets the bare-store plan directly, as the core recipe does."""
    route: RouteKey = 'library_ingest' if choice.kind == 'library' else 'curation_ingest'
    return ResolvedPlan(route, engine_branches(choice))


def effects(choice: ProcessingChoice) -> tuple[FeatureEffect[ProcessingStage], ...]:
    """Every feature the kind offers, with whether its stages are all on."""
    return stage_choice.effects(FAMILIES[choice.kind], choice.stages)
