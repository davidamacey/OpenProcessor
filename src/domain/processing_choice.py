"""The processing choice: which stages of the photo pipeline a project runs, and the fail-closed rules.

A project has one choice, either a named preset or a custom set of stages. This module is the one
place that says what a choice may be. Pure rules: no I/O, no pydantic, and the only import is
:mod:`src.domain.processing_plan` (the frame-engine image reads that module and carries no
``src.config``, so this one stays importable next to it).

The rules, in the order they are checked:

1. **The preset exists for the kind.** ``like_immich`` needs a face and a text store, which a
   workspace has not (``preset_not_supported``). ``custom`` is not a set to pick: send the stages.
2. **The kind allows every stage** (:data:`KIND_ALLOWED`; ``stage_not_supported``).
3. **Faces need the deployment's switch** (``OP_FACES_ENABLED``; ``faces_disabled``). A stage set
   that names ``faces`` is refused while it is off; a preset means its stages this server can run
   (:func:`preset_stages`), so it leaves ``faces`` out, as the routes' default plans do
   (:func:`src.domain.processing_plan.resolve`); a read leaves ``faces`` out too. The switch is
   deployment state, not part of the stored choice, so turning it off never makes a stored choice
   invalid, and no choice read on a server with faces off ever runs them.
4. **Every stage's needs are on** (:data:`STAGE_REQUIRES`; ``missing_dependency``, naming the
   missing stage).

A request may only narrow the stored choice (:func:`narrow`): a stage the choice has off cannot be
turned on for one run (``stage_not_in_choice``).

Nothing is added or dropped to make a set valid: the person fixes the set. The stored choice of a
project is read by :func:`stored_choice` under rules 2 and 4 plus its shape, and a stored value
that breaks one is refused with :class:`ChoiceError`, never repaired (ingest then answers 409
``processing_invalid``).

A library's ``faces`` stage is the library setting ``faces_enabled``; the stored document never
holds it (design section 3.5). :func:`stored_choice` takes it from the caller.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, get_args

from src.domain.processing_plan import BRANCHES, Branch, ResolvedPlan, RouteKey


if TYPE_CHECKING:
    from collections.abc import Iterable


ProcessingStage = Literal[
    'detect',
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
PresetName = Literal['detect_and_label', 'detect_cluster_label', 'full', 'like_immich', 'custom']
# Declared here and pinned equal to ``src.config.projects.ProjectKind`` by a test: the frame-engine
# image has no ``src.config``.
ChoiceKind = Literal['workspace', 'library']
ChoiceErrorReason = Literal[
    'missing_dependency',
    'stage_not_supported',
    'faces_disabled',
    'preset_not_supported',
    'stored_malformed',
    'stage_not_in_choice',
]

STAGES: Final[tuple[ProcessingStage, ...]] = get_args(ProcessingStage)
PRESETS: Final[tuple[PresetName, ...]] = get_args(PresetName)
KINDS: Final[tuple[ChoiceKind, ...]] = get_args(ChoiceKind)

STAGE_REQUIRES: Final[Mapping[ProcessingStage, tuple[ProcessingStage, ...]]] = {
    'region': ('detect',),
    'embed_crops': ('detect',),
    'clustering': ('embed_crops',),
    'near_duplicates': ('embed_frame',),
}
KIND_ALLOWED: Final[Mapping[ChoiceKind, frozenset[ProcessingStage]]] = {
    'library': frozenset(STAGES),
    'workspace': frozenset(
        {'detect', 'region', 'embed_crops', 'embed_frame', 'near_duplicates', 'clustering'}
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
    # Immich's backend work: whole-photo vectors, faces, text and duplicates, with previews at ingest.
    'like_immich': {
        'library': frozenset({'embed_frame', 'faces', 'ocr', 'near_duplicates', 'previews'}),
        'workspace': None,  # no face or text store
    },
    # not a set: the person names the stages
    'custom': {'library': None, 'workspace': None},
}
"""The stages of each preset for each kind. ``None`` is a preset the kind refuses."""

# The engine branches a stage runs. ``region`` only gates the region stage at ingest (the plate pass
# is the one branch use of it), and ``near_duplicates``, ``clustering`` and ``previews`` gate Python
# steps, so none of the four is an engine branch here.
_STAGE_BRANCHES: Final[Mapping[ProcessingStage, tuple[Branch, ...]]] = {
    'detect': ('detect',),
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
}
"""What each feature a person uses needs, by stage. The words (labels and sentences) are in
:mod:`src.domain.processing_words`; a feature is offered to a kind only when the kind allows all of
its stages."""


class ChoiceError(ValueError):
    """A choice the server cannot run exactly as written (HTTP 422 on a write, 409 at ingest).

    ``stage`` names the stage at fault: the missing one for ``missing_dependency``; ``None`` when no
    one stage is (a malformed stored document).
    """

    def __init__(self, reason: ChoiceErrorReason, stage: str | None = None) -> None:
        self.reason = reason
        self.stage = stage
        super().__init__(f'{reason}: {stage}' if stage else reason)


@dataclass(frozen=True)
class ProcessingChoice:
    """The stages a project runs. ``preset`` is derived from ``stages``, so it never disagrees."""

    kind: ChoiceKind
    preset: PresetName
    stages: frozenset[ProcessingStage]

    def runs(self, stage: ProcessingStage) -> bool:
        return stage in self.stages


@dataclass(frozen=True)
class FeatureEffect:
    """Whether one feature works for new photos under a choice, and the stages it needs."""

    feature: str
    available: bool
    needs: tuple[ProcessingStage, ...]


def preset_stages(
    name: PresetName, kind: ChoiceKind, *, faces_enabled: bool
) -> frozenset[ProcessingStage] | None:
    """The stages of preset ``name`` for ``kind`` on this server: its set, less ``faces`` while the
    deployment switch is off. ``None`` for a preset the kind refuses (and for ``custom``)."""
    chosen = PRESET_STAGES[name][kind]
    if chosen is None or faces_enabled:
        return chosen
    return chosen - {'faces'}


def preset_named(
    kind: ChoiceKind, stages: frozenset[ProcessingStage], *, faces_enabled: bool
) -> PresetName:
    """The preset whose set for ``kind`` on this server is exactly ``stages``, else ``custom``."""
    for name in PRESETS:
        if preset_stages(name, kind, faces_enabled=faces_enabled) == stages:
            return name
    return 'custom'


def needed_by(stage: ProcessingStage) -> tuple[ProcessingStage, ...]:
    """The stages that need ``stage`` (turning it off turns these off first)."""
    return tuple(s for s in STAGES if stage in STAGE_REQUIRES.get(s, ()))


def _check_kind(kind: ChoiceKind, stages: frozenset[ProcessingStage]) -> None:
    for stage in STAGES:
        if stage in stages and stage not in KIND_ALLOWED[kind]:
            raise ChoiceError('stage_not_supported', stage)


def _check_needs(stages: frozenset[ProcessingStage]) -> None:
    for stage in STAGES:
        if stage not in stages:
            continue
        for needed in STAGE_REQUIRES.get(stage, ()):
            if needed not in stages:
                raise ChoiceError('missing_dependency', needed)


def _named_stages(names: Iterable[str]) -> frozenset[ProcessingStage]:
    known = set(STAGES)
    unknown = next((n for n in names if n not in known), None)
    if unknown is not None:
        raise ChoiceError('stage_not_supported', unknown)
    return frozenset(s for s in STAGES if s in set(names))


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
    if (preset is None) == (stages is None):
        msg = 'give exactly one of preset and stages'
        raise ValueError(msg)
    if preset is not None:
        chosen = preset_stages(preset, kind, faces_enabled=faces_enabled)
        if chosen is None:
            raise ChoiceError('preset_not_supported', preset)
    else:
        chosen = _named_stages(stages or ())
    _check_kind(kind, chosen)
    if 'faces' in chosen and not faces_enabled:
        raise ChoiceError('faces_disabled', 'faces')
    _check_needs(chosen)
    return ProcessingChoice(kind, preset_named(kind, chosen, faces_enabled=faces_enabled), chosen)


STORED_STAGE_KEYS: Final[tuple[ProcessingStage, ...]] = tuple(s for s in STAGES if s != 'faces')
"""The keys of ``stages`` in a stored document: every stage but ``faces``, which a library keeps in
its own setting and a workspace never runs."""


def stored_form(choice: ProcessingChoice) -> dict[str, Any]:
    """The document written to ``project_settings.processing`` for ``choice``."""
    return {
        'preset': choice.preset,
        'stages': {s: s in choice.stages for s in STORED_STAGE_KEYS},
    }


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
    on: set[str]
    if stored is None:
        on = set(PRESET_STAGES['full'][kind] or ())
        on.discard('faces')
    else:
        on = _stored_on(stored)
    if library_faces and faces_enabled:
        on.add('faces')
    chosen = frozenset(s for s in STAGES if s in on)
    _check_kind(kind, chosen)
    _check_needs(chosen)
    return ProcessingChoice(kind, preset_named(kind, chosen, faces_enabled=faces_enabled), chosen)


def _stored_on(stored: object) -> set[str]:
    """The stages a stored document switches on, after checking its shape: an object with exactly
    ``preset`` and ``stages``, every stage key present, every value a bool."""
    if not isinstance(stored, Mapping):
        # a JSON array, string or number in the column (a hand edit)
        raise ChoiceError('stored_malformed')
    stages = stored.get('stages')
    if (
        set(stored) != {'preset', 'stages'}
        or stored['preset'] not in PRESETS
        or not isinstance(stages, dict)
    ):
        raise ChoiceError('stored_malformed')
    unknown = next((k for k in stages if k not in STAGES), None)
    if unknown is not None:
        raise ChoiceError('stage_not_supported', str(unknown))
    if set(stages) != set(STORED_STAGE_KEYS) or not all(
        isinstance(v, bool) for v in stages.values()
    ):
        raise ChoiceError('stored_malformed')
    return {s for s, on in stages.items() if on}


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
    _named_stages(override)
    for stage, wanted in override.items():
        if wanted and stage not in choice.stages:
            raise ChoiceError('stage_not_in_choice', stage)
    kept = set(choice.stages) - {s for s, wanted in override.items() if not wanted}
    shrinking = True
    while shrinking:  # a stage whose need was dropped goes too, and what needed that
        gone = {s for s in kept if any(n not in kept for n in STAGE_REQUIRES.get(s, ()))}
        kept -= gone
        shrinking = bool(gone)
    stages = frozenset(s for s in STAGES if s in kept)
    dropped = tuple(s for s in STAGES if s in choice.stages and s not in stages)
    return Narrowed(
        ProcessingChoice(
            choice.kind, preset_named(choice.kind, stages, faces_enabled=faces_enabled), stages
        ),
        dropped,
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
    return stage in _stored_on(stored)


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


def effects(choice: ProcessingChoice) -> tuple[FeatureEffect, ...]:
    """Every feature the kind offers, with whether its stages are all on."""
    allowed = KIND_ALLOWED[choice.kind]
    return tuple(
        FeatureEffect(feature, all(s in choice.stages for s in needs), needs)
        for feature, needs in FEATURE_NEEDS.items()
        if set(needs) <= allowed
    )
