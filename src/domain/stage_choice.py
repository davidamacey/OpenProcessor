"""The rules of a stage choice, shared by every family of stages: which stages a family may hold, which a
preset sets, what each needs, how a stored document is read and how one run narrows it.

A *family* is a closed vocabulary of stages with its presets and its dependency table: the photo pipeline
(:mod:`src.domain.processing_choice`, one family per kind of project) and the video analysis
(:mod:`src.domain.video_choice`). Everything here is pure (no I/O, no pydantic, no import of ``src``), so
both families answer the same refusal for the same fault, in the order below:

1. **The preset exists in the family** (``preset_not_supported``). ``custom`` is not a set to pick.
2. **The family allows every stage** (``stage_not_supported``) and **this server's code runs it**
   (``stage_not_built``).
3. **Faces need the ceiling** (``faces_disabled``): a stage set that names the faces stage is refused while
   the caller's ceiling is off; a preset means its stages less faces (:func:`preset_stages`).
4. **Every stage's needs are on** (``missing_dependency``, naming the missing stage). A stage may also
   need *one of* a group (``requires_any``): it is refused only when every stage of the group is off, and
   the refusal names the group's first stage.

Nothing is added or dropped to make a set valid: the person fixes the set. A stored document is read by
:func:`stored_stages` under rules 2 and 4 plus its shape and is never repaired.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal


if TYPE_CHECKING:
    from collections.abc import Iterable


ChoiceErrorReason = Literal[
    'missing_dependency',
    'stage_not_supported',
    'faces_disabled',
    'preset_not_supported',
    'stored_malformed',
    'stage_not_in_choice',
    # the video family's own faults (:mod:`src.domain.video_choice`)
    'stage_not_built',
    'model_missing',
    'unknown_class',
    'detector_not_detect',
    'bad_interval',
]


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
class StageFamily[S: str, P: str]:
    """One closed vocabulary of stages and everything the rules need to know about it."""

    stages: tuple[S, ...]
    """Every stage, in the order they are shown and checked."""
    presets: Mapping[P, frozenset[S] | None]
    """The named presets and their stages (``None``: named here but refused by this family). ``custom`` is
    not in it."""
    requires: Mapping[S, tuple[S, ...]]
    feature_needs: Mapping[str, tuple[S, ...]]
    faces_stage: S | None
    """The stage under the faces ceiling: a caller keeps it in its own setting, so a stored document never
    holds it."""
    allowed: frozenset[S]
    """The stages this family holds for this kind of caller (a workspace holds fewer photo stages)."""
    built: frozenset[S]
    """The stages this server's code runs."""
    default: P
    """The preset a caller that never stored a choice reads as."""
    custom: P
    requires_any: Mapping[S, tuple[S, ...]] = field(default_factory=dict)
    """Stages that need at least one stage of a group on, beside the all-of ``requires``."""


@dataclass(frozen=True)
class FeatureEffect[S: str]:
    """Whether one feature works for new work under a stage set, and the stages it needs."""

    feature: str
    available: bool
    needs: tuple[S, ...]


@dataclass(frozen=True)
class Narrowed[S: str, P: str]:
    """A stage set narrowed for one run, and which stages the narrowing took away."""

    preset: P
    stages: frozenset[S]
    dropped: tuple[S, ...]
    """The stages the run does not run that the stored choice does: the ones asked off and the ones that
    needed them, in stage order. Empty when the override changed nothing."""


def preset_stages[S: str, P: str](
    family: StageFamily[S, P], name: P, *, faces_allowed: bool
) -> frozenset[S] | None:
    """The stages of preset ``name`` on this server: its set, less the faces stage while the ceiling is
    off. ``None`` for a preset the family refuses (and for ``custom``)."""
    chosen = family.presets.get(name)
    if chosen is None or faces_allowed or family.faces_stage is None:
        return chosen
    return chosen - {family.faces_stage}


def preset_named[S: str, P: str](
    family: StageFamily[S, P], stages: frozenset[S], *, faces_allowed: bool
) -> P:
    """The preset whose set on this server is exactly ``stages``, else ``custom``."""
    for name in family.presets:
        if preset_stages(family, name, faces_allowed=faces_allowed) == stages:
            return name
    return family.custom


def needed_by[S: str, P: str](family: StageFamily[S, P], stage: S) -> tuple[S, ...]:
    """The stages that need ``stage`` (turning it off turns these off first)."""
    return tuple(
        s
        for s in family.stages
        if stage in family.requires.get(s, ()) or stage in family.requires_any.get(s, ())
    )


def _unmet[S: str, P: str](
    family: StageFamily[S, P], stage: S, on: set[S] | frozenset[S]
) -> S | None:
    """The first need of ``stage`` that ``on`` does not meet: a missing all-of stage, else the first stage
    of an any-of group that is all off. ``None`` when every need is met."""
    for needed in family.requires.get(stage, ()):
        if needed not in on:
            return needed
    group = family.requires_any.get(stage, ())
    if group and not any(n in on for n in group):
        return group[0]
    return None


def stored_keys[S: str, P: str](family: StageFamily[S, P]) -> tuple[S, ...]:
    """The keys of ``stages`` in a stored document: every stage but the faces stage."""
    return tuple(s for s in family.stages if s != family.faces_stage)


def check_runnable[S: str, P: str](family: StageFamily[S, P], stages: frozenset[S]) -> None:
    """Rule 2: the family allows every stage of ``stages`` and this server's code runs it."""
    for stage in family.stages:
        if stage in stages and stage not in family.allowed:
            raise ChoiceError('stage_not_supported', stage)
    for stage in family.stages:
        if stage in stages and stage not in family.built:
            raise ChoiceError('stage_not_built', stage)


def check_needs[S: str, P: str](family: StageFamily[S, P], stages: frozenset[S]) -> None:
    for stage in family.stages:
        if stage not in stages:
            continue
        needed = _unmet(family, stage, stages)
        if needed is not None:
            raise ChoiceError('missing_dependency', needed)


def named_stages[S: str, P: str](family: StageFamily[S, P], names: Iterable[str]) -> frozenset[S]:
    """The stages ``names`` spell, in a set.

    Raises:
        ChoiceError: ``stage_not_supported`` for a name that is no stage of the family.
    """
    listed = tuple(names)
    wanted = set(listed)
    known = set(family.stages)
    unknown = next((n for n in listed if n not in known), None)
    if unknown is not None:
        raise ChoiceError('stage_not_supported', unknown)
    return frozenset(s for s in family.stages if s in wanted)


def resolve[S: str, P: str](
    family: StageFamily[S, P],
    *,
    preset: P | None = None,
    stages: Iterable[str] | None = None,
    faces_allowed: bool,
) -> tuple[P, frozenset[S]]:
    """The preset name and stages a write asks for. Exactly one of ``preset`` and ``stages`` is given. A
    preset gives its stages less faces while ``faces_allowed`` is off; a stage set is taken as written and
    refused, never trimmed.

    Raises:
        ChoiceError: the choice cannot run exactly as written.
        ValueError: both or neither of ``preset`` and ``stages`` were given (a caller bug; the wire
            model refuses it first).
    """
    if (preset is None) == (stages is None):
        msg = 'give exactly one of preset and stages'
        raise ValueError(msg)
    if preset is not None:
        chosen = preset_stages(family, preset, faces_allowed=faces_allowed)
        if chosen is None:
            raise ChoiceError('preset_not_supported', preset)
    else:
        chosen = named_stages(family, stages or ())
    check_runnable(family, chosen)
    if family.faces_stage in chosen and not faces_allowed:
        raise ChoiceError('faces_disabled', family.faces_stage)
    check_needs(family, chosen)
    return preset_named(family, chosen, faces_allowed=faces_allowed), chosen


def stored_form[S: str, P: str](
    family: StageFamily[S, P], preset: P, stages: frozenset[S]
) -> dict[str, Any]:
    """The ``preset`` and ``stages`` of a stored document (a family adds its own keys beside them)."""
    return {'preset': preset, 'stages': {s: s in stages for s in stored_keys(family)}}


def stored_on[S: str, P: str](
    family: StageFamily[S, P], stored: object, extra_keys: frozenset[str]
) -> set[str]:
    """The stages a stored document switches on, after checking its shape: an object with exactly
    ``preset``, ``stages`` and ``extra_keys``, every stage key present, every value a bool."""
    if not isinstance(stored, Mapping):
        # a JSON array, string or number in the column (a hand edit)
        raise ChoiceError('stored_malformed')
    stages = stored.get('stages')
    if (
        set(stored) != {'preset', 'stages'} | extra_keys
        or (stored['preset'] != family.custom and stored['preset'] not in family.presets)
        or not isinstance(stages, dict)
    ):
        raise ChoiceError('stored_malformed')
    unknown = next((k for k in stages if k not in family.stages), None)
    if unknown is not None:
        raise ChoiceError('stage_not_supported', str(unknown))
    if set(stages) != set(stored_keys(family)) or not all(
        isinstance(v, bool) for v in stages.values()
    ):
        raise ChoiceError('stored_malformed')
    return {s for s, on in stages.items() if on}


def stored_stages[S: str, P: str](
    family: StageFamily[S, P],
    stored: Mapping[str, object] | None,
    *,
    library_faces: bool,
    faces_allowed: bool,
    extra_keys: frozenset[str] = frozenset(),
) -> tuple[P, frozenset[S]]:
    """The stages a caller runs: its stored document, or the family's default preset when it has none.

    ``library_faces`` is the caller's own faces setting; the faces stage is on only when it and
    ``faces_allowed`` both are. The stored ``preset`` is not trusted: the name comes from the set, so it
    cannot disagree with it after a faces setting moves on its own.

    Raises:
        ChoiceError: ``stored_malformed`` for a document of the wrong shape, or the rule a set breaks
            (``stage_not_supported``, ``stage_not_built``, ``missing_dependency``). Never repaired.
    """
    on: set[str]
    if stored is None:
        on = set(family.presets[family.default] or ())
        on.discard(family.faces_stage or '')
    else:
        on = stored_on(family, stored, extra_keys)
    if library_faces and faces_allowed and family.faces_stage is not None:
        on.add(family.faces_stage)
    chosen = frozenset(s for s in family.stages if s in on)
    check_runnable(family, chosen)
    check_needs(family, chosen)
    return preset_named(family, chosen, faces_allowed=faces_allowed), chosen


def narrow[S: str, P: str](
    family: StageFamily[S, P],
    stages: frozenset[S],
    override: Mapping[str, bool],
    *,
    faces_allowed: bool,
) -> Narrowed[S, P]:
    """``stages`` for one run: a ``False`` drops that stage and every stage that needs it, a ``True`` for a
    stage that is on is a no-op. A request never widens a stored choice.

    Raises:
        ChoiceError: ``stage_not_supported`` for a name that is no stage; ``stage_not_in_choice`` for a
            ``True`` on a stage that is off.
    """
    named_stages(family, override)
    for stage, wanted in override.items():
        if wanted and stage not in stages:
            raise ChoiceError('stage_not_in_choice', stage)
    kept = set(stages) - {s for s, wanted in override.items() if not wanted}
    shrinking = True
    while shrinking:  # a stage whose need was dropped goes too, and what needed that
        gone = {s for s in kept if _unmet(family, s, kept) is not None}
        kept -= gone
        shrinking = bool(gone)
    narrowed = frozenset(s for s in family.stages if s in kept)
    dropped = tuple(s for s in family.stages if s in stages and s not in narrowed)
    return Narrowed(preset_named(family, narrowed, faces_allowed=faces_allowed), narrowed, dropped)


def effects[S: str, P: str](
    family: StageFamily[S, P], stages: frozenset[S]
) -> tuple[FeatureEffect[S], ...]:
    """Every feature the family offers, with whether its stages are all on."""
    return tuple(
        FeatureEffect(feature, all(s in stages for s in needs), needs)
        for feature, needs in family.feature_needs.items()
        if set(needs) <= family.allowed
    )
