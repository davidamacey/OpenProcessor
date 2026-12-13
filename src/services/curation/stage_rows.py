"""The rows every family of stages serves on the Processing page: one row per stage, one option per preset,
one effect per feature.

Pure: a family (:class:`~src.domain.stage_choice.StageFamily`), its words and the stage set in, wire models out.
What a stage's row says about the server (a model that is not installed, faces off) is decided by the caller
and passed in as the sentence, so nothing here knows what a stage is. The photo family builds
:class:`~src.schemas.curation.processing.StageRow` and the video family its own subclass of the same shape.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain import stage_choice
from src.domain.stage_choice import ChoiceError


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pydantic import BaseModel

    from src.domain.processing_words import FamilyWords
    from src.domain.stage_choice import StageFamily, Switch


def stage_rows[S: str, P: str, R](
    family: StageFamily[S, P],
    words: FamilyWords[S, P],
    stages: frozenset[S],
    row: Callable[..., R],
    *,
    reasons: Mapping[S, str],
    notes: Mapping[S, str] | None = None,
) -> list[R]:
    """One row per stage of ``family``. ``reasons`` holds the sentence of each stage this server or this kind
    of project cannot run (the row is then unavailable); ``notes`` a sentence about a stage in this project."""
    return [
        row(
            stage=s,
            label=words.stage_labels[s],
            description=words.stage_descriptions[s],
            on=s in stages,
            available=s not in reasons,
            unavailable_reason=reasons.get(s),
            needs=list(stage_choice.needs_of(family, s)),
            needs_any=list(family.requires_any.get(s, ())),
            needed_by=list(stage_choice.needed_by(family, s)),
            note=(notes or {}).get(s),
        )
        for s in family.stages
    ]


def preset_options[S: str, P: str, R, T: BaseModel](
    family: StageFamily[S, P],
    words: FamilyWords[S, P],
    option: Callable[..., R],
    stage_set: Callable[[frozenset[S]], T],
    *,
    allowed: frozenset[Switch],
    refusal: Callable[[ChoiceError], str],
) -> list[R]:
    """One option per preset of ``family`` plus ``custom``: the stages this server runs for it (a switched stage
    left out while its switch is not in ``allowed``), or the ``refusal`` sentence of the rule it breaks."""
    out = []
    for name in (*family.presets, family.custom):
        chosen = family.presets.get(name)
        reason = None
        if name != family.custom:
            try:
                # the set this server runs for the preset, not the table's: a switch off leaves its stage out
                chosen = stage_choice.resolve(family, preset=name, allowed=allowed)[1]
            except ChoiceError as err:
                reason = refusal(err)
        out.append(
            option(
                name=name,
                label=words.preset_labels[name],
                description=words.preset_descriptions[name],
                stages=None if chosen is None else stage_set(chosen),
                available=reason is None,
                unavailable_reason=reason,
            )
        )
    return out


def feature_effects[S: str, P: str, R](
    family: StageFamily[S, P],
    words: FamilyWords[S, P],
    stages: frozenset[S],
    effect: Callable[..., R],
) -> list[R]:
    """One effect per feature the family offers: whether it works under ``stages`` and what is lost if not."""
    return [
        effect(
            feature=e.feature,
            label=words.feature_labels[e.feature],
            available=e.available,
            sentence=None if e.available else words.feature_off_sentences[e.feature],
            needs=list(family.feature_needs[e.feature]),
        )
        for e in stage_choice.effects(family, stages)
    ]
