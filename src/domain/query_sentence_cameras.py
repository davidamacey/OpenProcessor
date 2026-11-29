"""Cameras as the words people type for them: makes with their short forms, model prefixes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.domain.query_sentence_text import PIECE, WORD, Reading, fold


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.domain.query_sentence_text import Words


@dataclass(frozen=True)
class CameraIndex:
    """The cameras as the words people type for them: makes and short forms, model prefixes."""

    makes: Mapping[tuple[str, ...], frozenset[str]]
    prefixes: Mapping[tuple[str, ...], frozenset[tuple[str, str]]]
    models_of: Mapping[str, frozenset[str]]
    shown: Mapping[str, str]


def camera_index(pairs: Sequence[tuple[str, str]], words: Words) -> CameraIndex:
    """Index the pairs: a make by its words, its first word and the short forms of the language
    file; a model by every prefix of its words and of its words without the make's first word."""
    makes: dict[tuple[str, ...], set[str]] = {}
    prefixes: dict[tuple[str, ...], set[tuple[str, str]]] = {}
    models_of: dict[str, set[str]] = {}
    shown: dict[str, str] = {}
    for make, model in sorted(set(pairs)):
        key = ' '.join(PIECE.findall(fold(make)))
        mtoks = tuple(key.split())
        if key:  # a camera that wrote no make has a model only
            shown.setdefault(key, make)
            models_of.setdefault(key, set()).add(model)
            forms = {mtoks, mtoks[:1]}
            for form, target in words.make_forms.items():
                if tuple(PIECE.findall(fold(target))) in (mtoks, mtoks[:1]):
                    forms.add(tuple(PIECE.findall(fold(form))))
            for spelled in forms:
                makes.setdefault(spelled, set()).add(key)
        toks = tuple(PIECE.findall(fold(model)))
        spoken = [toks, *([toks[1:]] if len(toks) > 1 and toks[:1] == mtoks[:1] else [])]
        for f in spoken:
            for k in range(1, len(f) + 1):
                prefixes.setdefault(f[:k], set()).add((make, model))
    return CameraIndex(
        {k: frozenset(v) for k, v in makes.items()},
        {k: frozenset(v) for k, v in prefixes.items()},
        {k: frozenset(v) for k, v in models_of.items()},
        shown,
    )


def _camera_run_ok(run: tuple[str, ...], words: Words) -> bool:
    """A single word is a camera model only from three letters and when it is no loose word of
    the language file (``pro``, ``max``, ``mark``)."""
    return len(run) > 1 or (len(run[0]) >= 3 and run[0] not in words.model_stop)


def camera_readings(run: tuple[str, ...], cams: CameraIndex, words: Words) -> list[Reading]:
    if run in cams.makes:
        return [
            Reading(
                'camera_make',
                key,
                cams.shown[key],
                terms={'camera_model': sorted(cams.models_of[key])},
            )
            for key in sorted(cams.makes[run])
        ]
    if run in cams.prefixes and _camera_run_ok(run, words):
        models = sorted({model for _make, model in cams.prefixes[run]})
        return [
            Reading(
                'camera_model',
                ' '.join(run),
                _shown_run(run, models[0]),
                terms={'camera_model': models},
            )
        ]
    return []


def _shown_run(run: tuple[str, ...], model: str) -> str:
    """The run as the library writes the model: its first words, or the words after the make."""
    written = WORD.findall(model)
    folded = [w for w in (PIECE.findall(fold(x)) for x in written) if w]
    skip = 0 if tuple(w[0] for w in folded[: len(run)]) == run else 1
    return ' '.join(written[skip : skip + len(run)])


def make_key(make: str) -> str:
    return ' '.join(PIECE.findall(fold(make)))
