"""A typed plate, resolved for the library's lists and its search box.

The filter (``plate_text`` and ``plate_text_match``) and the typed search both fold the text as
the stored readings are folded: the library's active region profile's confusable map over the letters
and digits (:func:`src.domain.region_text.fold`), so ``ABC-123`` finds ``ABC123``. The mode is read
at query time: while the library's effective mode is ``off`` a plate filter is refused (400
``plate_text_off``) and the typed search adds no plate list, so a switch to ``off`` or the ceiling
takes plates out of every answer at once.

Exact and fragment follow :mod:`src.services.curation.region_text_search`. Fuzzy means at most two
wrong characters (Levenshtein; a swap counts two): the same search with ``max_edits=2``, which reads
the deletion keys (PostgreSQL 18 ``fuzzystrmatch``,
https://www.postgresql.org/docs/18/fuzzystrmatch.html, with SymSpell-style keys in a GIN index since
``levenshtein_less_equal`` has no index support). Every refusal is a
:class:`~src.core.exceptions.RequestRejectedError`, so a route that turns ``ValueError`` into a plain
400 does not hide its code.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Final

from src.config.detection_profile import DetectionProfile
from src.core.exceptions import RequestRejectedError
from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import plate_text
from src.db.repos.library_search_reads import ranked_plates
from src.db.repos.text_search import folds_by_key, video_fragment_keys, video_near_keys
from src.domain.region_text import (
    FRAGMENT_MIN_CHARS,
    BoxTextQuery,
    FuzzyNotSupportedError,
    TextTooShortError,
    box_text_query,
    fold,
    lookalike_key,
)
from src.domain.typed_plate_text import MAX_CHARS
from src.services.curation.plate_text_mode import PlateTextOffError, project_mode
from src.services.curation.region_text_search import ResolvedBoxText, read_candidates
from src.services.record.context import active_region_profile


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.region_text import TextMatch

MAX_EDITS: Final = 2
TYPED_FOLDS_MAX: Final = 8
"""The most plates one typed query asks for: the whole text and each word of it."""
TOO_MANY_SENTENCE: Final = 'Too many matches: add more of the plate to narrow the search.'


def _refused(code: str, message: str) -> RequestRejectedError:
    return RequestRejectedError(400, {'error': code, 'message': message})


async def fold_profile(session: AsyncSession, project: uuid.UUID) -> DetectionProfile:
    """The profile the library's readings are folded under: its active region profile, else a neutral
    one (no confusables, an open alphabet), as the record folds a project with none."""
    return await active_region_profile(session, project) or DetectionProfile(name='region')


async def require_reading_on(session: AsyncSession, project: uuid.UUID) -> None:
    """Refuse a read of the library's plate readings while its effective mode is ``off``. Inside ``project_tx``.

    Raises:
        RequestRejectedError: 400 ``plate_text_off``.
    """
    if await project_mode(session, project) == 'off':
        exc = PlateTextOffError('shown')
        raise _refused(exc.code, str(exc))


async def resolve(
    session: AsyncSession, project: uuid.UUID, text: str, match: TextMatch
) -> ResolvedBoxText:
    """The search for ``text`` as the statement reads it. Runs inside the caller's ``project_tx``.

    Raises:
        RequestRejectedError: 400 ``plate_text_off``, ``text_too_short`` (a fragment under
            :data:`FRAGMENT_MIN_CHARS`), ``fuzzy_not_supported`` (a key outside 3 to 12 characters),
            ``text_invalid`` (no letter or digit) or ``plate_text_too_many`` (the candidates
            reached their cap).
    """
    if await project_mode(session, project) == 'off':
        exc = PlateTextOffError('searched')
        raise _refused(exc.code, str(exc))
    profile = await fold_profile(session, project)
    try:
        q = box_text_query(
            text, match, profile.text_confusables, profile.text_charset, max_edits=MAX_EDITS
        )
    except (TextTooShortError, FuzzyNotSupportedError) as exc:
        raise _refused(exc.code, str(exc)) from exc
    except ValueError as exc:
        raise _refused('text_invalid', str(exc)) from exc
    found = await read_candidates(session, project, q)
    found = await with_video_keys(session, q, found)
    if found.total_unknown or (q.fragment is not None and found.item_keys is None):
        raise _refused('plate_text_too_many', TOO_MANY_SENTENCE)
    return found


async def with_video_keys(
    session: AsyncSession, q: BoxTextQuery, found: ResolvedBoxText
) -> ResolvedBoxText:
    """``found`` with the look-alike keys the readings of videos are matched by: the keys of an exact or one-edit
    search as they are, the keys of the photo copy and of the videos' own deletion keys within two edits, the keys of
    the videos that hold a fragment. A video reading is searched by its stored key (``text_key``), so a plate seen in
    a video is found by what finds a photo."""
    if q.near is not None:
        key, edits = q.near
        more, capped = await video_near_keys(session, key, edits)
        keys = tuple(sorted({*found.keys, *more}))
    elif q.fragment is not None:
        more, capped = await video_fragment_keys(session, q.fragment)
        keys = tuple(more)
    else:
        return found
    return replace(found, keys=keys, total_unknown=found.total_unknown or capped)


async def typed_folds(session: AsyncSession, project: uuid.UUID, words: str) -> tuple[str, ...]:
    """The plates a typed search might name, folded: the whole text and each word of it, at least
    :data:`FRAGMENT_MIN_CHARS` and at most :data:`~src.domain.typed_plate_text.MAX_CHARS` characters, at most
    :data:`TYPED_FOLDS_MAX`. Empty while the effective mode is ``off``. Inside ``project_tx``."""
    if await project_mode(session, project) == 'off':
        return ()
    confusables = (await fold_profile(session, project)).text_confusables
    wanted = dict.fromkeys(fold(t, confusables) for t in (words, *words.split()))
    kept = [f for f in wanted if FRAGMENT_MIN_CHARS <= len(f) <= MAX_CHARS]
    return tuple(kept[:TYPED_FOLDS_MAX])


async def typed_text_keys(
    session: AsyncSession,
    project: uuid.UUID,
    where: Sequence[str],
    params: Mapping[str, Any],
    words: str,
    *,
    limit: int,
) -> list[int]:
    """The photos and videos inside the filter (``where`` and ``params`` of its list) whose stored plate has the
    look-alike key of a plate the typed ``words`` name (:func:`typed_folds`), at most ``limit``; none while plate
    reading is off. One more list of the search fusion, the exact words of the text list (research run R3)."""
    typed = await typed_folds(session, project, words)
    if not typed:
        return []
    keys = tuple(sorted({lookalike_key(f) for f in typed}))
    folds, _capped = await folds_by_key(session, keys)
    binder = Binder(prefix='plate')
    holds = plate_text.holding(BoxTextQuery(folds=tuple(folds)), None, project, binder, keys)
    return await ranked_plates(session, [*where, holds], {**params, **binder.params}, limit=limit)
