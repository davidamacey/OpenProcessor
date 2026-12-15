"""Chapter captions: the meaning words of a chapter's photos, one batch read, from the title table only."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.db.repos.meaning_reads import PhotoMeaningRow
from src.domain.memory_selection import Pick, Selection, Shot
from src.domain.memory_titles import load_templates
from src.schemas.curation.meaning_set import MeaningEntry, MeaningSetBody
from src.services.library.meanings.document import LoadedSet
from src.services.library.memories import captions
from src.services.library.memories.store import MemoryPlan, chapter_rows
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from src.services.library.memories.candidates import Candidate


TEMPLATES = load_templates('en')
TAKEN = dt.datetime(2022, 7, 9, 12, tzinfo=dt.UTC)


def row(photo: int, name: str, weight: float | None = 0.5, kind: str = 'event_kind') -> Any:
    return PhotoMeaningRow(photo, 1, str(uuid.uuid4()), name, kind, weight)


def pick(photo: int, chapter: int) -> Pick:
    shot = Shot(photo, TAKEN, 0.5, 1.0, False, frozenset(), True, (), None)
    return Pick(shot, chapter, photo, 'member', ())


def selection(*pairs: tuple[int, int]) -> Selection:
    return Selection(tuple(pick(p, c) for p, c in pairs), 1 + max(c for _p, c in pairs))


def loaded(*names: tuple[str, str | None]) -> LoadedSet:
    entries = [
        MeaningEntry.model_validate(
            {
                'name': n,
                'kind': 'event_kind',
                'labels': {'en': n},
                'phrases': ['a photo of x', 'a photo of y'],
                'title_family': family,
            }
        )
        for n, family in names
    ]
    return LoadedSet(MeaningSetBody.model_construct(meanings=entries), 1)


def test_the_meaning_most_of_a_chapters_photos_match_wins_with_at_least_two() -> None:
    rows = {
        1: [row(1, 'hiking'), row(1, 'picnic')],
        2: [row(2, 'hiking')],
        3: [row(3, 'picnic', 0.9)],
        4: [row(4, 'hiking')],
    }
    assert captions.best_meaning(rows, [1, 2, 3, 4]) == 'hiking'  # three photos against two
    assert captions.best_meaning(rows, [1, 3]) == 'picnic'  # two photos, equal votes: best score
    assert captions.best_meaning(rows, [1]) is None  # one photo is not enough


def test_a_theme_or_setting_never_words_a_chapter() -> None:
    rows = {1: [row(1, 'snow', kind='theme')], 2: [row(2, 'snow', kind='theme')]}
    assert captions.best_meaning(rows, [1, 2]) is None


def run(
    rows: dict[int, list[Any]], chosen: Selection, titles: list[str], title: str, **k: Any
) -> Any:
    asked: dict[str, Any] = {}

    async def meanings_of_photos(_s: Any, _p: Any, keys: Any, kinds: Any) -> dict[int, list[Any]]:
        asked.update(keys=list(keys), kinds=tuple(kinds))
        return rows

    ld = k.get('loaded', loaded(('hiking', 'hiking'), ('mystery', None)))
    with pytest.MonkeyPatch.context() as m:
        m.setattr(captions.meaning_reads, 'meanings_of_photos', meanings_of_photos)
        read = asyncio.run(
            captions.read_meanings(fake_session(SimpleNamespace()), uuid.uuid4(), chosen, ld)
        )
    out = captions.chapter_captions(
        read, chosen, titles, title, loaded=ld, templates=TEMPLATES, language='en'
    )
    return out, asked


def test_each_chapter_is_worded_from_one_batch_read_of_the_meanings() -> None:
    rows = {
        1: [row(1, 'hiking')],
        2: [row(2, 'hiking')],
        3: [row(3, 'mystery')],
        4: [row(4, 'mystery')],
    }
    chosen = selection((1, 0), (2, 0), (3, 1), (4, 1))
    out, asked = run(rows, chosen, ['July 2022', 'July 2022'], 'Summer')
    # hiking has a row in the table; "mystery" has none, so its chapter gets no caption
    assert out == ('Up the trail', None)
    assert asked == {'keys': [1, 2, 3, 4], 'kinds': ('event_kind', 'theme', 'setting')}


def test_a_caption_that_repeats_the_memory_title_or_the_chapter_title_is_left_out() -> None:
    rows = {1: [row(1, 'hiking')], 2: [row(2, 'hiking')]}
    chosen = selection((1, 0), (2, 0))
    assert run(rows, chosen, ['Trail days'], 'Up the trail')[0] == (None,)
    assert run(rows, chosen, ['Up the trail'], 'Summer')[0] == (None,)


def test_with_no_meanings_set_there_are_no_captions() -> None:
    chosen = selection((1, 0), (2, 0))
    out, asked = run({}, chosen, ['A'], 'T', loaded=None)
    assert out == (None,)
    assert asked == {}


def test_a_meaning_is_worded_by_its_title_family_not_its_name() -> None:
    rows = {1: [row(1, 'trek')], 2: [row(2, 'trek')]}
    chosen = selection((1, 0), (2, 0))
    out, _ = run(rows, chosen, ['July 2022'], 'Summer', loaded=loaded(('trek', 'hiking')))
    assert out == ('Up the trail',)


def plan(titles: tuple[str, ...], caps: tuple[str | None, ...]) -> MemoryPlan:
    return MemoryPlan(
        candidate=cast('Candidate', None),
        title='t',
        title_source='template',
        subtitle=None,
        mood='calm',
        score=0.0,
        selection=Selection((), 0),
        chapter_titles=titles,
        chapter_captions=caps,
        reasons=(),
    )


def test_the_chapter_rows_carry_the_captions_and_none_where_the_plan_has_fewer() -> None:
    rows = chapter_rows(plan(('A', 'B', 'C'), ('Up the trail', None)), 9)
    assert [(r['idx'], r['title'], r['caption']) for r in rows] == [
        (0, 'A', 'Up the trail'),
        (1, 'B', None),
        (2, 'C', None),
    ]
    assert {r['entity_key'] for r in rows} == {9}
