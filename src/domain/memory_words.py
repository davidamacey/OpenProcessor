"""The words of the today card: why a memory is shown, and the sentence of a birthday. Served in the
library's language, so no screen keeps its own list (the pattern of :mod:`src.domain.calendar_words`).

Every table is keyed by the language first (the languages of ``settings.TITLE_LANGUAGES``).
``tests/domain/test_memory_words.py`` pins each table to the codes of the wire, so a reason added to the
wire fails there until it has a word. A sentence names no person: the memory's own title does.
"""

from __future__ import annotations

from typing import Final


SURFACED_LABEL: Final = {'en': 'Shown today'}
"""The label of the reason item on a memory card."""
REASON_SENTENCES: Final = {
    'en': {
        'new': 'New',
        'anniversary_one': '{years} year ago this week',
        'anniversary_other': '{years} years ago this week',
        'rediscover': 'Photos you have not looked at for a long time',
        'tradition_one': 'Again after {years} year',
        'tradition_other': 'Again after {years} years',
        'tradition': 'A yearly tradition',
        'year_in_review': 'Your year in review',
    }
}
OCCASION_SENTENCES: Final = {
    'en': {
        'birthday_one': 'A birthday, {years} year ago',
        'birthday_other': 'A birthday, {years} years ago',
        'holiday_one': 'A holiday, {years} year ago',
        'holiday_other': 'A holiday, {years} years ago',
        'on_this_day': 'On this day',
        'calendar': 'From your calendar',
    }
}
"""The sentence of a reason ``occasion``, by the memory's kind (``birthday`` and ``holiday`` carry the years)."""
BIRTHDAY_SENTENCES: Final = {
    'en': {'turns': '{name} turns {turns}', 'plain': "{name}'s birthday"},
}
"""The label of a person on the today card: with the age they reach, or without a birth year."""


RANKING_REASONS: Final = {
    'en': {
        'not_enough': (
            'Save or dismiss a few more memories, at least 50 with 10 of each, and the library can start to '
            'learn what you like.'
        ),
        'no_gain': (
            'What you saved and dismissed does not yet say more than the standard order does, so nothing '
            'is offered.'
        ),
        'no_fit': 'There is no learned order to turn on yet.',
    }
}
"""Why the learned ranking is not offered (``not_enough``, ``no_gain``), and the refusal of turning on one that was
never fitted (``no_fit``)."""
RANKING_KIND_NOUNS: Final = {
    'en': {
        'on_this_day': 'on this day',
        'trip': 'trip',
        'event': 'event',
        'person': 'person',
        'holiday': 'holiday',
        'birthday': 'birthday',
        'calendar': 'calendar',
        'theme': 'theme',
        'period': 'month and year',
        'prompt': 'own',
        'rediscover': 'rediscovered',
        'tradition': 'tradition',
        'group': 'group',
        'last_seen': 'last time',
    }
}
"""The noun a kind of memory takes in "You saved 12 of 14 trip memories"."""
RANKING_KIND_SENTENCE: Final = {'en': 'You saved {saved} of {total} {noun} memories'}


def reason_sentence(language: str, reason: str, kind: str, years: int | None) -> str:
    """The sentence of the reason ``reason`` (a value of ``memory_surfaced.reason``) for a memory of ``kind``;
    ``years`` fills the braces of the reasons that carry them."""
    if reason == 'occasion':
        words = OCCASION_SENTENCES[language]
        key = kind if kind in {'on_this_day', 'calendar'} else f'{kind}{_number(years)}'
        return words[key].format(years=years)
    words = REASON_SENTENCES[language]
    if reason in {'anniversary', 'tradition'} and years is not None:
        return words[f'{reason}{_number(years)}'].format(years=years)
    return words[reason]


def birthday_label(language: str, name: str, turns: int | None) -> str:
    """ "Ana turns 7", or "Ana's birthday" when no birth year is known."""
    words = BIRTHDAY_SENTENCES[language]
    if turns is None:
        return words['plain'].format(name=name)
    return words['turns'].format(name=name, turns=turns)


def _number(years: int | None) -> str:
    return '_one' if years == 1 else '_other'


def ranking_reason(language: str, state: str) -> str | None:
    """The sentence the status serves for ``state``: only ``not_enough`` and ``no_gain`` have one."""
    return RANKING_REASONS[language].get(state) if state in {'not_enough', 'no_gain'} else None


def ranking_refusal(language: str, state: str) -> str:
    """The sentence of the refusal to turn the ranking on while ``state`` holds no offered fit."""
    return ranking_reason(language, state) or RANKING_REASONS[language]['no_fit']


def ranking_kind_sentence(language: str, kind: str, saved: int, total: int) -> str:
    """ "You saved 12 of 14 trip memories"."""
    noun = RANKING_KIND_NOUNS[language][kind]
    return RANKING_KIND_SENTENCE[language].format(saved=saved, total=total, noun=noun)
