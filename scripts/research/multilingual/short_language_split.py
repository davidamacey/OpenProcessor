"""Short-query language thresholds with a tune half and a held-out half (``docs/research/multilingual_search_eval.md``).

The words are ``tests/domain/data/query_language_cases.json``: the English words of one or two words (every
``english_group`` entry) and the ``short_words`` of es, fr, de and pt. Each stratum (English, and each language)
is shuffled with ``random.Random(SEED)`` and cut in half; the tune half picks ``FOREIGN_ENGLISH_BELOW`` and
``FOREIGN_LEAD`` (the grid below) and the held-out half only reports.

    short_language_split.py [--seed N]

The choice: no English word of the tune half is called foreign even with both thresholds loosened by ``--margin``
(an English word the cut-offs only just miss is not a safe cut-off), then the most foreign words sent on; a tie goes
to the smaller English share and then to no lead term at all (the simplest rule). ``--margin 0`` is the bare rule, which
over-fits the tune half. Needs ``lingua-language-detector``.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from src.domain import query_language as ql


SEED = 20261201
CASES = (
    Path(__file__).resolve().parents[3] / 'tests' / 'domain' / 'data' / 'query_language_cases.json'
)
LATIN = ('es', 'fr', 'de', 'pt')
BELOW = [round(0.02 + 0.01 * i, 2) for i in range(14)]
LEAD: list[float | None] = [None, *(round(0.4 + 0.05 * i, 2) for i in range(11))]


def _features(word: str) -> tuple[str | None, float, str, float]:
    """The detector's answer (``None`` when unsure), English probability, best language, its probability."""
    detector = ql._detector(1)
    found = detector.detect_language_of(word)
    values = detector.compute_language_confidence_values(word)
    english = sum(v.value for v in values if v.language.iso_code_639_1.name == 'EN')
    best = values[0]
    answer = None if found is None else found.iso_code_639_1.name.lower()
    return answer, english, best.language.iso_code_639_1.name.lower(), best.value


def _route(feat: tuple[str | None, float, str, float], below: float, lead: float | None) -> str:
    answer, english, best, value = feat
    if answer is not None:
        return answer
    if best != 'en' and (english < below or (lead is not None and value - english >= lead)):
        return best
    return 'en'


def _split(seed: int) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    cases: dict[str, Any] = json.loads(CASES.read_text('utf-8'))
    pools = {
        'en': sorted(
            {w for g in cases['english_group'].values() for w in g if len(w.split()) <= 2}
        ),
        **{c: sorted(set(cases['short_words'][c])) for c in LATIN},
    }
    tune: dict[str, list[str]] = {}
    held: dict[str, list[str]] = {}
    rng = random.Random(seed)
    for code, words in pools.items():
        shuffled = words[:]
        rng.shuffle(shuffled)
        half = len(shuffled) // 2
        tune[code], held[code] = shuffled[:half], shuffled[half:]
    return tune, held


def _table(
    name: str,
    half: dict[str, list[str]],
    feats: dict[str, Any],
    below: float | None,
    lead: float | None,
) -> str:
    cells = []
    for code, words in half.items():
        sent = sum(_route_or_old(feats[w], below, lead) != 'en' for w in words)
        cells.append(f'{code} {sent}/{len(words)}')
    return f'| {name} | ' + ' | '.join(cells) + ' |'


def _route_or_old(feat: Any, below: float | None, lead: float | None) -> str:
    return (feat[0] or 'en') if below is None else _route(feat, below, lead)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--margin', type=float, default=0.03)
    args = parser.parse_args()
    seed, margin = args.seed, args.margin
    tune, held = _split(seed)
    feats = {w: _features(w) for half in (tune, held) for ws in half.values() for w in ws}
    best: tuple[int, float, float | None] | None = None
    for below in BELOW:
        for lead in LEAD:
            if any(
                _route(feats[w], below + margin, None if lead is None else lead - margin) != 'en'
                for w in tune['en']
            ):
                continue
            sent = sum(_route(feats[w], below, lead) != 'en' for c in LATIN for w in tune[c])
            if (
                best is None
                or sent > best[0]
                or (sent == best[0] and (below, lead is not None) < (best[1], best[2] is not None))
            ):
                best = (sent, below, lead)
    assert best is not None
    _, below, lead = best
    print(
        f'seed {seed}, margin {margin}; tune picks FOREIGN_ENGLISH_BELOW={below}, FOREIGN_LEAD={lead}'
    )
    print(f'shipped: FOREIGN_ENGLISH_BELOW={ql.FOREIGN_ENGLISH_BELOW}, no lead term')
    for label, half in (('tune', tune), ('held-out', held)):
        print(f'\n{label} half (words sent to the translator)')
        print('| rule | ' + ' | '.join(half) + ' |')
        print('|---|' + '---|' * len(half))
        print(_table('distance 0.5 only (before)', half, feats, None, 0))
        print(_table(f'picked {below} / {lead}', half, feats, below, lead))
        print(
            _table(
                f'shipped {ql.FOREIGN_ENGLISH_BELOW}', half, feats, ql.FOREIGN_ENGLISH_BELOW, None
            )
        )
    nearest = min(
        (feats[w][1], w)
        for w in feats
        if w in set(tune['en']) | set(held['en']) and feats[w][2] != 'en'
    )
    print(
        f'\nEnglish word with the least English probability among those the best language of which is foreign: {nearest}'
    )


if __name__ == '__main__':
    main()
