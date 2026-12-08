"""The words of the learned ranking's states, served as ``RankingStatus.state_label`` so no screen keeps its own list.

``tests/domain/test_ranking_words.py`` pins the table to the states the wire declares, so a state added to the wire
fails there until it has a word.
"""

from __future__ import annotations

from typing import Final


RANKING_STATE_LABELS: Final = {
    'not_enough': 'Not enough yet',
    'no_gain': 'No gain',
    'offered': 'Ready',
    'on': 'On',
    'off': 'Off',
}
"""The word of each state of ``GET {L}/memories_ranking``, by state code."""
