"""The reasons a person gives for taking an object out (``POST /crops/batch_exclude``).

The reason is stored with the exclusion and served by ``GET /exclude_reasons``. A ``Literal`` must
spell its strings, so ``tests/domain/test_exclude_reasons_domain.py`` ties it to the constants other
code names (``NOT_AN_OBJECT``) so the two cannot drift.
"""

from __future__ import annotations

from typing import Literal


ExcludeReason = Literal[
    'ignore',
    'blurry',
    'unidentifiable',
    'not_the_subject',
    'partial_crop',
    'not_an_object',
    'left_out_of_training',
]

__all__ = ['ExcludeReason']
