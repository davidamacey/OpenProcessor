"""A text rule needs words it can match (audit I1).

The words go through ``websearch_to_tsquery('op_simple', ...)`` over the whole search copy. A query
with no word left matches nothing and a query of negations alone (``-invoice``) covers nearly every
photo, so a rule of either kind is refused when it is made (422 ``text_rule_invalid``).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.domain.text_query import EMPTY, NEGATION_ONLY, text_query_fault
from src.schemas.curation.library_curate import ExclusionPreviewRequest, ExclusionRuleCreate
from src.services.library import exclusions
from tests._fake_args import fake_session


PROJECT = uuid.UUID(int=7)


@pytest.mark.parametrize(
    ('query', 'fault'),
    [
        ('invoice', None),
        ('invoice receipt', None),
        ('"credit card"', None),
        ('invoice -draft', None),
        ('draft or invoice', None),
        ('-draft or invoice', None),
        ('foo-bar', None),
        ('   ', EMPTY),
        ('!!! ...', EMPTY),
        ('- -', EMPTY),
        ('or', EMPTY),
        ('-draft', NEGATION_ONLY),
        ('-draft -"credit card"', NEGATION_ONLY),
        ('-draft or -copy', NEGATION_ONLY),
    ],
)
def test_the_query_fault_follows_the_websearch_syntax(query: str, fault: str | None) -> None:
    assert text_query_fault(query) == fault


def _text(query: str) -> dict[str, Any]:
    return {'subject_kind': 'text', 'subject': {'text': query}, 'level': 'hide'}


@pytest.mark.parametrize('query', ['...', '-draft'])
def test_a_text_rule_without_a_matchable_word_is_refused_at_create_and_preview(
    query: str,
) -> None:
    for model in (ExclusionRuleCreate, ExclusionPreviewRequest):
        request: Any = model.model_validate(_text(query))
        with pytest.raises(RequestRejectedError) as raised:
            asyncio.run(exclusions._stored_subject(fake_session(), PROJECT, request))
        assert (raised.value.status_code, raised.value.detail['error']) == (
            422,
            'text_rule_invalid',
        )


def test_a_text_rule_with_words_is_stored_as_typed() -> None:
    request: Any = ExclusionRuleCreate.model_validate(_text('invoice -draft'))
    stored = asyncio.run(exclusions._stored_subject(fake_session(), PROJECT, request))
    assert stored == {'text': 'invoice -draft'}
