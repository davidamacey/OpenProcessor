"""A validation error of a model that carries text on an object holds none of its input.

pydantic prints ``input_value=`` with the whole input of a failed model, so a payload that no longer
fits its model (a field made required later) put a reading into the text of its ``ValidationError``,
and from there into ``jobs.error_message`` and a logged traceback. ``hide_input_in_errors``
(https://docs.pydantic.dev/latest/api/config/#pydantic.config.ConfigDict.hide_input_in_errors) drops
the input from the error text on every model that holds a reading: the claim payloads, the box
edits of the region routes and the item filter. Synthetic marker only.
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import PAYLOAD_MODELS, PayloadError, parse_payload
from src.domain.item_filter import ItemFilter
from src.routers.curation.regions_boxes_edit import BoxPatchRequest, BoxWriteElement
from src.tasks.runtime.job_error import failure_message


MARK = 'ZZ99QQ8LEAK'


class Unhidden(BaseModel):
    model_config = ConfigDict(extra='forbid')

    text: str
    other: int


def test_the_control_a_model_that_hides_nothing_prints_its_input() -> None:
    with pytest.raises(ValidationError) as error:
        Unhidden.model_validate({'text': MARK})
    assert MARK in str(error.value)


@pytest.mark.parametrize('kind', [ClaimKind.BOX_TEXT_SET, ClaimKind.BOX_CREATED])
def test_a_payload_that_does_not_fit_names_no_input(kind: ClaimKind) -> None:
    with pytest.raises(PayloadError) as error:
        parse_payload(kind, {'text': MARK, 'no_such_field': MARK})
    assert MARK not in str(error.value)
    assert MARK not in failure_message(error.value)
    assert MARK not in str(error.value.__cause__)


def test_every_claim_payload_model_hides_its_input() -> None:
    shown = [kind.value for kind, model in PAYLOAD_MODELS.items() if not _hides(model)]
    assert not shown, shown


@pytest.mark.parametrize(
    ('model', 'data'),
    [
        (BoxWriteElement, {'text': MARK, 'no_such_field': MARK}),
        (BoxPatchRequest, {'text': MARK, 'no_such_field': MARK}),
        (ItemFilter, {'region_text': MARK, 'no_such_field': MARK}),
        (ItemFilter, {'item_text': MARK, 'no_such_field': MARK}),
    ],
)
def test_a_model_of_the_wire_that_carries_a_reading_names_no_input(
    model: type[BaseModel], data: dict[str, object]
) -> None:
    with pytest.raises(ValidationError) as error:
        model.model_validate(data)
    assert MARK not in str(error.value)
    assert MARK not in failure_message(error.value)


def _hides(model: type[BaseModel]) -> bool:
    return bool(model.model_config.get('hide_input_in_errors'))
