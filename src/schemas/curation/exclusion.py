"""Why an item is excluded: the vocabulary of `POST /crops/batch_exclude` and `GET /exclude_reasons`."""

from __future__ import annotations

from pydantic import BaseModel, Field

# Runtime import: pydantic resolves the Literal annotation from module globals.
from src.domain.exclude_reasons import ExcludeReason


EXCLUDE_REASON_LABELS: dict[ExcludeReason, str] = {
    'ignore': 'Ignore (generic)',
    'blurry': 'Blurry',
    'unidentifiable': 'Unidentifiable',
    'not_the_subject': 'Not the subject',
    'partial_crop': 'Partial crop',
    'not_an_object': 'Not an object (delete the box)',
    'left_out_of_training': 'Left out of the training set',
}

EXCLUDE_REASON_CONFIRMS: dict[ExcludeReason, str] = {
    'left_out_of_training': 'It leaves the training set. You can put it back.',
}


class ExcludeReasonEntry(BaseModel):
    id: ExcludeReason
    label: str
    confirm: str | None = Field(
        default=None,
        description='A sentence to show before the reason is applied; null when none is needed.',
    )


class ExcludeReasonList(BaseModel):
    reasons: list[ExcludeReasonEntry]


def exclude_reason_list() -> ExcludeReasonList:
    return ExcludeReasonList(
        reasons=[
            ExcludeReasonEntry(id=r, label=label, confirm=EXCLUDE_REASON_CONFIRMS.get(r))
            for r, label in EXCLUDE_REASON_LABELS.items()
        ]
    )
