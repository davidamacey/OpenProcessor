"""What one picture refused by the provider costs the other pictures of a batch: nothing.

A call of several pictures refused with a status that may be about a picture
(``PICTURE_REJECTION_STATUSES``) is not raised: each picture is sent alone once. A refusal is
held against a picture only beside an answer, or for a lone picture while the endpoint answers
a probe; otherwise it is the configuration and raises.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.services.labeling.vlm_models import (
    VlmAttributesPrediction,
    VlmClassPrediction,
    VlmRequestRejectedError,
)


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from src.services.labeling.vlm_models import ItemCrop


def refused_class(img_id: str) -> VlmClassPrediction:
    return VlmClassPrediction(img_id=img_id, class_name='', confidence='low', failure='refused')


def refused_attributes(img_id: str) -> VlmAttributesPrediction:
    return VlmAttributesPrediction(img_id=img_id, failure='refused')


class PictureSplit[P: (VlmClassPrediction, VlmAttributesPrediction)]:
    """The chat calls of one batch of crops: :meth:`call` each, then :meth:`settle` the lot."""

    def __init__(
        self,
        send: Callable[[list[ItemCrop], bool], Awaitable[list[P]]],
        refused: Callable[[str], P],
    ) -> None:
        self._send: Callable[[list[ItemCrop], bool], Awaitable[list[P]]] = send
        self._refused: Callable[[str], P] = refused
        self._refusals: list[VlmRequestRejectedError] = []

    async def call(self, chunk: list[ItemCrop], on_sheet: bool = False) -> list[P]:
        """The predictions of ``chunk``; a picture refused alone is marked ``'refused'``."""
        try:
            return await self._send(chunk, on_sheet)
        except VlmRequestRejectedError as exc:
            if not exc.may_be_the_picture:
                raise
            if len(chunk) == 1:
                self._refusals.append(exc)
                return [self._refused(chunk[0].img_id)]
        # One after another: they hold the slot of the call they replace.
        return [p for crop in chunk for p in await self.call([crop])]

    async def settle(
        self, preds: list[P], is_of_the_picture: Callable[[int], Awaitable[bool]]
    ) -> list[P]:
        """The batch's predictions, or the refusal raised when nothing shows that it was about
        the pictures. Refusals beside calls that never completed prove nothing either way, so
        the whole batch reads as not sent."""
        if not self._refusals or any(p.failure not in ('refused', 'request_failed') for p in preds):
            return preds
        if len(self._refusals) < len(preds):
            return [p.model_copy(update={'failure': 'request_failed'}) for p in preds]
        if not await is_of_the_picture(len(preds)):
            raise self._refusals[0]
        return preds
