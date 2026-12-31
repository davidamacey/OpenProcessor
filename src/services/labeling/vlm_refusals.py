"""What a refused chat call costs the other calls of its batch: nothing.

A call of several pictures refused with a status that may be about a picture
(``PICTURE_REJECTION_STATUSES``) is not raised: each picture is sent alone once. A refusal of the
endpoint is not raised while calls beside it run, or their paid answers would be lost: its pictures
read as not sent, and it is raised only when the batch got no answer at all. A refusal is held
against a picture only while the endpoint answers a probe.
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
        self._picture_refusals: list[VlmRequestRejectedError] = []
        self._endpoint_refusals: list[VlmRequestRejectedError] = []

    async def call(self, chunk: list[ItemCrop], on_sheet: bool = False) -> list[P]:
        """The predictions of ``chunk``; a picture refused alone is marked ``'refused'``."""
        try:
            return await self._send(chunk, on_sheet)
        except VlmRequestRejectedError as exc:
            if not exc.may_be_the_picture:
                self._endpoint_refusals.append(exc)
                return [self._not_sent(crop.img_id) for crop in chunk]
            if len(chunk) == 1:
                self._picture_refusals.append(exc)
                return [self._refused(chunk[0].img_id)]
        # One after another: they hold the slot of the call they replace.
        return [p for crop in chunk for p in await self.call([crop])]

    async def settle(
        self, preds: list[P], endpoint_answers: Callable[[], Awaitable[bool]]
    ) -> list[P]:
        """The batch's predictions, or the refusal raised when the batch got no answer and nothing
        shows that the pictures were the reason. Picture refusals beside calls that never completed
        prove nothing either way, so such a batch reads as not sent."""
        answered = any(p.failure not in ('refused', 'request_failed') for p in preds)
        if not answered:
            if self._endpoint_refusals:
                raise self._endpoint_refusals[0]
            if not self._picture_refusals:
                return preds
            if len(self._picture_refusals) < len(preds):
                return [self._not_sent(p.img_id) for p in preds]
            if len(preds) > 1:  # every one of several refused: the configuration
                raise self._picture_refusals[0]
        if not self._picture_refusals:
            return preds
        if not self._endpoint_refusals and await endpoint_answers():
            return preds
        if not answered:
            raise self._picture_refusals[0]
        return [self._not_sent(p.img_id) if p.failure == 'refused' else p for p in preds]

    def _not_sent(self, img_id: str) -> P:
        return self._refused(img_id).model_copy(update={'failure': 'request_failed'})
