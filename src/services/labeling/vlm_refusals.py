"""What a refused chat call costs the other calls of its batch: nothing.

A call of several pictures refused with a status that may be about a picture
(``PICTURE_REJECTION_STATUSES``) is not raised: each picture is sent alone once. A refusal of the
endpoint is not raised while calls beside it run, or their paid answers would be lost: its pictures
read as not sent, and it is raised only when the batch got no answer at all. A refusal is held
against a picture only while the endpoint answers a probe.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.services.labeling.vlm_models import (
    VlmAttributesPrediction,
    VlmClassPrediction,
    VlmRequestRejectedError,
)


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from src.services.labeling.vlm_models import ItemCrop, VlmCombinedReply


def refused_class(img_id: str) -> VlmClassPrediction:
    return VlmClassPrediction(img_id=img_id, class_name='', confidence='low', failure='refused')


def refused_attributes(img_id: str) -> VlmAttributesPrediction:
    return VlmAttributesPrediction(img_id=img_id, failure='refused')


async def _pictures_are_to_blame(
    *,
    answered: bool,
    sent: int,
    pictures: Sequence[VlmRequestRejectedError],
    endpoint: Sequence[VlmRequestRejectedError],
    endpoint_answers: Callable[[], Awaitable[bool]],
) -> bool:
    """Whether the picture refusals of a batch of ``sent`` crops count against those pictures; if
    not, their crops read as not sent. Raises the refusal when the batch got no answer and nothing
    shows that the pictures were the reason."""
    if not answered and endpoint:
        raise endpoint[0]
    if not pictures:
        return False
    if not answered:
        if len(pictures) < sent:  # the rest never completed: this proves nothing either way
            return False
        if sent > 1:  # every one of several refused: the configuration
            raise pictures[0]
    if not endpoint and await endpoint_answers():
        return True
    if not answered:
        raise pictures[0]
    return False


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
        """The batch's predictions, or its refusal raised (:func:`_pictures_are_to_blame`)."""
        blame = await _pictures_are_to_blame(
            answered=any(p.failure not in ('refused', 'request_failed') for p in preds),
            sent=len(preds),
            pictures=self._picture_refusals,
            endpoint=self._endpoint_refusals,
            endpoint_answers=endpoint_answers,
        )
        if blame:
            return preds
        return [self._not_sent(p.img_id) if p.failure == 'refused' else p for p in preds]

    def _not_sent(self, img_id: str) -> P:
        return self._refused(img_id).model_copy(update={'failure': 'request_failed'})


@dataclass
class CombinedRefusals:
    """The refusals of one batched combined call, whose replies are keyed by crop id: a crop with
    a ``None`` reply was answered without a verdict, a crop left out was not sent."""

    pictures: dict[str, VlmRequestRejectedError] = field(default_factory=dict)
    endpoint: list[VlmRequestRejectedError] = field(default_factory=list)

    async def settle(
        self,
        replies: dict[str, VlmCombinedReply | None],
        sent: int,
        endpoint_answers: Callable[[], Awaitable[bool]],
    ) -> dict[str, VlmCombinedReply | None]:
        """The batch's replies, or its refusal raised (:func:`_pictures_are_to_blame`)."""
        blame = await _pictures_are_to_blame(
            answered=any(crop_id not in self.pictures for crop_id in replies),
            sent=sent,
            pictures=list(self.pictures.values()),
            endpoint=self.endpoint,
            endpoint_answers=endpoint_answers,
        )
        if blame:
            return replies
        return {c: r for c, r in replies.items() if c not in self.pictures}
