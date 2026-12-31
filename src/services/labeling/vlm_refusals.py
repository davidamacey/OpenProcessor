"""What a refused chat call costs the other calls of its batch: nothing.

A call of several pictures refused with a status that may be about a picture
(``PICTURE_REJECTION_STATUSES``) is not raised: each picture is sent alone once. A call that fails
otherwise (a refusal of the endpoint, a timeout, a 5xx, a 429) is not raised while calls beside it
run, or their paid answers would be lost: its pictures read as not sent, and the failure is raised
only when the batch got no answer at all. A refusal is held against its pictures only when the same
request with a neutral picture gets through (one probe per batch), however many pictures it hit.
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
    from collections.abc import Awaitable, Callable, Mapping, Sequence
    from typing import Any

    from src.services.labeling.vlm_models import ItemCrop, VlmCombinedReply

    #: ``VlmLabeler.accepts_a_picture``.
    type PictureProbe = Callable[[Mapping[str, Any]], Awaitable[bool]]


def refused_class(img_id: str) -> VlmClassPrediction:
    return VlmClassPrediction(img_id=img_id, class_name='', confidence='low', failure='refused')


def refused_attributes(img_id: str) -> VlmAttributesPrediction:
    return VlmAttributesPrediction(img_id=img_id, failure='refused')


async def _pictures_are_to_blame(
    *,
    answered: bool,
    pictures: Sequence[VlmRequestRejectedError],
    endpoint: Sequence[VlmRequestRejectedError],
    accepts_a_picture: PictureProbe,
) -> bool:
    """Whether the picture refusals of a batch count against those pictures; if not, their crops
    read as not sent. Raises the refusal when the batch got no answer and it is the endpoint's."""
    if not answered and endpoint:
        raise endpoint[0]
    if not pictures:
        return False
    if not endpoint and await accepts_a_picture(pictures[0].request_params):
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

    async def settle(self, preds: list[P], accepts_a_picture: PictureProbe) -> list[P]:
        """The batch's predictions, or its refusal raised (:func:`_pictures_are_to_blame`)."""
        blame = await _pictures_are_to_blame(
            answered=any(p.failure not in ('refused', 'request_failed') for p in preds),
            pictures=self._picture_refusals,
            endpoint=self._endpoint_refusals,
            accepts_a_picture=accepts_a_picture,
        )
        if blame:
            return preds
        return [self._not_sent(p.img_id) if p.failure == 'refused' else p for p in preds]

    def _not_sent(self, img_id: str) -> P:
        return self._refused(img_id).model_copy(update={'failure': 'request_failed'})


@dataclass
class CombinedFailures:
    """The failed calls of one batched combined call, whose replies are keyed by crop id: a crop
    with a ``None`` reply was answered without a verdict, a crop left out was not sent."""

    pictures: dict[str, VlmRequestRejectedError] = field(default_factory=dict)
    """Crops refused alone with a status that may be about the picture."""
    endpoint: list[VlmRequestRejectedError] = field(default_factory=list)
    transport: list[Exception] = field(default_factory=list)
    """Calls that never got a reply (a timeout, a 5xx, a 429)."""

    async def settle(
        self, replies: dict[str, VlmCombinedReply | None], accepts_a_picture: PictureProbe
    ) -> dict[str, VlmCombinedReply | None]:
        """The batch's replies, or its failure raised when not one crop was answered."""
        answered = any(crop_id not in self.pictures for crop_id in replies)
        if not answered and not self.pictures and not self.endpoint and self.transport:
            raise self.transport[0]
        blame = await _pictures_are_to_blame(
            answered=answered,
            pictures=list(self.pictures.values()),
            endpoint=self.endpoint,
            accepts_a_picture=accepts_a_picture,
        )
        if blame:
            return replies
        return {c: r for c, r in replies.items() if c not in self.pictures}
