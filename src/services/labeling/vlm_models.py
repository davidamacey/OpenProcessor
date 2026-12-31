"""Input/output models and error types of the VLM labeler.

Split out of ``vlm_labeler.py``; the models carry no behaviour beyond validation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.services.labeling.region_overlay import ConfidenceLevel, VlmBoxVerdict


if TYPE_CHECKING:
    from collections.abc import Mapping


ClassReplyFailure = Literal['request_failed', 'unparseable', 'refused']


# ---------------------------------------------------------------------------
# I/O models
# ---------------------------------------------------------------------------


class ItemCrop(BaseModel):
    """A single item crop sent to the VLM for class prediction."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    img_id: str = Field(..., description='Caller-controlled crop identifier (e.g. crop UUID).')
    jpeg_bytes: bytes = Field(
        ...,
        description='JPEG-encoded crop bytes. Caller is responsible for resizing to a sane size '
        '(e.g. ≤ 768 px on the long edge) before calling.',
    )
    detector_class: str = Field(
        '',
        description="The item's stored detector class name, set only when the pack opts in "
        '(``detector_hint_min_confidence_pct``); empty = no hint.',
    )
    detector_confidence: float | None = Field(
        None, description='Detector confidence for ``detector_class``.'
    )


class RegionCrop(BaseModel):
    """A single sub-region crop sent to the VLM for is-it-real verification."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    crop_id: str = Field(..., description='Caller-controlled region-crop identifier.')
    jpeg_bytes: bytes = Field(..., description='JPEG-encoded region crop bytes.')


class CombinedCrop(BaseModel):
    """Input for the batched ``label_combined_batch`` call.

    Carries the item crop JPEG, this item's candidate region boxes
    (always a list -- N=1 is a list of one, empty when no candidate
    exists from an upstream detector), and a per-crop ``classify`` flag
    so a single batch can mix low-confidence crops (need class label)
    and high-confidence crops (caller already trusts the class).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    crop_id: str = Field(..., description='Caller-controlled crop identifier.')
    jpeg_bytes: bytes = Field(..., description='Item crop JPEG bytes.')
    region_bboxes_norm: list[tuple[float, float, float, float]] = Field(
        default_factory=list,
        description=(
            'This item candidate region bboxes in normalized crop coords '
            '[x1, y1, x2, y2] (always a list, possibly empty). When '
            'non-empty, every box is drawn as a numbered overlay on the JPEG '
            'before encoding so the VLM can confirm each one visually.'
        ),
    )
    classify: bool = Field(
        default=True,
        description=(
            'If True, ask the VLM for the item class_id. If False (caller '
            'already has a trusted class), the VLM returns class_id=null and '
            'only fills region fields.'
        ),
    )


class AttributeValue(BaseModel):
    """One pack-declared attribute answer: a normalised value and the VLM's
    confidence in it. A suggestion, never a label."""

    value: str
    confidence: ConfidenceLevel = 'low'


class VlmAttributesPrediction(BaseModel):
    """The ``attributes`` call's answer for one crop. ``failure`` is set as in
    :class:`VlmClassPrediction` when there is no usable entry."""

    img_id: str
    attributes: dict[str, AttributeValue] = Field(default_factory=dict)
    invalid_values: int = Field(
        default=0, description='Values dropped for falling outside a closed vocabulary.'
    )
    failure: ClassReplyFailure | None = None


class VlmClassPrediction(BaseModel):
    """Prediction for a single item crop."""

    img_id: str
    class_name: str = Field(
        ..., description='Predicted class. Empty string on unrecoverable parse error.'
    )
    confidence: ConfidenceLevel = Field(
        ..., description="One of 'high' | 'medium' | 'low'. Defaults to 'low' on parse fallback."
    )
    proposed_class: str = Field(
        default='',
        description=(
            'Non-empty when the VLM rejected every existing class and proposed a new slug. '
            'Used by the curator queue to surface candidates for new-class review.'
        ),
    )
    # Captures the VLM's raw answer even when the parser fails to map it
    # to a registry class, so a curator can grow the registry from it.
    raw_response: str = Field(
        default='',
        description='Raw text the VLM returned for this crop (best-effort), even on parse failure.',
    )
    attributes: dict[str, AttributeValue] = Field(
        default_factory=dict,
        description='Pack-declared attributes the assist call reported (declared keys only).',
    )
    invalid_attribute_values: int = Field(
        default=0, description='Attribute values dropped for falling outside a closed vocabulary.'
    )
    region_visible: bool | None = Field(
        default=None,
        description='Whether the VLM sees a sub-region-of-interest on this crop; None when '
        'not reported.',
    )
    failure: ClassReplyFailure | None = Field(
        default=None,
        description=(
            "Why there is no answer for this crop: 'request_failed' (the call never "
            "completed), 'unparseable' (no usable entry for this crop in the reply) or "
            "'refused' (the provider refused this picture). "
            'None when the reply was parsed -- even if its class is empty.'
        ),
    )


class VlmRegionVerdict(BaseModel):
    """Verdict for a single sub-region crop.

    The ``text`` / ``text_confidence`` fields are populated when the VLM
    reads the region during verify. The same call serves double duty:
    (1) is-this-a-real-region, and (2) what-does-it-say. Combining them
    saves a round-trip per crop.
    """

    crop_id: str
    is_region: bool
    confidence: ConfidenceLevel
    reason: str = Field(default='', description='≤15-word free-text reason from the VLM.')
    text: str | None = Field(
        default=None,
        description='Region text as read by the VLM. None if no region or unreadable.',
    )
    text_confidence: ConfidenceLevel | None = Field(
        default=None,
        description="The VLM's confidence in the text read. None when text is None.",
    )


class VlmCombinedReply(BaseModel):
    """One VLM call returns class + region-verify + region-text.

    Cuts a 3-call worst-case (class fill + region verify + region read)
    to a single round-trip. Crops with a caller-trusted class skip
    class_id and answer just the region fields.

    The earlier flat region-verify
    shape (``region_bbox_correct`` / ``region_text_reply`` /
    ``region_confidence`` as top-level fields) is dropped -- replaced by
    ``region_boxes``, one :class:`~src.services.labeling.region_overlay
    .VlmBoxVerdict` per candidate box offered (aligned by position with
    the request's ``region_bboxes_norm``). ``region_visible``
    stays a separate top-level answer ("is anything region-like visible
    in this photo at all", independent of any specific candidate box).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    img_id: str
    class_id: int | None = Field(
        default=None,
        description='Predicted class id, or -1 if no class matches, or None when skipped.',
    )
    class_confidence: ConfidenceLevel | None = None
    region_visible: bool = False
    region_boxes: list[VlmBoxVerdict] = Field(
        default_factory=list,
        description='One verdict per candidate box offered, aligned by position (box 1..N).',
    )
    attributes: dict[str, AttributeValue] = Field(
        default_factory=dict,
        description="The pack's declared item attributes the reply answered (classify calls).",
    )
    invalid_attribute_values: int = Field(
        default=0, description='Attribute answers dropped for a value outside the vocabulary.'
    )
    class_raw: str = Field(
        default='',
        description=(
            'The class the VLM named when it answered with a label instead of a '
            "catalog index and the label isn't in the catalog; '' otherwise."
        ),
    )


class CombinedParseFailureError(Exception):
    """Raised when ``label_combined`` cannot parse the VLM's response.

    Callers should fall back to the existing separate-call paths
    (``label_item_batch`` + ``verify_region_batch``) for the affected
    crop.
    """


class VlmTransportError(Exception):
    """An upstream VLM call failed (HTTP / transport): no reply at all.

    Distinct from a reply without a verdict (empty, unparseable, null): a
    caller that bounds retries of no-verdict replies must keep retrying
    these -- the VLM may just be down.
    """


PICTURE_REJECTION_STATUSES = frozenset({400, 403, 413, 422})
"""The 4xx a provider may answer because of a picture in the request, though the same status can be
the account's: 403 is a moderation flag on the input, but also a missing permission or a budget
block (https://openrouter.ai/docs/api_reference/errors-and-debugging); 400 is also a self-set spend
limit (https://platform.claude.com/docs/en/api/errors). So such a refusal counts against a picture
only while the endpoint takes the same request with a neutral picture. Every other 4xx (a bad key, no credit, an
unknown model or route) is about the endpoint."""


class VlmRequestRejectedError(Exception):
    """The provider answered a chat call with an HTTP 4xx: the request or the endpoint's
    configuration is wrong (a rejected parameter, a bad key, an unknown model), so retrying or
    calling the endpoint unreachable would both be false. 5xx and timeouts are not this."""

    def __init__(
        self, status: int, upstream_message: str, request_params: Mapping[str, Any] | None = None
    ) -> None:
        super().__init__(f'HTTP {status}: {upstream_message}')
        self.status = status
        self.upstream_message = upstream_message
        #: The refused request without its messages: what a picture probe sends again.
        self.request_params = dict(request_params or {})

    @property
    def may_be_the_picture(self) -> bool:
        return self.status in PICTURE_REJECTION_STATUSES


class CombinedTransportError(CombinedParseFailureError, VlmTransportError):
    """The combined call itself failed (HTTP / transport): no reply at all.

    Subclasses :class:`CombinedParseFailureError` so callers that only fall
    back on any failure keep working unchanged.
    """


class VlmHealth(BaseModel):
    """Health-probe response."""

    reachable: bool
    model: str
    last_error: str | None = None
