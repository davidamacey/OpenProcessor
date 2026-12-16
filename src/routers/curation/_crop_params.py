"""The query parameters of ``GET /crops`` and ``GET /crops/locate`` beyond the shared item filter.

Declared once: the list and the locate route take the same filter and sort, so a located index is
the index in the list the same request would serve.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import Depends, HTTPException, Query

from src.config.project_context import current_project_id
from src.db.queries.item_filter import refuse_pending
from src.domain.region_text import TextMatch
from src.routers.curation._api_error import plate_text_off_error
from src.routers.curation._review_params import UnsetIfEmpty
from src.services.curation.crop_listing import merge_crop_filter
from src.services.curation.diverse_limits import DIVERSE_BROWSE_MAX_K
from src.services.curation.plate_text_mode import PlateTextOffError, require_search_allowed
from src.services.curation.region_text_search import same_text_key


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.item_filter import ItemFilter


@dataclass(frozen=True)
class CropBrowse:
    """What a crops request asks for besides the item filter, the cursor and the limit."""

    sort: str | None = None
    label_source: str | None = None
    class_source: str | None = None
    label_validated: bool | None = None
    dataset_split: str | None = None
    on_negative_frame: bool | None = None
    proposed_by_import: bool | None = None
    has_pose: bool | None = None
    source: str | None = None
    open_vocab_set: str | None = None
    source_prompt: str | None = None
    needs_new_class: bool | None = None
    review_dismissed: bool | None = None
    include_test: bool = False
    include_excluded: bool = False
    min_blur_ratio: float | None = None
    classifier_conf_lt: float | None = None
    item_text: str | None = None
    region_text: str | None = None
    region_text_match: TextMatch = 'exact'
    same_text_as: str | None = None
    order: str = 'default'
    k: int | None = None


def crop_browse(
    sort: Annotated[
        str | None,
        Query(
            description=(
                "'<field>[:asc|desc]', default 'updated_at:desc'. The response's `sort_options` "
                'lists every id with its label. Ignored by order=outliers|diverse.'
            )
        ),
    ] = None,
    label_source: str | None = None,
    class_source: str | None = None,
    label_validated: bool | None = None,
    dataset_split: Annotated[
        str | None,
        UnsetIfEmpty,
        Query(description='The split a dataset import filed the frame under.'),
    ] = None,
    on_negative_frame: Annotated[
        bool | None,
        UnsetIfEmpty,
        Query(description='true = machine items on an imported reviewed-negative frame.'),
    ] = None,
    proposed_by_import: Annotated[
        bool | None,
        Query(description='true = items an import created from the detector; false = the rest.'),
    ] = None,
    has_pose: Annotated[
        bool | None,
        Query(
            description='true = items with key points (the pose model found or joined them); false = the rest.'
        ),
    ] = None,
    source: Annotated[str | None, Query(description='Ingest source tag (wire `source`).')] = None,
    open_vocab_set: Annotated[
        str | None, Query(description='Items the full-image pass wrote for this prompt set.')
    ] = None,
    source_prompt: Annotated[
        str | None, Query(description='Items the full-image pass found with this exact prompt.')
    ] = None,
    needs_new_class: bool | None = None,
    review_dismissed: Annotated[
        bool | None, Query(description='true = only items hidden from review.')
    ] = None,
    include_test: bool = False,
    include_excluded: bool = False,
    min_blur_ratio: Annotated[float | None, Query(ge=0.0)] = None,
    classifier_conf_lt: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
    item_text: Annotated[
        str | None,
        Query(
            max_length=200,
            description=(
                'Text read on the item crop: every word must be a case-insensitive '
                'prefix of a stored item text token.'
            ),
        ),
    ] = None,
    region_text: Annotated[
        str | None,
        Query(
            max_length=200,
            description=(
                'Text on a box: the item has a box whose folded text matches this '
                '(letters and digits only, confusables folded), as `region_text_match` says. '
                'Refused (400 `plate_text_off`) while the mode of plate text is off.'
            ),
        ),
    ] = None,
    region_text_match: Annotated[
        TextMatch,
        Query(description='How `region_text` matches: `exact`, `fuzzy` (one edit) or `fragment`.'),
    ] = 'exact',
    same_text_as: Annotated[
        str | None,
        Query(
            description=(
                "`<item_id>:<box_id>`: items with a box whose folded text equals that box's. "
                'Exclusive with `region_text`. Refused (400 `plate_text_off`) while the mode of '
                'plate text is off.'
            ),
        ),
    ] = None,
    order: Annotated[
        str,
        Query(
            description=(
                "'outliers' ranks a cluster's members farthest-from-centroid first; "
                "'core_first' best-scored-first by the partition's cluster_score "
                '(both need cluster_uid). '
                "'diverse' ranks the matched pool by k-center-greedy coverage "
                '(gated on the select_diverse feature of the project; behaves like an unrecognized '
                'order value while it is off).'
            )
        ),
    ] = 'default',
    k: Annotated[
        int | None,
        Query(
            ge=1,
            le=DIVERSE_BROWSE_MAX_K,
            description='order=diverse only: rank just the first k picks.',
        ),
    ] = None,
) -> CropBrowse:
    return CropBrowse(
        sort=sort,
        label_source=label_source,
        class_source=class_source,
        label_validated=label_validated,
        dataset_split=dataset_split,
        on_negative_frame=on_negative_frame,
        proposed_by_import=proposed_by_import,
        has_pose=has_pose,
        source=source,
        open_vocab_set=open_vocab_set,
        source_prompt=source_prompt,
        needs_new_class=needs_new_class,
        review_dismissed=review_dismissed,
        include_test=include_test,
        include_excluded=include_excluded,
        min_blur_ratio=min_blur_ratio,
        classifier_conf_lt=classifier_conf_lt,
        item_text=item_text,
        region_text=region_text,
        region_text_match=region_text_match,
        same_text_as=same_text_as,
        order=order,
        k=k,
    )


CropBrowseQuery = Annotated[CropBrowse, Depends(crop_browse)]


def _route_params(p: CropBrowse, region_text: str | None, region_text_match: str) -> dict[str, Any]:
    return {
        'label_source': p.label_source,
        'class_source': p.class_source,
        'label_validated': p.label_validated,
        'dataset_split': p.dataset_split,
        'on_negative_frame': p.on_negative_frame,
        'proposed_by_import': p.proposed_by_import,
        'has_pose': p.has_pose,
        'source': p.source,
        'needs_new_class': p.needs_new_class,
        'review_dismissed': p.review_dismissed,
        'min_blur_ratio': p.min_blur_ratio,
        'classifier_conf_lt': p.classifier_conf_lt,
        'item_text': p.item_text,
        'region_text': region_text,
        'region_text_match': region_text_match,
        'open_vocab_set': p.open_vocab_set,
        'source_prompt': p.source_prompt,
    }


def _refuse_both_text_filters(p: CropBrowse) -> None:
    if p.same_text_as is not None and p.region_text is not None:
        raise HTTPException(status_code=400, detail='same_text_as and region_text are exclusive')


async def resolved_crop_filter(
    session: AsyncSession, item_filter: ItemFilter, p: CropBrowse
) -> ItemFilter:
    """:func:`crop_filter` of a request whose ``same_text_as`` is first read as an exact
    ``region_text`` (the folded text of the box it names, read server-side so a client never sees
    the key).

    Raises:
        HTTPException: 400 for a malformed ref or filter value, or ``plate_text_off`` for a text
            search while the mode of plate text is off; 404 when the item or box is missing
            or the box has no text.
    """
    _refuse_both_text_filters(p)
    if p.same_text_as or p.region_text or item_filter.region_text:
        try:
            await require_search_allowed(session, current_project_id())
        except PlateTextOffError as exc:
            raise plate_text_off_error(exc) from exc
    if p.same_text_as is not None:
        try:
            key = await same_text_key(session, current_project_id(), p.same_text_as)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        p = replace(p, same_text_as=None, region_text=key, region_text_match='exact')
    return crop_filter(item_filter, p)


def crop_filter(item_filter: ItemFilter, p: CropBrowse) -> ItemFilter:
    """The filter a crops request means, for a read of the record (``same_text_as`` already read
    into ``region_text``, see :func:`resolved_crop_filter`).

    Raises:
        HTTPException: 400 for a malformed filter value.
    """
    _refuse_both_text_filters(p)
    try:
        merged = merge_crop_filter(
            item_filter.model_dump(exclude_defaults=True),
            _route_params(p, p.region_text, p.region_text_match),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    refuse_pending(merged)
    return merged
