"""What the routes that read the record must serve, so the sweep cannot pass on a broken seed.

``OWN_SERVES`` says, per route, what the bound project's own seeded rows (``_record_world``) look
like in the answer; ``FOREIGN_REFUSED`` says what the same route answers to a well-formed id of a
row that exists in another project (a not-found, never the row).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from curation.cross_project_leak._constants import RECORD_ITEMS, crop_wire_id, image_id
from curation.cross_project_leak._record_world import ITEM_STATES


if TYPE_CHECKING:
    from collections.abc import Callable

    import httpx

    Check = Callable[[httpx.Response, str], bool]
    Refusal = Callable[[httpx.Response], bool]

VALIDATED_ITEMS = sum(validated for *_, validated in ITEM_STATES.values())


def _json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def _says(*needles: Callable[[str], str]) -> Check:
    """200 with every id ``needles`` name for the slug somewhere in the body."""
    return lambda response, slug: (
        response.status_code == 200 and all(needle(slug) in response.text for needle in needles)
    )


def _picture(response: httpx.Response, _slug: str) -> bool:
    return response.status_code == 200 and response.headers.get('content-type') == 'image/jpeg'


def _field(name: str, ok: Callable[[Any], bool]) -> Check:
    def check(response: httpx.Response, _slug: str) -> bool:
        body = _json(response)
        return response.status_code == 200 and isinstance(body, dict) and ok(body.get(name))

    return check


def _first_item(slug: str) -> str:
    return crop_wire_id(slug, RECORD_ITEMS[0])


def _first_image(slug: str) -> str:
    return image_id(slug, 1)


OWN_SERVES: dict[tuple[str, str], Check] = {
    ('GET', '/crops'): _says(_first_item),
    ('GET', '/crops/locate'): _field('in_view', lambda v: v is True),
    ('GET', '/crops/{crop_id}'): _says(_first_item),
    ('GET', '/crops/{crop_id}/preview'): _picture,
    ('GET', '/crops/{crop_id}/preview_box'): _field('box', lambda v: bool(v)),
    ('GET', '/crops/{crop_id}/thumbnail'): _picture,
    ('GET', '/crops/{crop_id}/region_thumbnail'): _picture,
    ('GET', '/images'): _says(_first_image),
    ('GET', '/images/locate'): _field('in_view', lambda v: v is True),
    ('GET', '/images/{image_id}'): _says(_first_image),
    ('GET', '/images/{image_id}/file'): _picture,
    ('GET', '/images/{image_id}/thumbnail'): _picture,
    ('GET', '/map'): lambda r, _s: (
        r.status_code == 200 and (_json(r) or {}).get('available') is True
    ),
    ('GET', '/map/cells'): _field('features', lambda v: bool(v)),
    # both projects hold as many validated items of the same class id: a cohort that read the other
    # project's too would hold out twice as many
    ('GET', '/test_holdout/freeze/preview'): _field('n_frozen', lambda v: v == VALIDATED_ITEMS),
    ('GET', '/table'): _field('total', lambda v: isinstance(v, int) and v >= 1),
}


def _not_found(response: httpx.Response) -> bool:
    return response.status_code == 404


def _locate_misses(response: httpx.Response) -> bool:
    body = _json(response)
    return response.status_code == 200 and isinstance(body, dict) and body.get('in_view') is False


FOREIGN_REFUSED: dict[tuple[str, str], Refusal] = {
    ('GET', '/crops/{crop_id}'): _not_found,
    ('GET', '/crops/{crop_id}/preview'): _not_found,
    ('GET', '/crops/{crop_id}/preview_box'): _not_found,
    ('GET', '/crops/{crop_id}/thumbnail'): _not_found,
    ('GET', '/crops/{crop_id}/region_thumbnail'): _not_found,
    ('GET', '/crops/locate'): _locate_misses,
    ('GET', '/images/{image_id}'): _not_found,
    ('GET', '/images/{image_id}/file'): _not_found,
    ('GET', '/images/{image_id}/thumbnail'): _not_found,
    ('GET', '/images/locate'): _locate_misses,
}
