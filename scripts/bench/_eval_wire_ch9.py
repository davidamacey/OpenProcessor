"""Chapter 9 route shapes the evaluation kit reads, in one place (lane EK9).

Routes that exist at the merge base (timeline, search, smart albums, stacks, albums, photo detail, annotations, the
``media`` edits) are named here too, so a row never writes a path of its own. The routes of lanes that were not
merged when the kit was written (folders, saved search, colours, clean-up, health, drawn faces, face regions,
text lines, imports) are marked with the wire model already merged for them. The coordinator re-checks every
marked name against ``contracts/`` at the stage 1 and stage 2 merges; a name that moved is changed here only.
"""

from __future__ import annotations

from itertools import islice
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode

from scripts.bench._eval_api import paged


if TYPE_CHECKING:
    from collections.abc import Iterator

    from scripts.bench._eval_api import Api, Reader

# merged at the base
BUCKETS = '/library/timeline/buckets'
TIMELINE_PHOTOS = '/library/timeline/photos'
SEARCH = '/library/search'
STACKS = '/library/stacks'
STACK = '/library/stacks/{key}'
PHOTO = '/library/photos/{key}'
ALBUMS = '/library/albums'
ALBUM_PHOTOS = '/library/albums/{key}/photos'
ANNOTATIONS = '/library/photos/annotations'
MEDIA_TEXT = '/library/media/text'
MEDIA_LOCATION = '/library/media/location'
NEAR_DUP_RUNS = (
    '/near_duplicates/runs'  # NearDupRunRequest (level, mode) -> NearDupRunStarted (job_id)
)
NEAR_DUP_BODY = {'level': 'image', 'mode': 'full'}
UNDO = '/library/operations/{key}/undo'

# Routes of the chapter 9 lanes not merged at the time of writing (the chapter's route table); each comment names
# the wire model the chapter's first lane wrote for it
FOLDERS = '/library/folders'  # Folders (folders[FolderNode: name, path, count, has_children])
SEARCH_SAVE = '/library/search/save'  # SearchSaveRequest (title, q, filter) -> SmartAlbum
COLOURS = '/library/colours'  # ColourChoices (colours[name, label, swatch]); the chapter does not fix the path
COLOUR_PHOTOS = (
    '/library/colours/{colour}/photos'  # ColourPhotos: one colour's photos, strongest first
)
CLEANUP = (
    '/library/cleanup'  # Cleanup (categories[kind, count, bytes, bytes_freed, bytes_moved, filter])
)
CLEANUP_DUPLICATES = '/library/cleanup/duplicate_files'  # DuplicateFiles (files, total)
CLEANUP_MERGE = (
    '/library/cleanup/merge'  # CleanupMergeRequest (stack_ids, dry_run) -> LibraryOpResponse
)
HEALTH = (
    '/library/health_report'  # HealthReport (findings[HealthFinding: kind, state, path, image_id])
)
HEALTH_RUN = '/library/health_report/run'  # a job reference
TEXT_LINES = '/library/photos/{key}/text'  # PhotoTextLines (lines[seq, text, box, polygon, score])
DRAW_FACE = (
    '/library/photos/{key}/faces'  # PhotoFaceDrawRequest (box, person_id|name) -> PhotoFaceDrawn
)
IMPORT_BATCH = '/library/imports/{kind}/batch'  # ImportBatchRequest (items) -> ImportBatchResult
STACK_REASON_FIELD = (
    'reason'  # the stack answer serves `near_copy` or `edited_copy` (the chapter's schema section)
)
KEEPER_FIELD = 'top_image_id'  # the stack's default pick (Stack, merged)
EDITED_COPY = 'edited_copy'
NEAR_COPY = 'near_copy'
BUCKET_PAGE = 200
MAX_FOLDER_PAGES = 100


def format_path(template: str, **parts: str) -> str:
    return template.format(**parts)


def filtered_ids(api: Reader, filt: dict[str, Any], *, limit: int = BUCKET_PAGE) -> Iterator[str]:
    """Every image id the timeline lists under ``filt``: its buckets in order, each paged to its end.

    The route serves the ``undated`` bucket itself (last, when it holds a photo), so no key is added here.
    """
    for key in [b['key'] for b in api.get(BUCKETS, **filt)['buckets']]:
        for photo in paged(api, TIMELINE_PHOTOS, 'photos', limit=limit, bucket=key, **filt):
            yield photo['image_id']


def list_ids(api: Reader, filt: dict[str, Any]) -> list[str]:
    return list(filtered_ids(api, filt))


def first_filtered(api: Reader, filt: dict[str, Any], count: int) -> list[str]:
    """The first ``count`` ids of the timeline under ``filt`` (reads no more pages than that needs)."""
    return list(islice(filtered_ids(api, filt), count))


def first_ids(api: Reader, path: str, count: int, **params: Any) -> list[str]:
    """The first ``count`` image ids of a ranked list (search, a smart album) in the order served."""
    out: list[str] = []
    for row in _rows(api, path, params):
        out.append(row['image_id'])
        if len(out) == count:
            break
    return out


def _rows(api: Reader, path: str, params: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield from paged(api, path, 'photos', limit=100, **params)


def folder_children(api: Reader, path: str) -> Iterator[dict[str, Any]]:
    """The folders one level below ``path``.

    The query parameter is called ``path`` (the folders lane), the name ``Reader.get`` and ``paged`` take for the route itself,
    so the query goes into the URL.
    """
    cursor: str | None = None
    for _ in range(MAX_FOLDER_PAGES):
        query = urlencode({'path': path, **({'cursor': cursor} if cursor else {})})
        body = api.get(f'{FOLDERS}?{query}')
        yield from body['folders']
        cursor = body.get('next_cursor')
        if not cursor:
            return
    raise SystemExit(f'{FOLDERS} has more than {MAX_FOLDER_PAGES} pages under {path!r}')


def stack_members(api: Reader, group_id: str) -> list[str]:
    return [m['image_id'] for m in api.get(format_path(STACK, key=group_id))['members']]


def stack_reason(stack: dict[str, Any]) -> str:
    """The reason a stack was made (``near_copy`` when the answer serves none: a stack of chapter 5)."""
    return str(stack.get(STACK_REASON_FIELD) or NEAR_COPY)


def photo_detail(api: Reader, image_id: str) -> dict[str, Any]:
    return dict(api.get(format_path(PHOTO, key=image_id)))


def undo(api: Api, op_id: str) -> Any:
    return api.post(format_path(UNDO, key=op_id), {})
