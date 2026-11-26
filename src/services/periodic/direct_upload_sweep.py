"""``op.periodic.direct_upload_sweep``: remove what a direct upload left in ``incoming/`` unfinished.

A browser or the upload tool that never calls the finish route leaves objects under
``incoming/<slug>/<upload id>/`` and open multipart uploads (their parts are kept and billed until
aborted). This tick deletes the objects older than :data:`MAX_AGE` and aborts the multipart uploads
started before that, for every project at once: the prefix is one place in the store's bucket.
It is idempotent (a delete of a missing key and an abort of a gone upload both succeed), so it
takes no lock and two ticks may overlap.

One tick removes at most :data:`MAX_OBJECTS` objects and aborts at most :data:`MAX_UPLOADS` uploads,
and reads at most :data:`MAX_LIST_PAGES` listing pages of each kind, so it ends inside the tick
limit; a larger backlog takes several ticks. The store's own lifecycle rule
(``AbortIncompleteMultipartUpload`` and expiry of ``incoming/``) does the same without this tick;
this covers a server that has none.

boto3 documentation used: ``list_objects_v2`` (paginator), ``delete_objects``,
``list_multipart_uploads``, ``abort_multipart_upload``;
https://docs.aws.amazon.com/AmazonS3/latest/userguide/mpu-abort-incomplete-mpu-lifecycle-config.html
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from botocore.exceptions import BotoCoreError, ClientError

from src.clients.storage.s3 import s3_client_for
from src.config.storage import store_is_bucket, store_s3_settings
from src.core.logging import get_logger
from src.domain.storage_keys import INCOMING_ROOT
from src.services.periodic.runner import PeriodicTickError, TickReport


if TYPE_CHECKING:
    from src.config.storage import S3StoreSettings

MAX_AGE = timedelta(days=1)
MAX_OBJECTS = 1000
MAX_UPLOADS = 100
# A listing is in key order, not age order: old entries can sit behind many new ones.
MAX_LIST_PAGES = 100
PREFIX = f'{INCOMING_ROOT}/'

logger = get_logger(__name__)


@dataclass(frozen=True)
class SweepCounts:
    objects: int
    uploads: int


async def tick() -> TickReport:
    """Sweep ``incoming/`` once. Nothing to do while the store is a folder: there is no bucket."""
    if not store_is_bucket():
        return TickReport()
    try:
        counts = await asyncio.to_thread(sweep, store_s3_settings(), datetime.now(UTC))
    except (ClientError, BotoCoreError, OSError) as exc:
        # The type only: a botocore message may carry a key.
        msg = f'direct_upload_sweep: the store failed ({type(exc).__name__})'
        raise PeriodicTickError(msg) from None
    if counts.objects or counts.uploads:
        logger.info('direct_upload_sweep_removed', objects=counts.objects, uploads=counts.uploads)
    return TickReport(done=[INCOMING_ROOT])


def sweep(settings: S3StoreSettings, now: datetime) -> SweepCounts:
    """Delete the ``incoming/`` objects and abort the multipart uploads older than ``MAX_AGE`` at
    ``now``. Raises the store's own errors."""
    client = s3_client_for(settings)
    cutoff = now - MAX_AGE
    keys = _old_objects(client, settings.bucket, cutoff)
    if keys:
        _delete(client, settings.bucket, keys)
    uploads = _old_uploads(client, settings.bucket, cutoff)
    for key, upload_id in uploads:
        client.abort_multipart_upload(Bucket=settings.bucket, Key=key, UploadId=upload_id)
    return SweepCounts(len(keys), len(uploads))


def _old_objects(client: Any, bucket: str, cutoff: datetime) -> list[str]:
    keys: list[str] = []
    pages = client.get_paginator('list_objects_v2').paginate(Bucket=bucket, Prefix=PREFIX)
    for number, page in enumerate(pages, start=1):
        keys.extend(
            item['Key'] for item in page.get('Contents', []) if item['LastModified'] < cutoff
        )
        if len(keys) >= MAX_OBJECTS or number >= MAX_LIST_PAGES:
            break
    return keys[:MAX_OBJECTS]


def _old_uploads(client: Any, bucket: str, cutoff: datetime) -> list[tuple[str, str]]:
    uploads: list[tuple[str, str]] = []
    markers: dict[str, str] = {}
    for _ in range(MAX_LIST_PAGES):
        page = client.list_multipart_uploads(Bucket=bucket, Prefix=PREFIX, **markers)
        uploads.extend(
            (item['Key'], item['UploadId'])
            for item in page.get('Uploads', [])
            if item['Initiated'] < cutoff
        )
        if len(uploads) >= MAX_UPLOADS or not page.get('IsTruncated'):
            break
        markers = {
            'KeyMarker': page['NextKeyMarker'],
            'UploadIdMarker': page['NextUploadIdMarker'],
        }
    return uploads[:MAX_UPLOADS]


def _delete(client: Any, bucket: str, keys: list[str]) -> None:
    """One ``delete_objects`` call (it takes 1,000 keys); a key the store refused to delete raises,
    so the tick fails visibly and the next one retries."""
    result = client.delete_objects(
        Bucket=bucket, Delete={'Objects': [{'Key': key} for key in keys], 'Quiet': True}
    )
    errors = result.get('Errors') or []
    if errors:
        msg = f'{len(errors)} of {len(keys)} incoming objects were not deleted'
        raise OSError(msg)
