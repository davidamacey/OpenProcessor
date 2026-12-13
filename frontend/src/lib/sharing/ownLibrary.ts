/**
 * Reads of the signed-in person's own library for the "add from my library" picker of a shared
 * album. The picker works outside any project page, so the library is named by the served
 * `prefix` of the person's default project instead of the active scope; it reads the same
 * timeline routes the Photos screen does (months newest first, one page of one month a read).
 */
import type { PickCandidate } from '$components/library/PhotoPickDialog.svelte';
import type { TimelineBucket } from '$contracts/ts/libraryWire';
import { getOwnMonths, getOwnPhotos } from '$lib/api_sharingRecipient';

const PAGE = 60;
type Page = { photos: PickCandidate[]; next_cursor: string | null };

/**
 * A reader for `PhotoPickDialog.read`. It keeps its position (which month, which page of it)
 * itself and hands the dialog an opaque cursor, `null` once every month has been read.
 */
export function ownLibraryReader(project: {
  prefix: string;
}): (cursor: string | null, signal: AbortSignal) => Promise<Page> {
  let months: TimelineBucket[] | null = null;
  let month = 0;
  let pageCursor: string | null = null;

  return async (cursor, signal) => {
    if (cursor === null) {
      months = (await getOwnMonths(project, signal)).buckets.filter((b) => b.count > 0);
      month = 0;
      pageCursor = null;
    }
    const bucket = months?.[month];
    if (!bucket) return { photos: [], next_cursor: null };
    const got = await getOwnPhotos(
      project,
      { bucket: bucket.key, cursor: pageCursor, limit: PAGE },
      signal,
    );
    pageCursor = got.next_cursor;
    if (pageCursor === null) month += 1;
    const more = pageCursor !== null || month < (months?.length ?? 0);
    return {
      photos: got.photos.map((p) => ({
        image_id: p.image_id,
        alt: p.alt,
        thumbnail_url: p.thumbnail_url,
        aspect: p.aspect,
        redact: p.redact,
        redact_pending: p.redact_pending,
        mark: null,
      })),
      next_cursor: more ? `${month}:${pageCursor ?? ''}` : null,
    };
  };
}
