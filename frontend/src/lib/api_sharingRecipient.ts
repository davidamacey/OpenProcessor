/**
 * The recipient's calls that `api_sharing.ts` does not hold: photos from this device into a
 * shared album (`POST /curation/shared/albums/{share_id}/upload`, the curation upload dialect:
 * multipart `images` files and their `image_paths`; the server decides what is accepted and
 * refuses in its own words, which the answer carries per photo) and the reads of the person's own library
 * by its served prefix, for the "add from my library" picker, which runs outside any project
 * page. Wire models are the generated `contracts/ts/libraryWire.ts`.
 */
import type { CurationBatchIngestResponse } from '$contracts/ts/curationWire';
import type { TimelineBuckets, TimelinePhotos } from '$contracts/ts/libraryWire';
import { apiFetch, globalApi, qs } from '$lib/api';
import { projectPrefix } from '$lib/api_projects';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';

const GLOBAL = { global: true } as const;

export interface SharedUploadOutcome {
  accepted: number;
  /** The served reasons of the photos the server refused (a photo without one is left out). */
  refused: string[];
}

/** `POST {R}/albums/{share_id}/upload` */
export async function uploadToSharedAlbum(
  shareId: string,
  files: readonly File[],
  signal?: AbortSignal,
): Promise<SharedUploadOutcome> {
  const body = new FormData();
  for (const file of files) body.append('images', file, file.name);
  body.append('image_paths', JSON.stringify(files.map((f) => f.name)));
  body.append('source', 'upload');
  const answer = await apiFetch<CurationBatchIngestResponse>(
    `${globalApi()}/shared/albums/${encodeURIComponent(shareId)}/upload`,
    { method: 'POST', body },
    signal,
    GLOBAL,
  );
  const failed = answer.results.filter((r) => r.status === 'failed');
  return {
    accepted: answer.results.length - failed.length,
    refused: failed.flatMap((r) => (r.error ? [r.error] : [])),
  };
}

/** `GET {L}/timeline/buckets` of a library named by its served project: every month. */
export function getOwnMonths(
  project: { prefix: string },
  signal?: AbortSignal,
): Promise<TimelineBuckets> {
  return apiFetch<TimelineBuckets>(
    `${projectPrefix(project)}/library/timeline/buckets${qs({ ...NO_FILTER, granularity: 'month' })}`,
    {},
    signal,
    GLOBAL,
  );
}

/** `GET {L}/timeline/photos` of that library: one page of one month. */
export function getOwnPhotos(
  project: { prefix: string },
  query: { bucket: string; cursor: string | null; limit: number },
  signal?: AbortSignal,
): Promise<TimelinePhotos> {
  return apiFetch<TimelinePhotos>(
    `${projectPrefix(project)}/library/timeline/photos${qs({ ...NO_FILTER, ...query })}`,
    {},
    signal,
    GLOBAL,
  );
}
