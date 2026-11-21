/**
 * The library's organise routes (`{prefix}/library/...`): the summary and the timeline (month
 * counts first, then one month's photos). Wire models are the generated
 * `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  LibraryFilter,
  LibrarySummary,
  TimelineBuckets,
  TimelinePhotos,
} from '$contracts/ts/libraryWire';

/** One page of a month is at most this many photos (`TimelinePhotosQuery.limit`). */
export const TIMELINE_PAGE_LIMIT = 500;

/** `GET {L}`: totals the sidebar shows. */
export function getLibrarySummary(signal?: AbortSignal): Promise<LibrarySummary> {
  return apiFetch<LibrarySummary>(`${scoped()}/library`, {}, signal);
}

/** `GET {L}/timeline/buckets`: every month of the filtered library with its photo count. */
export function getTimelineBuckets(
  query: LibraryFilter & { granularity: 'month' },
  signal?: AbortSignal,
): Promise<TimelineBuckets> {
  return apiFetch<TimelineBuckets>(
    `${scoped()}/library/timeline/buckets${qs({ ...query })}`,
    {},
    signal,
  );
}

/** `GET {L}/timeline/photos`: one page of one month, in the served order. */
export function getTimelinePhotos(
  query: LibraryFilter & { bucket: string; cursor: string | null; limit: number },
  signal?: AbortSignal,
): Promise<TimelinePhotos> {
  return apiFetch<TimelinePhotos>(
    `${scoped()}/library/timeline/photos${qs({ ...query })}`,
    {},
    signal,
  );
}
