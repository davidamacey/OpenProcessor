/**
 * The library's organise routes (`{prefix}/library/...`): the summary, the timeline (month
 * counts first, then one month's photos), and the selection writes with their undo. Wire models
 * are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type { Zoom } from '$lib/library/timelineZoom';
import type {
  AnnotationsRequest,
  ByContentResponse,
  LibraryFilter,
  LibraryOpResponse,
  LibraryOperations,
  LibrarySummary,
  MetadataOpResponse,
  OperationDetail,
  OperationsQuery,
  TimelineBuckets,
  TimelineLocate,
  MomentPhotos,
  TimelinePhotosQuery,
  TrashRequest,
} from '$contracts/ts/libraryWire';

/** The served order inside a month (`taken`, or `added` for Recently added). */
export type TimelineOrder = TimelinePhotosQuery['order'];

/** One page of a month is at most this many photos (`TimelinePhotosQuery.limit`). */
export const TIMELINE_PAGE_LIMIT = 500;

/** `GET {L}`: totals the sidebar shows. */
export function getLibrarySummary(signal?: AbortSignal): Promise<LibrarySummary> {
  return apiFetch<LibrarySummary>(`${scoped()}/library`, {}, signal);
}

/** `GET {L}/timeline/buckets`: every month of the filtered library with its photo count. */
export function getTimelineBuckets(
  query: LibraryFilter & { granularity: Zoom },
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
  query: LibraryFilter & {
    bucket: string;
    cursor: string | null;
    limit: number;
    order?: TimelineOrder;
  },
  signal?: AbortSignal,
): Promise<MomentPhotos> {
  return apiFetch<MomentPhotos>(
    `${scoped()}/library/timeline/photos${qs({ ...query })}`,
    {},
    signal,
  );
}

/** `GET {L}/timeline/locate`: the month a photo sits in, in the list `filter` names (404 when
 *  the list leaves it out). */
export function getTimelineLocate(
  query: LibraryFilter & { image_id: string; granularity: Zoom },
  signal?: AbortSignal,
): Promise<TimelineLocate> {
  return apiFetch<TimelineLocate>(
    `${scoped()}/library/timeline/locate${qs({ ...query })}`,
    {},
    signal,
  );
}

/** `POST {L}/photos/annotations`: favourite, pick, archived or hidden for a selection. */
export function postAnnotations(body: AnnotationsRequest): Promise<LibraryOpResponse> {
  return apiFetch<LibraryOpResponse>(`${scoped()}/library/photos/annotations`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

/** `POST {L}/photos/trash`: move a selection to the trash. */
export function postTrash(body: TrashRequest): Promise<LibraryOpResponse> {
  return apiFetch<LibraryOpResponse>(`${scoped()}/library/photos/trash`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

/** `GET {L}/operations`: the library's operations, newest first; `kinds` and `mine` narrow it. */
export function getLibraryOperations(
  query: Pick<OperationsQuery, 'cursor' | 'limit'> &
    Partial<Pick<OperationsQuery, 'kinds' | 'mine'>>,
  signal?: AbortSignal,
): Promise<LibraryOperations> {
  return apiFetch<LibraryOperations>(
    `${scoped()}/library/operations${qs({ ...query })}`,
    {},
    signal,
  );
}

/** `GET {L}/operations/{op_id}`: one operation and a page of the photos it touched. */
export function getLibraryOperation(
  opId: string,
  cursor: string | null,
  limit: number,
  signal?: AbortSignal,
): Promise<OperationDetail> {
  return apiFetch<OperationDetail>(
    `${scoped()}/library/operations/${encodeURIComponent(opId)}${qs({ cursor, limit })}`,
    {},
    signal,
  );
}

/** `POST {L}/operations/{op_id}/undo`: undo one recorded operation, keeping later edits. */
export function undoLibraryOperation(opId: string): Promise<MetadataOpResponse> {
  return apiFetch<MetadataOpResponse>(
    `${scoped()}/library/operations/${encodeURIComponent(opId)}/undo`,
    { method: 'POST' },
  );
}

/** `GET {L}/photos/by_content/{image_id}` on the library project at `prefix` (not the active
 *  project): does this library hold the photo of a workspace project's image. */
export function getByContent(
  prefix: string,
  imageId: string,
  signal?: AbortSignal,
): Promise<ByContentResponse> {
  return apiFetch<ByContentResponse>(
    `${prefix}/library/photos/by_content/${encodeURIComponent(imageId)}`,
    {},
    signal,
    { global: true },
  );
}
