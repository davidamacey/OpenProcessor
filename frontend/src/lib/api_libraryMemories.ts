/**
 * The library's create routes for memories (`{prefix}/library/...`): the memories and today's
 * featured photos, one memory with its slideshow timeline, the music library, and the renders.
 * Wire models are the generated `contracts/ts/libraryWire.ts`. The picture, audio and video
 * bytes are never fetched here: a page requests the served `url`.
 */
import { apiFetch, qs, resolveApiUrl, scoped } from '$lib/api';
import { ApiError, structuredErrorCode } from '$lib/api_errors';
import type {
  MemoryFromPromptRequest,
  Featured,
  JobRefWire,
  Memories,
  MemoriesBuildRequest,
  Memory,
  MemoryCandidates,
  MemoryPatch,
  MemoryTimeline,
  MemoryTimelineWrite,
  MusicSuggested,
  MusicTrack,
  MusicTrackUpload,
  MusicTracks,
  MemoryRenders,
  Render,
  RenderRequest,
  RenderStarted,
} from '$contracts/ts/libraryWire';

const JSON_HEADERS = { 'content-type': 'application/json' };

const id = encodeURIComponent;

/** What `GET {L}/memories` is narrowed by: the state, the kind and the stage (`draft` lists
 *  the memories that are still collecting; left out is the ready ones). */
export interface MemoriesFilter {
  state: string | null;
  kind: string | null;
  stage: string | null;
}

/** One page of memories is at most this many (`MemoriesQuery.limit`). */
export const MEMORIES_LIMIT = 50;

/** `GET {L}/memories`: the list route also marks what it returns as seen, unless `mark_seen` is
 *  `false` (a chooser that only lists memories sends it, so nothing it shows loses its "new" mark).
 *  `q` keeps the memories whose title has a word beginning with each typed word. */
export function listMemories(
  query: MemoriesFilter & { cursor: string | null; mark_seen?: false; q?: string },
  signal?: AbortSignal,
): Promise<Memories> {
  return apiFetch<Memories>(
    `${scoped()}/library/memories${qs({ ...query, q: query.q || null, limit: MEMORIES_LIMIT })}`,
    {},
    signal,
  );
}

/** `POST {L}/memories/build`: queues the memories build for `kinds` (all kinds when `null`); follow the
 *  returned job. 409 `memories_disabled` while the library's memories are off, 409 `job_busy` while a
 *  build runs. */
export function buildMemories(kinds: string[] | null): Promise<JobRefWire> {
  const body: MemoriesBuildRequest = { kinds };
  return apiFetch<JobRefWire>(`${scoped()}/library/memories/build`, {
    method: 'POST',
    headers: JSON_HEADERS,
    body: JSON.stringify(body),
  });
}

/** `POST {L}/memories/from_prompt`: queues a memory made from a few words; the answer is the
 *  job to follow. */
export function memoryFromWords(body: MemoryFromPromptRequest): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(`${scoped()}/library/memories/from_prompt`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });
}

/** `GET {L}/memories/{memory_id}` */
export function getMemory(memoryId: string, signal?: AbortSignal): Promise<Memory> {
  return apiFetch<Memory>(`${scoped()}/library/memories/${id(memoryId)}`, {}, signal);
}

/** `PATCH {L}/memories/{memory_id}`: 409 when `expected_revision` is behind. */
export function patchMemory(memoryId: string, body: MemoryPatch): Promise<Memory> {
  return apiFetch<Memory>(`${scoped()}/library/memories/${id(memoryId)}`, {
    method: 'PATCH',
    headers: JSON_HEADERS,
    body: JSON.stringify(body),
  });
}

/** `POST {L}/memories/{memory_id}/title_draft/use`: applies the offered draft as the title; 404
 *  without an offered draft, 409 `title_facts_changed` or `revision_conflict` (the served
 *  sentence says which). */
export function useTitleDraft(memoryId: string): Promise<Memory> {
  return apiFetch<Memory>(
    `${scoped()}/library/memories/${id(memoryId)}/title_draft/use`,
    {
      method: 'POST',
    },
  );
}

/** `POST {L}/memories/{memory_id}/title_draft/dismiss`: 404 without an offered draft. */
export function dismissTitleDraft(memoryId: string): Promise<Memory> {
  return apiFetch<Memory>(
    `${scoped()}/library/memories/${id(memoryId)}/title_draft/dismiss`,
    { method: 'POST' },
  );
}

/** `GET {L}/memories/{memory_id}/timeline`: the stored edit, the beat times and a preview url
 *  per photo. */
export function getTimeline(
  memoryId: string,
  signal?: AbortSignal,
): Promise<MemoryTimeline> {
  return apiFetch<MemoryTimeline>(
    `${scoped()}/library/memories/${id(memoryId)}/timeline`,
    {},
    signal,
  );
}

/** `PUT {L}/memories/{memory_id}/timeline`: 409 on a stale revision, 422 on a photo that is no
 *  longer eligible. */
export function putTimeline(
  memoryId: string,
  body: MemoryTimelineWrite,
): Promise<MemoryTimeline> {
  return apiFetch<MemoryTimeline>(
    `${scoped()}/library/memories/${id(memoryId)}/timeline`,
    {
      method: 'PUT',
      headers: JSON_HEADERS,
      body: JSON.stringify(body),
    },
  );
}

/** `GET {L}/featured`: today's photos from earlier years. */
export function getFeatured(signal?: AbortSignal): Promise<Featured> {
  return apiFetch<Featured>(`${scoped()}/library/featured`, {}, signal);
}

/** `GET {L}/music`: every track of the library, the starter set included. */
export function listMusic(signal?: AbortSignal): Promise<MusicTracks> {
  return apiFetch<MusicTracks>(`${scoped()}/library/music`, {}, signal);
}

/** `GET {L}/music/{track_id}/audio`: the url an `<audio>` element plays (the server answers byte
 *  ranges, so it can seek). */
export function musicAudioUrl(trackId: string): string {
  return resolveApiUrl(`${scoped()}/library/music/${id(trackId)}/audio`);
}

/** Whether a track's audio is being served: `ready`, or `fetching` while the route answers 409
 *  `playable_not_ready` (a starter track whose file the server is still downloading). An
 *  `<audio>` element reports neither status nor body, so a failed element asks this one byte. */
export async function musicAudioState(
  trackId: string,
  signal?: AbortSignal,
): Promise<'ready' | 'fetching'> {
  try {
    await apiFetch<string>(
      `${scoped()}/library/music/${id(trackId)}/audio`,
      { headers: { Range: 'bytes=0-0' } },
      signal,
    );
    return 'ready';
  } catch (e) {
    if (
      e instanceof ApiError &&
      e.status === 409 &&
      structuredErrorCode(e.body) === 'playable_not_ready'
    ) {
      return 'fetching';
    }
    throw e;
  }
}

/** `POST {L}/music`: the audio file and the licence fields as one multipart form. */
export function uploadMusic(file: File, fields: MusicTrackUpload): Promise<MusicTrack> {
  const body = new FormData();
  body.set('file', file);
  for (const [name, value] of Object.entries(fields)) {
    if (value !== null) body.set(name, value);
  }
  return apiFetch<MusicTrack>(`${scoped()}/library/music`, { method: 'POST', body });
}

/** `DELETE {L}/music/{track_id}` */
export function deleteMusic(trackId: string): Promise<void> {
  return apiFetch<void>(`${scoped()}/library/music/${id(trackId)}`, { method: 'DELETE' });
}

/** `GET {L}/memories/{memory_id}/music/suggested`: the track the renderer would pick. */
export function getSuggestedMusic(
  memoryId: string,
  signal?: AbortSignal,
): Promise<MusicSuggested> {
  return apiFetch<MusicSuggested>(
    `${scoped()}/library/memories/${id(memoryId)}/music/suggested`,
    {},
    signal,
  );
}

/** `POST {L}/memories/{memory_id}/renders`: queues the video. */
export function startRender(
  memoryId: string,
  body: RenderRequest,
): Promise<RenderStarted> {
  return apiFetch<RenderStarted>(`${scoped()}/library/memories/${id(memoryId)}/renders`, {
    method: 'POST',
    headers: JSON_HEADERS,
    body: JSON.stringify(body),
  });
}

/** `GET {L}/memories/{memory_id}/renders`: the videos made of a memory, newest first. */
export function listMemoryRenders(
  memoryId: string,
  signal?: AbortSignal,
): Promise<MemoryRenders> {
  return apiFetch<MemoryRenders>(
    `${scoped()}/library/memories/${id(memoryId)}/renders`,
    {},
    signal,
  );
}

/** `GET {L}/renders/{render_id}` */
export function getRender(renderId: string, signal?: AbortSignal): Promise<Render> {
  return apiFetch<Render>(`${scoped()}/library/renders/${id(renderId)}`, {}, signal);
}

/** `POST {L}/memories/{memory_id}/ready`: "Finish now" on a memory that is still collecting. */
export function finishMemory(memoryId: string): Promise<Memory> {
  return apiFetch<Memory>(`${scoped()}/library/memories/${id(memoryId)}/ready`, {
    method: 'POST',
  });
}

/** `POST {L}/memories/{memory_id}/refresh`: starts the job that takes the new photos in. */
export function refreshMemory(memoryId: string): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(`${scoped()}/library/memories/${id(memoryId)}/refresh`, {
    method: 'POST',
  });
}

/** `GET {L}/memories/{memory_id}/candidates`: the photos of the memory's days that it does not
 *  hold, paged by the served cursor. */
export function getMemoryCandidates(
  memoryId: string,
  cursor: string | null,
  signal?: AbortSignal,
): Promise<MemoryCandidates> {
  return apiFetch<MemoryCandidates>(
    `${scoped()}/library/memories/${id(memoryId)}/candidates${qs({ cursor })}`,
    {},
    signal,
  );
}

/** `POST {L}/memories/{memory_id}/photos`: put photos into the memory (at most 200). */
export function addMemoryPhotos(memoryId: string, imageIds: string[]): Promise<Memory> {
  return apiFetch<Memory>(`${scoped()}/library/memories/${id(memoryId)}/photos`, {
    method: 'POST',
    headers: JSON_HEADERS,
    body: JSON.stringify({ image_ids: imageIds }),
  });
}

/** `POST {L}/memories/{memory_id}/photos/remove`: take photos out; a rebuild keeps them out. */
export function removeMemoryPhotos(
  memoryId: string,
  imageIds: string[],
): Promise<Memory> {
  return apiFetch<Memory>(`${scoped()}/library/memories/${id(memoryId)}/photos/remove`, {
    method: 'POST',
    headers: JSON_HEADERS,
    body: JSON.stringify({ image_ids: imageIds }),
  });
}
