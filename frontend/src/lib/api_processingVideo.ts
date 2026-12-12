/**
 * Video processing wrappers (`{prefix}/processing/video*`): which tasks run on a library's
 * videos. The view the backend serves carries every decision (rows, presets, effects, the
 * detectors and intervals on offer); these only read and write it. Library only: a workspace
 * answers 409 `project_not_library`.
 */
import type {
  VideoChoiceBody,
  VideoChoiceUpdate,
  VideoChoiceView,
} from '$contracts/ts/curationWire';
import { apiFetch, scoped } from '$lib/api';

/** `GET /processing/video`. 409 `processing_invalid` when the stored choice breaks the rules. */
export function getVideoProcessing(signal?: AbortSignal): Promise<VideoChoiceView> {
  return apiFetch<VideoChoiceView>(`${scoped()}/processing/video`, {}, signal);
}

/** `PUT /processing/video` (409 `revision_conflict`; 422 `processing_invalid` with the reason). */
export function putVideoProcessing(
  body: VideoChoiceUpdate,
  signal?: AbortSignal,
): Promise<VideoChoiceView> {
  return apiFetch<VideoChoiceView>(
    `${scoped()}/processing/video`,
    { method: 'PUT', body: JSON.stringify(body) },
    signal,
  );
}

/** `POST /processing/video/preview`: the view of a proposed choice, nothing written. */
export function previewVideoProcessing(
  body: VideoChoiceBody,
  signal?: AbortSignal,
): Promise<VideoChoiceView> {
  return apiFetch<VideoChoiceView>(
    `${scoped()}/processing/video/preview`,
    { method: 'POST', body: JSON.stringify(body) },
    signal,
  );
}
