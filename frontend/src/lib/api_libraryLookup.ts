/**
 * The photo viewer's look-up routes (`{prefix}/library/photos/{image_id}/lookup`): one press
 * starts a job that asks the library's own model what the picture shows, and the answer is
 * read by the job's id. Wire models are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, scoped } from '$lib/api';
import type { JobRefWire, LookUpAnswer } from '$contracts/ts/libraryWire';

/** `POST {L}/photos/{image_id}/lookup`: starts the look-up; answers its job. */
export function startLookUp(imageId: string): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(
    `${scoped()}/library/photos/${encodeURIComponent(imageId)}/lookup`,
    { method: 'POST' },
  );
}

/** `GET {L}/photos/{image_id}/lookup/{job_id}`: the state of the look-up and, when it is done,
 *  its answer with the served caveat and the model's name. */
export function getLookUp(
  imageId: string,
  jobId: string,
  signal?: AbortSignal,
): Promise<LookUpAnswer> {
  return apiFetch<LookUpAnswer>(
    `${scoped()}/library/photos/${encodeURIComponent(imageId)}/lookup/${encodeURIComponent(jobId)}`,
    {},
    signal,
  );
}
