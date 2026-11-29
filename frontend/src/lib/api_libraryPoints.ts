/**
 * The places-of-interest data set of the library (`{prefix}/library/points`): what is offered,
 * what is loaded, the last install with its progress, and the install that downloads and loads it
 * as a job. Wire models are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, scoped } from '$lib/api';
import type { PointsInstallRequest, PointsStatus } from '$contracts/ts/libraryWire';

/** `GET {L}/points`: the served sentences, the offer with its sizes, and the install state. */
export function getPoints(signal?: AbortSignal): Promise<PointsStatus> {
  return apiFetch<PointsStatus>(`${scoped()}/library/points`, {}, signal);
}

/** `POST {L}/points/install`: 202 with the status once the job is queued; 409 `job_busy` with a
 *  served sentence while an install runs anywhere in the deployment. `countries: null` is the
 *  whole world. */
export function installPoints(body: PointsInstallRequest): Promise<PointsStatus> {
  return apiFetch<PointsStatus>(`${scoped()}/library/points/install`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}
