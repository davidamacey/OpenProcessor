/**
 * The camera clocks (`{prefix}/library/cameras...`): the bodies of the library, the seconds each clock is
 * off, and the offset a pair of photos shows. Wire models are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, scoped } from '$lib/api';
import type {
  CameraClockEdit,
  CameraClockResult,
  Cameras,
  ClockFromPair,
  ClockPairRequest,
} from '$contracts/ts/libraryWire';

/** `GET {L}/cameras`: a page of the camera bodies with their clocks. */
export function getCameras(
  cursor?: string | null,
  signal?: AbortSignal,
): Promise<Cameras> {
  const q = cursor ? `?cursor=${encodeURIComponent(cursor)}` : '';
  return apiFetch<Cameras>(`${scoped()}/library/cameras${q}`, {}, signal);
}

/** `PUT {L}/cameras/{camera_id}/clock`: the whole clock of a body; `dry_run` counts and writes nothing. */
export function putCameraClock(
  cameraId: string,
  body: CameraClockEdit,
): Promise<CameraClockResult> {
  return apiFetch<CameraClockResult>(
    `${scoped()}/library/cameras/${encodeURIComponent(cameraId)}/clock`,
    { method: 'PUT', body: JSON.stringify(body) },
  );
}

/** `POST {L}/cameras/clock_from_pair`: the offset two photos of one moment show; writes nothing. */
export function postClockFromPair(body: ClockPairRequest): Promise<ClockFromPair> {
  return apiFetch<ClockFromPair>(`${scoped()}/library/cameras/clock_from_pair`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}
