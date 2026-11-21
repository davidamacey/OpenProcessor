/**
 * Send a library selection to a labelling project (`POST {L}/send_to_project`): the dry run
 * answers how many photos, objects and classes would be copied; the real call answers the job
 * that copies them. Wire models are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, scoped } from '$lib/api';
import type {
  SendToProjectRequest,
  SendToProjectResponse,
} from '$contracts/ts/libraryWire';

export function postSendToProject(
  body: SendToProjectRequest,
  signal?: AbortSignal,
): Promise<SendToProjectResponse> {
  return apiFetch<SendToProjectResponse>(
    `${scoped()}/library/send_to_project`,
    {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
    },
    signal,
  );
}
