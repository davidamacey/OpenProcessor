/**
 * The locked folder: opening and shutting it with the PIN (`/account/locked/*`, a property of the
 * session) and the folder's photos (`{prefix}/library/locked/*`). Wire models are the generated
 * `contracts/ts/libraryWire.ts`; the sentences of a refusal (`pin_wrong`, `pin_not_set`,
 * `locked_folder_locked`) come back in the error and are shown as served.
 */
import type {
  ElevationView,
  LibrarySelection,
  LockedMoveAnswer,
  LockedMoveRequest,
  LockedPage,
  PinUnlock,
} from '$contracts/ts/libraryWire';
import { apiFetch, API_PREFIX, qs, scoped } from '$lib/api';

export type { ElevationView, LockedMoveAnswer, LockedPage };

/** `POST /account/locked/unlock`: the folder is open for the served time. */
export function unlockFolder(body: PinUnlock): Promise<ElevationView> {
  return apiFetch<ElevationView>(`${API_PREFIX}/account/locked/unlock`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

/** `POST /account/locked/lock`: shut it now. */
export function lockFolder(): Promise<ElevationView> {
  return apiFetch<ElevationView>(`${API_PREFIX}/account/locked/lock`, { method: 'POST' });
}

/** `GET {L}/locked/photos`: one keyset page of the folder's photos, optionally searched inside it.
 *  Answers 423-style refusals (`locked_folder_locked`) when the folder is shut. */
export function listLockedPhotos(
  query: { q: string | null; cursor: string | null },
  signal?: AbortSignal,
): Promise<LockedPage> {
  return apiFetch<LockedPage>(
    `${scoped()}/library/locked/photos${qs({ ...query, limit: 100 })}`,
    {},
    signal,
  );
}

const moveBody = (selection: LibrarySelection): string => {
  const body: LockedMoveRequest = { selection, dry_run: false };
  return JSON.stringify(body);
};

/** `POST {L}/locked/move_in`: the selection goes into the folder. */
export function moveIntoLocked(selection: LibrarySelection): Promise<LockedMoveAnswer> {
  return apiFetch<LockedMoveAnswer>(`${scoped()}/library/locked/move_in`, {
    method: 'POST',
    body: moveBody(selection),
  });
}

/** `POST {L}/locked/move_out` (the folder must be open): the selection goes back to the library. */
export function moveOutOfLocked(selection: LibrarySelection): Promise<LockedMoveAnswer> {
  return apiFetch<LockedMoveAnswer>(`${scoped()}/library/locked/move_out`, {
    method: 'POST',
    body: moveBody(selection),
  });
}
