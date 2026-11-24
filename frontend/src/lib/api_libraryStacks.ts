/**
 * The library's stack and culling routes (`{prefix}/library/stacks`, `.../culling`) and the
 * library settings the hide-low-quality switch writes (`.../settings`). A stack is a near-copy
 * group of the duplicate run, addressed by its `group_id` (the group's lineage id). Wire models
 * are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  CullingApplyRequest,
  CullingProfile,
  CullingProfilePut,
  CullingSuggestions,
  CullingSuggestionsQuery,
  LibraryOpResponse,
  LibrarySettings,
  LibrarySettingsPatch,
  Stack,
  StackKeepTopRequest,
  StackTopRequest,
  Stacks,
  StacksQuery,
} from '$contracts/ts/libraryWire';

/** One page of stacks is at most this many. */
export const STACKS_PAGE_LIMIT = 60;
/** One page of culling suggestions is at most this many. */
export const SUGGESTIONS_PAGE_LIMIT = 100;

const id = encodeURIComponent;

/** The JSON body of a write. */
function json(body: unknown): Pick<RequestInit, 'headers' | 'body'> {
  return { headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) };
}

/** `GET {L}/stacks`: the stacks that hold a photo the filter keeps, one page. */
export function listStacks(query: StacksQuery, signal?: AbortSignal): Promise<Stacks> {
  return apiFetch<Stacks>(`${scoped()}/library/stacks${qs({ ...query })}`, {}, signal);
}

/** `GET {L}/stacks/{group_id}`: the members, best first, with the reasons. */
export function getStack(groupId: string, signal?: AbortSignal): Promise<Stack> {
  return apiFetch<Stack>(`${scoped()}/library/stacks/${id(groupId)}`, {}, signal);
}

/** `POST {L}/stacks/{group_id}/top`: a person's pick; 409 when `expected_revision` is behind. */
export function setStackTop(groupId: string, body: StackTopRequest): Promise<Stack> {
  return apiFetch<Stack>(`${scoped()}/library/stacks/${id(groupId)}/top`, {
    method: 'POST',
    ...json(body),
  });
}

/** `POST {L}/stacks/{group_id}/keep_top`: trash the other members (undoable). */
export function keepStackTop(
  groupId: string,
  body: StackKeepTopRequest,
): Promise<LibraryOpResponse> {
  return apiFetch<LibraryOpResponse>(
    `${scoped()}/library/stacks/${id(groupId)}/keep_top`,
    {
      method: 'POST',
      ...json(body),
    },
  );
}

/** `DELETE {L}/stacks/{group_id}`: break the stack apart (undoable). */
export function breakStack(groupId: string): Promise<LibraryOpResponse> {
  return apiFetch<LibraryOpResponse>(`${scoped()}/library/stacks/${id(groupId)}`, {
    method: 'DELETE',
  });
}

/** `GET {L}/culling/profile`: the visible thresholds and weights, with the served schema. */
export function getCullingProfile(signal?: AbortSignal): Promise<CullingProfile> {
  return apiFetch<CullingProfile>(`${scoped()}/library/culling/profile`, {}, signal);
}

/** `PUT {L}/culling/profile`: 409 when `expected_revision` is behind. */
export function putCullingProfile(body: CullingProfilePut): Promise<CullingProfile> {
  return apiFetch<CullingProfile>(`${scoped()}/library/culling/profile`, {
    method: 'PUT',
    ...json(body),
  });
}

/** `GET {L}/culling/suggestions`: what culling would pick or reject, with why. */
export function getCullingSuggestions(
  query: CullingSuggestionsQuery,
  signal?: AbortSignal,
): Promise<CullingSuggestions> {
  return apiFetch<CullingSuggestions>(
    `${scoped()}/library/culling/suggestions${qs({ ...query })}`,
    {},
    signal,
  );
}

/** `POST {L}/culling/apply`: write the accepted picks and rejects (one undoable operation). */
export function applyCulling(body: CullingApplyRequest): Promise<LibraryOpResponse> {
  return apiFetch<LibraryOpResponse>(`${scoped()}/library/culling/apply`, {
    method: 'POST',
    ...json(body),
  });
}

/** `GET {L}/settings`. */
export function getLibrarySettings(signal?: AbortSignal): Promise<LibrarySettings> {
  return apiFetch<LibrarySettings>(`${scoped()}/library/settings`, {}, signal);
}

/** `PATCH {L}/settings`: only what is sent changes; 409 when `expected_revision` is behind. */
export function patchLibrarySettings(
  body: Pick<LibrarySettingsPatch, 'hide_low_quality' | 'expected_revision'>,
): Promise<LibrarySettings> {
  return apiFetch<LibrarySettings>(`${scoped()}/library/settings`, {
    method: 'PATCH',
    ...json(body),
  });
}
