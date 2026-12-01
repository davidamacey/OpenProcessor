/**
 * The administrator's routes (`{prefix}/admin/*`): the people of the server, their setup links,
 * sessions and source folders, and the audit log. Wire models are the generated
 * `contracts/ts/libraryWire.ts`; every label, option and sentence on these screens is served by
 * them.
 */
import type {
  AdminUserCreate,
  AdminUserCreated,
  AdminUserPage,
  AdminUserPatch,
  AdminUserView,
  AuditPage,
  SessionPage,
  SetupLinkAnswer,
  SourceRootGrant,
  SourceRootOptions,
} from '$contracts/ts/libraryWire';
import { apiFetch, API_PREFIX, qs } from '$lib/api';

export type {
  AdminUserCreate,
  AdminUserCreated,
  AdminUserPage,
  AdminUserPatch,
  AdminUserView,
  AuditPage,
  SetupLinkAnswer,
  SourceRootGrant,
  SourceRootOptions,
};

/** A patch names only what changes: a field left out stays, and `quota_bytes: null` removes the
 *  limit (the generated type lists every field, so the body is a partial of it). */
export type AdminUserChange = Partial<AdminUserPatch>;

const ADMIN = `${API_PREFIX}/admin`;
const id = encodeURIComponent;

function post<T>(path: string, body?: unknown): Promise<T> {
  return apiFetch<T>(path, {
    method: 'POST',
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });
}

/** `GET /admin/users`: one keyset page; the first also carries the served role and state options. */
export function listAdminUsers(
  cursor: string | null,
  signal?: AbortSignal,
): Promise<AdminUserPage> {
  return apiFetch<AdminUserPage>(
    `${ADMIN}/users${qs({ cursor, limit: 100 })}`,
    {},
    signal,
  );
}

/** `POST /admin/users` (step-up): the person is made and the setup link is in the answer, once. */
export function createAdminUser(body: AdminUserCreate): Promise<AdminUserCreated> {
  return post<AdminUserCreated>(`${ADMIN}/users`, body);
}

/** `PATCH /admin/users/{user_id}` (step-up): role, quota, state, name, require a passkey. */
export function patchAdminUser(
  userId: string,
  body: AdminUserChange,
): Promise<AdminUserView> {
  return apiFetch<AdminUserView>(`${ADMIN}/users/${id(userId)}`, {
    method: 'PATCH',
    body: JSON.stringify(body),
  });
}

/** `POST /admin/users/{user_id}/setup_link` (step-up): a new link; an earlier unused one stops
 *  working. Refused (409 `owner_protected`) for the owner. */
export function issueSetupLink(userId: string): Promise<SetupLinkAnswer> {
  return post<SetupLinkAnswer>(`${ADMIN}/users/${id(userId)}/setup_link`);
}

/** `DELETE /admin/users/{user_id}` (step-up): the person is `deleting` until `delete_after`. */
export function deleteAdminUser(userId: string): Promise<AdminUserView> {
  return apiFetch<AdminUserView>(`${ADMIN}/users/${id(userId)}`, { method: 'DELETE' });
}

/** `POST /admin/users/{user_id}/restore`: cancels a deletion that has not yet run. */
export function restoreAdminUser(userId: string): Promise<AdminUserView> {
  return post<AdminUserView>(`${ADMIN}/users/${id(userId)}/restore`);
}

/** `GET /admin/users/{user_id}/sessions` */
export function listUserSessions(
  userId: string,
  cursor: string | null,
  signal?: AbortSignal,
): Promise<SessionPage> {
  return apiFetch<SessionPage>(
    `${ADMIN}/users/${id(userId)}/sessions${qs({ cursor, limit: 100 })}`,
    {},
    signal,
  );
}

/** `POST /admin/users/{user_id}/sessions/revoke`: ends every session of the person. */
export function revokeUserSessions(userId: string): Promise<void> {
  return post<void>(`${ADMIN}/users/${id(userId)}/sessions/revoke`);
}

/** `GET /admin/source_roots`: the source folders the server offers. */
export function getSourceRoots(signal?: AbortSignal): Promise<SourceRootOptions> {
  return apiFetch<SourceRootOptions>(`${ADMIN}/source_roots`, {}, signal);
}

/** `PUT /admin/users/{user_id}/source_roots` (step-up): the full list the person may use. */
export function putSourceRoots(userId: string, body: SourceRootGrant): Promise<void> {
  return apiFetch<void>(`${ADMIN}/users/${id(userId)}/source_roots`, {
    method: 'PUT',
    body: JSON.stringify(body),
  });
}

/** The filters of the audit log; an empty one is left out of the address. */
export interface AuditFilter {
  kind: string | null;
  user_id: string | null;
  from: string | null;
  to: string | null;
}

/** `GET /admin/audit`: newest first, keyset-paged. The first page also carries the served kinds. */
export function listAudit(
  filter: AuditFilter,
  cursor: string | null,
  signal?: AbortSignal,
): Promise<AuditPage> {
  return apiFetch<AuditPage>(
    `${ADMIN}/audit${qs({ ...filter, cursor, limit: 100 })}`,
    {},
    signal,
  );
}
