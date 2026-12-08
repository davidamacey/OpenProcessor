/**
 * What the served session says the person is. The administrator's pages (the users, the audit log,
 * the backup) are for the role `admin`; the server refuses the rest, so the screens that belong to
 * it are left out of a member's navigation and say so when reached by address.
 */
import type { SessionInfo } from '$lib/api_account';

/** `page.data` of the root layout: the served session, or none (signed out). */
export function isAdminSession(data: unknown): boolean {
  return (
    (data as { session?: SessionInfo | null } | undefined)?.session?.user.role === 'admin'
  );
}
