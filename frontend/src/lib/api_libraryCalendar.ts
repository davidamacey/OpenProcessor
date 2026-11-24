/**
 * The library's create-phase routes (`{prefix}/library/...`): calendar accounts and their
 * sign-in, the calendars of an account, the matches between calendar entries and events, events
 * and trips, and the library settings. Wire models are the generated `contracts/ts/libraryWire.ts`.
 * No answer carries a secret or a token, and nothing here keeps one.
 */
import { apiFetch } from '$lib/api';
import { projectPrefix } from '$lib/api_projects';
import type { CalendarAccount, GoogleCompleteRequest } from '$contracts/ts/libraryWire';

/** `POST {L}/calendar/accounts/google/complete`: gives the address Google sent the browser back
 *  to; the server checks its state and scope, keeps the grant, and answers the account. It is
 *  addressed through the project's own served prefix: the sign-in return arrives on the root
 *  page, before any project is open. */
export function completeGoogle(
  project: { prefix: string },
  redirectedUrl: string,
): Promise<CalendarAccount> {
  const body: GoogleCompleteRequest = { redirected_url: redirectedUrl };
  return apiFetch<CalendarAccount>(
    `${projectPrefix(project)}/library/calendar/accounts/google/complete`,
    {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
    },
    undefined,
    { global: true },
  );
}
