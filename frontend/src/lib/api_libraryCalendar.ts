/**
 * The library's create-phase routes (`{prefix}/library/...`): calendar accounts and their
 * sign-in, the calendars of an account, the matches between calendar entries and events, and
 * events and trips, and the library settings.
 * Wire models are the generated `contracts/ts/libraryWire.ts`. No answer carries a secret or a
 * token, and nothing here keeps one.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import { projectPrefix } from '$lib/api_projects';
import type {
  CalendarAccount,
  CalendarAccounts,
  CalendarDisconnect,
  CalendarMatchResult,
  CalendarMatches,
  CalendarMatchesQuery,
  CalendarSources,
  CalendarSourcesPatch,
  Event,
  Events,
  EventsQuery,
  EventsRebuildRequest,
  GoogleCompleteRequest,
  GoogleStartRequest,
  IcsUrlRequest,
  JobRefWire,
  LibrarySettings,
  LibrarySettingsPatch,
  MeaningStatus,
  OAuthStart,
} from '$contracts/ts/libraryWire';

/** One page of events is at most this many. */
export const EVENTS_PAGE_LIMIT = 48;

/** One page of matches is at most this many. */
export const MATCHES_PAGE_LIMIT = 50;

const JSON_HEADERS = { 'content-type': 'application/json' };

function json(body: unknown): Pick<RequestInit, 'headers' | 'body'> {
  return { headers: JSON_HEADERS, body: JSON.stringify(body) };
}

/** `GET {L}/calendar/accounts`: the connected calendars, and whether Google sign-in is set up. */
export function getCalendarAccounts(signal?: AbortSignal): Promise<CalendarAccounts> {
  return apiFetch<CalendarAccounts>(`${scoped()}/library/calendar/accounts`, {}, signal);
}

/** `POST {L}/calendar/accounts/google/start`: begins a Google sign-in; the answer says where to
 *  send the browser and how it comes back (`loopback` or `paste`). With an account id it
 *  reconnects that account, whose grant stopped working; its events and sync state stay. */
export function startGoogle(accountId: string | null): Promise<OAuthStart> {
  const body: GoogleStartRequest = { account_id: accountId };
  return apiFetch<OAuthStart>(`${scoped()}/library/calendar/accounts/google/start`, {
    method: 'POST',
    ...json(body),
  });
}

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
    { method: 'POST', ...json(body) },
    undefined,
    { global: true },
  );
}

/** `POST {L}/calendar/accounts/ics`: adds a calendar from an ICS file. */
export function addIcsFile(file: File): Promise<CalendarAccount> {
  const body = new FormData();
  body.append('file', file, file.name);
  return apiFetch<CalendarAccount>(`${scoped()}/library/calendar/accounts/ics`, {
    method: 'POST',
    body,
  });
}

/** `POST {L}/calendar/accounts/ics`: adds a calendar from a link to an ICS file. */
export function addIcsLink(url: string): Promise<CalendarAccount> {
  const body: IcsUrlRequest = { url };
  return apiFetch<CalendarAccount>(`${scoped()}/library/calendar/accounts/ics`, {
    method: 'POST',
    ...json(body),
  });
}

/** `DELETE {L}/calendar/accounts/{account_id}`: disconnects; with `purge` the stored events and
 *  matches go too. The answer has the counts. */
export function disconnectAccount(
  accountId: string,
  purge: boolean,
): Promise<CalendarDisconnect> {
  return apiFetch<CalendarDisconnect>(
    `${scoped()}/library/calendar/accounts/${encodeURIComponent(accountId)}${qs({ purge })}`,
    { method: 'DELETE' },
  );
}

/** `GET {L}/calendar/accounts/{account_id}/sources`: the calendars of an account and whether each
 *  is on. */
export function getSources(
  accountId: string,
  signal?: AbortSignal,
): Promise<CalendarSources> {
  return apiFetch<CalendarSources>(
    `${scoped()}/library/calendar/accounts/${encodeURIComponent(accountId)}/sources`,
    {},
    signal,
  );
}

/** `PATCH {L}/calendar/accounts/{account_id}/sources`: switches calendars on or off. */
export function patchSources(
  accountId: string,
  body: CalendarSourcesPatch,
): Promise<CalendarSources> {
  return apiFetch<CalendarSources>(
    `${scoped()}/library/calendar/accounts/${encodeURIComponent(accountId)}/sources`,
    { method: 'PATCH', ...json(body) },
  );
}

/** `POST {L}/calendar/accounts/{account_id}/sync`: reads the account now; the answer is the job
 *  to follow. */
export function syncAccount(accountId: string): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(
    `${scoped()}/library/calendar/accounts/${encodeURIComponent(accountId)}/sync`,
    { method: 'POST' },
  );
}

/** `GET {L}/calendar/matches`: the matches in one state, cursor paged. */
export function getMatches(
  query: Pick<CalendarMatchesQuery, 'state' | 'cursor'>,
  signal?: AbortSignal,
): Promise<CalendarMatches> {
  return apiFetch<CalendarMatches>(
    `${scoped()}/library/calendar/matches${qs({ ...query, limit: MATCHES_PAGE_LIMIT })}`,
    {},
    signal,
  );
}

/** `POST {L}/calendar/matches/{match_id}/accept`. */
export function acceptMatch(matchId: string): Promise<CalendarMatchResult> {
  return apiFetch<CalendarMatchResult>(
    `${scoped()}/library/calendar/matches/${encodeURIComponent(matchId)}/accept`,
    { method: 'POST' },
  );
}

/** `POST {L}/calendar/matches/{match_id}/reject`. */
export function rejectMatch(matchId: string): Promise<CalendarMatchResult> {
  return apiFetch<CalendarMatchResult>(
    `${scoped()}/library/calendar/matches/${encodeURIComponent(matchId)}/reject`,
    { method: 'POST' },
  );
}

/** `GET {L}/events`: events and trips, newest first as served, cursor paged. `kind` narrows to
 *  one; null lists both. */
export function getEvents(
  query: Pick<EventsQuery, 'kind' | 'cursor'>,
  signal?: AbortSignal,
): Promise<Events> {
  return apiFetch<Events>(
    `${scoped()}/library/events${qs({ ...query, limit: EVENTS_PAGE_LIMIT })}`,
    {},
    signal,
  );
}

/** `GET {L}/events/{event_id}`: one event with its chapters and the things its photos show. */
export function getEvent(eventId: string, signal?: AbortSignal): Promise<Event> {
  return apiFetch<Event>(
    `${scoped()}/library/events/${encodeURIComponent(eventId)}`,
    {},
    signal,
  );
}

/** `POST {L}/events/rebuild`: looks for events again, in the new photos only or in all; the
 *  answer is the job to follow. */
export function rebuildEvents(scope: EventsRebuildRequest['scope']): Promise<JobRefWire> {
  const body: EventsRebuildRequest = { scope };
  return apiFetch<JobRefWire>(`${scoped()}/library/events/rebuild`, {
    method: 'POST',
    ...json(body),
  });
}

/** What a settings write changes: the fields it names, nothing else. */
export type SettingsChange = Partial<Omit<LibrarySettingsPatch, 'expected_revision'>>;

/** `GET {L}/settings`: the library's settings with the revision to write against. */
export function getLibrarySettings(signal?: AbortSignal): Promise<LibrarySettings> {
  return apiFetch<LibrarySettings>(`${scoped()}/library/settings`, {}, signal);
}

/** `PATCH {L}/settings`: changes the named settings; a stale revision answers 409. */
export function patchLibrarySettings(
  body: SettingsChange & Pick<LibrarySettingsPatch, 'expected_revision'>,
): Promise<LibrarySettings> {
  return apiFetch<LibrarySettings>(`${scoped()}/library/settings`, {
    method: 'PATCH',
    ...json(body),
  });
}

/** `GET {L}/meanings/status`: whether things in photos are on, and why it is off when it is. */
export function getThingsStatus(signal?: AbortSignal): Promise<MeaningStatus> {
  return apiFetch<MeaningStatus>(`${scoped()}/library/meanings/status`, {}, signal);
}
