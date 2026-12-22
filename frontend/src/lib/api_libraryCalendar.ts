/**
 * The library's create-phase routes (`{prefix}/library/...`): calendar accounts and their
 * sign-in, the calendars of an account, the matches between calendar entries and events, and
 * events and trips.
 * Wire models are the generated `contracts/ts/libraryWire.ts`. No answer carries a secret or a
 * token, and nothing here keeps one.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import { projectPrefix } from '$lib/api_projects';
import type {
  CalendarAccount,
  CalendarAlbumCreate,
  CalendarAlbums,
  CalendarAccounts,
  CalendarDisconnect,
  CalendarEvents,
  CalendarEventsQuery,
  CalendarMatchResult,
  CalendarMatches,
  CalendarMatchesQuery,
  CalendarSources,
  CalendarSourceToggle,
  BirthdayLink,
  BirthdayLinkRequest,
  CaldavConnection,
  CaldavRequest,
  Event,
  Events,
  EventPatch,
  EventsQuery,
  EventsRebuildRequest,
  GoogleCompleteRequest,
  GoogleStartRequest,
  IcsUrlRequest,
  JobRefWire,
  OAuthStart,
  SmartAlbum,
  TimelinePhotos,
} from '$contracts/ts/libraryWire';

/** One page of events is at most this many. */
export const EVENTS_PAGE_LIMIT = 48;
export const EVENT_PHOTOS_LIMIT = 100;

/** One page of album suggestions is at most this many. */
export const ALBUMS_PAGE_LIMIT = 12;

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

/** `POST {L}/calendar/accounts/caldav`: connects a CalDAV server. The same server address and
 *  user name again replace that account's password; its calendars and events stay. */
export function connectCaldav(body: CaldavRequest): Promise<CalendarAccount> {
  return apiFetch<CalendarAccount>(`${scoped()}/library/calendar/accounts/caldav`, {
    method: 'POST',
    ...json(body),
  });
}

/** `GET {L}/calendar/accounts/{account_id}/caldav`: the server address and user name a CalDAV
 *  account was connected with, never the password. */
export function getCaldavConnection(
  accountId: string,
  signal?: AbortSignal,
): Promise<CaldavConnection> {
  return apiFetch<CaldavConnection>(
    `${scoped()}/library/calendar/accounts/${encodeURIComponent(accountId)}/caldav`,
    {},
    signal,
  );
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

/** One calendar's switch. A threshold left out is kept; null turns it off. */
export type SourceSwitch = Pick<CalendarSourceToggle, 'source_id' | 'enabled'> &
  Partial<Omit<CalendarSourceToggle, 'source_id' | 'enabled'>>;

/** `PATCH {L}/calendar/accounts/{account_id}/sources`: switches calendars on or off. */
export function patchSources(
  accountId: string,
  body: { sources: SourceSwitch[] },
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

/** `GET {L}/calendar/events`: the entries that start in the window, in start order, cursor
 *  paged; `event_type: 'birthday'` lists the birthdays only. */
export function getCalendarEvents(
  query: Pick<CalendarEventsQuery, 'from' | 'to' | 'event_type' | 'cursor'>,
  signal?: AbortSignal,
): Promise<CalendarEvents> {
  return apiFetch<CalendarEvents>(
    `${scoped()}/library/calendar/events${qs({ ...query, limit: EVENTS_PAGE_LIMIT })}`,
    {},
    signal,
  );
}

/** `PUT {L}/calendar/events/{calendar_event_id}/person`: says whose birthday the entry is, for
 *  every year of it; null clears the link. */
export function linkBirthdayPerson(
  calendarEventId: string,
  personId: string | null,
): Promise<BirthdayLink> {
  const body: BirthdayLinkRequest = { person_id: personId };
  return apiFetch<BirthdayLink>(
    `${scoped()}/library/calendar/events/${encodeURIComponent(calendarEventId)}/person`,
    { method: 'PUT', ...json(body) },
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
 *  one; null lists both. `notable` (the server's default) lists only the ones that stand out;
 *  `false` lists every event. */
export function getEvents(
  query: Pick<EventsQuery, 'kind' | 'cursor' | 'notable'>,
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

/** `GET {L}/events/{event_id}/photos`: the visible photos of one event or trip, paged by the
 *  served cursor. */
export function getEventPhotos(
  eventId: string,
  query: { cursor: string | null },
  signal?: AbortSignal,
): Promise<TimelinePhotos> {
  return apiFetch<TimelinePhotos>(
    `${scoped()}/library/events/${encodeURIComponent(eventId)}/photos${qs({
      ...query,
      limit: EVENT_PHOTOS_LIMIT,
    })}`,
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

/** `GET {L}/calendar/albums`: the albums suggested from calendar entries, cursor paged. */
export function getCalendarAlbums(
  cursor: string | null,
  signal?: AbortSignal,
): Promise<CalendarAlbums> {
  return apiFetch<CalendarAlbums>(
    `${scoped()}/library/calendar/albums${qs({ cursor, limit: ALBUMS_PAGE_LIMIT })}`,
    {},
    signal,
  );
}

/** `POST {L}/calendar/albums`: makes the album of one calendar entry; saved and dismissed
 *  suggestions are answered by `saveCalendarAlbum` and `dismissCalendarAlbum` of
 *  `$lib/api_libraryToday`. */
export function createCalendarAlbum(body: CalendarAlbumCreate): Promise<SmartAlbum> {
  return apiFetch<SmartAlbum>(`${scoped()}/library/calendar/albums`, {
    method: 'POST',
    ...json(body),
  });
}

/** `PATCH {L}/events/{event_id}`: writes the person's note (empty or null clears it); 409 when
 *  `expected_revision` is behind. */
export function patchEvent(eventId: string, body: EventPatch): Promise<Event> {
  return apiFetch<Event>(`${scoped()}/library/events/${encodeURIComponent(eventId)}`, {
    method: 'PATCH',
    ...json(body),
  });
}
