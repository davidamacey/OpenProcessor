/**
 * The words of the codes the create screens meet: what kind of calendar an account is, whether it
 * is working, where a match stands, what an event is, who writes memory titles. The server names
 * these in codes; the contract lists each code (`contracts/openapi/library_models.json`) and a
 * test pins every table here to that list, so a code the server adds fails there before it
 * reaches a screen. Dates and names follow the viewer's locale.
 */
import type { IconName } from '$components/ui/iconRegistry';

export const PROVIDER_LABELS: Record<string, string> = {
  google: 'Google Calendar',
  ics_file: 'Calendar file',
  ics_url: 'Calendar link',
  caldav: 'CalDAV calendar',
};

export const PROVIDER_ICONS: Record<string, IconName> = {
  google: 'calendar',
  ics_file: 'upload',
  ics_url: 'link',
  caldav: 'calendar',
};

/** Why an account needs reconnecting: the codes the sync stores as `last_error`. */
export const RECONNECT_REASONS: Record<string, string> = {
  grant_revoked: 'Google no longer accepts this connection.',
  caldav_auth_failed: 'The server refused the user name or password.',
  secret_unreadable: 'The stored password or sign-in can no longer be read.',
};

export const STATUS_LABELS: Record<string, string> = {
  active: 'Connected',
  needs_reauth: 'Needs reconnecting',
  disabled: 'Switched off',
};

export const STATUS_TONES: Record<string, 'success' | 'warn' | 'neutral'> = {
  active: 'success',
  needs_reauth: 'warn',
  disabled: 'neutral',
};

export const MATCH_STATE_LABELS: Record<string, string> = {
  suggested: 'To review',
  accepted: 'Accepted',
  rejected: 'Rejected',
};

/** The line of help under a match's state chip, where the chip alone does not say what to do. */
export const MATCH_STATE_HELP: Record<string, string> = {
  suggested:
    'A calendar entry may match this event. Open the event to accept or reject it.',
};

/** What a smart album is called on its card and page. */
export const ALBUM_KIND_LABELS: Record<string, string> = {
  smart_album: 'Smart album',
  saved_search: 'Saved search',
  calendar_album: 'Calendar album',
};

/** How a calendar album treats its photos: the word and the one line of help under it. */
export const ALBUM_MODE_LABELS: Record<string, { label: string; help: string }> = {
  sync: {
    label: 'Follow the entry',
    help: 'The album holds the photos taken during the entry, and changes if the entry moves.',
  },
  add_only: {
    label: 'Never take photos out',
    help: 'A photo that is in the album stays, even if the entry moves.',
  },
};

export const EVENT_KIND_LABELS: Record<string, string> = {
  event: 'Event',
  trip: 'Trip',
};

/** The kind switch of the events list: the same codes, in the plural. */
export const EVENT_KIND_FILTERS: Record<string, string> = {
  event: 'Events',
  trip: 'Trips',
};

export const THINGS_STATE_LABELS: Record<string, string> = {
  on: 'On',
  off: 'Off',
};

export const VLM_TITLES_LABELS: Record<string, string> = {
  off: 'Templates only',
  hosted_text_only: 'A hosted writing service, sent text only',
};

export const SEARCH_TRANSLATION_LABELS: Record<string, string> = {
  off: 'Do not translate',
  local: 'On this computer only',
  hosted_text_only: 'Also a model elsewhere, sent text only',
};

/** A code the table does not know reads as its own words, spaced. */
export function wordsOf(table: Record<string, string>, code: string): string {
  return table[code] ?? code.replaceAll('_', ' ');
}

/** The parts of a served local time: `YYYY-MM-DD` is the calendar day it names (never moved by a
 *  time zone), `YYYY-MM-DDTHH:MM:SS` a wall-clock time with no zone. */
function localDate(value: string): { date: Date; hasTime: boolean } | null {
  const m = /^(\d{4})-(\d{2})-(\d{2})(?:T(\d{2}):(\d{2}))?/.exec(value);
  if (!m) return null;
  const [, y, mo, d, h, mi] = m;
  const date = new Date(
    Number(y),
    Number(mo) - 1,
    Number(d),
    Number(h ?? 0),
    Number(mi ?? 0),
  );
  return { date, hasTime: h !== undefined };
}

const day = (date: Date, locale?: string): string =>
  new Intl.DateTimeFormat(locale, { dateStyle: 'medium' }).format(date);
const clock = (date: Date, locale?: string): string =>
  new Intl.DateTimeFormat(locale, { hour: '2-digit', minute: '2-digit' }).format(date);

/** "13 Jun 2026, 10:02 to 18:40" inside a day, "13 Jun 2026 to 20 Jun 2026" over several. */
export function formatSpan(start: string, end: string | null, locale?: string): string {
  const from = localDate(start);
  if (!from) return start;
  const to = end ? localDate(end) : null;
  if (!to || to.date.getTime() === from.date.getTime()) return day(from.date, locale);
  if (day(from.date, locale) === day(to.date, locale)) {
    // One unbreakable run, so "PM" never wraps alone onto a line of its own on a narrow card.
    const times = `${clock(from.date, locale)} to ${clock(to.date, locale)}`.replace(
      /\s/g,
      '\u00a0',
    );
    return `${day(from.date, locale)}, ${times}`;
  }
  return `${day(from.date, locale)} to ${day(to.date, locale)}`;
}

/** A language code as its name in the viewer's language ("en" is "English"). */
export function languageName(code: string, locale?: string): string {
  try {
    return new Intl.DisplayNames(locale, { type: 'language' }).of(code) ?? code;
  } catch {
    return code;
  }
}
