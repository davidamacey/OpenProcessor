/**
 * The one home of date formatting: a day, a range of days and an instant, all through
 * `Intl.DateTimeFormat` in the person's locale (MDN, "Intl.DateTimeFormat"), so no screen
 * hardcodes a month/day order or prints ISO. `locale` and `timeZone` are only for tests and
 * for a caller that knows better; the default is the browser's.
 */

const EMPTY = '—';
const DATE_ONLY = /^(\d{4})-(\d{2})-(\d{2})$/;

/** A served `YYYY-MM-DD` names a calendar day, not an instant: it is read at UTC midnight and
 *  formatted in UTC so no time zone can move it to the day before. */
function dayDate(value: string): { date: Date; calendarDay: boolean } | null {
  const m = DATE_ONLY.exec(value);
  if (m) {
    const date = new Date(Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3])));
    return { date, calendarDay: true };
  }
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? null : { date, calendarDay: false };
}

/** The day format: "Apr 29, 2026", or "Apr 29" when `withYear` is false (a day that recurs). */
function dayStyle(withYear: boolean): Intl.DateTimeFormatOptions {
  return withYear ? { dateStyle: 'medium' } : { month: 'short', day: 'numeric' };
}

/** "Apr 29, 2026": a calendar day, or the day of an instant in the viewer's zone. */
export function formatDay(
  value: string | null | undefined,
  locale?: string,
  withYear = true,
): string {
  if (!value) return EMPTY;
  const parsed = dayDate(value);
  if (!parsed) return EMPTY;
  return new Intl.DateTimeFormat(locale, {
    ...dayStyle(withYear),
    ...(parsed.calendarDay ? { timeZone: 'UTC' } : {}),
  }).format(parsed.date);
}

/** "March": the name of month 1 to 12 in the person's language. */
export function formatMonth(month: number, locale?: string): string {
  return new Intl.DateTimeFormat(locale, { month: 'long', timeZone: 'UTC' }).format(
    new Date(Date.UTC(2000, month - 1, 1)),
  );
}

/** "March 12": a day and month whose year is not known (a birthday without its year). Leap
 *  year 2000 stands in for the year, so 29 February is a valid day. */
export function formatMonthDay(month: number, day: number, locale?: string): string {
  return new Intl.DateTimeFormat(locale, {
    month: 'long',
    day: 'numeric',
    timeZone: 'UTC',
  }).format(new Date(Date.UTC(2000, month - 1, day)));
}

/** "Nov 24 – 30, 2026" for a span of days; one day when the two are the same. `withYear` false
 *  drops the year ("Nov 24 – 30") for a span that recurs each year. */
export function formatDayRange(
  start: string | null | undefined,
  end: string | null | undefined,
  locale?: string,
  withYear = true,
): string {
  if (!start) return EMPTY;
  const from = dayDate(start);
  const to = end && end !== start ? dayDate(end) : null;
  if (!from) return EMPTY;
  if (!to) return formatDay(start, locale, withYear);
  const format = new Intl.DateTimeFormat(locale, {
    ...dayStyle(withYear),
    ...(from.calendarDay && to.calendarDay ? { timeZone: 'UTC' } : {}),
  });
  if (withYear) return format.formatRange(from.date, to.date);
  // Intl prints both years when they differ even with a year-less format, so a recurring span is
  // formatted inside one leap year; a span across New Year is two days joined by a dash.
  const first = new Date(from.date);
  const last = new Date(to.date);
  first.setUTCFullYear(2000);
  last.setUTCFullYear(2000);
  if (last < first) return `${format.format(first)} – ${format.format(last)}`;
  return format.formatRange(first, last);
}

/** "Sep 24, 2026, 9:13 PM": a served instant as a date and time in the viewer's zone.
 *  Callers keep the raw value in a `title`. Unparseable input renders verbatim. */
export function formatInstant(
  value: string | null | undefined,
  locale?: string,
  timeZone?: string,
): string {
  if (!value) return EMPTY;
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat(locale, {
    dateStyle: 'medium',
    timeStyle: 'short',
    ...(timeZone ? { timeZone } : {}),
  }).format(date);
}
