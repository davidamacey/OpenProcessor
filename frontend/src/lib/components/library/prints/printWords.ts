/**
 * The few words and icons of the print screens that are the screen's own: what a control is
 * called. Every sentence about a document (levels, refusals, warnings, kinds and their
 * descriptions, profiles) is served and shown as sent.
 */
import type { IconName } from '$components/ui/iconRegistry';

/** The icon of a served kind; a kind the screen has no picture for takes the area's own. */
const KIND_ICONS: Record<string, IconName> = {
  book: 'book',
  calendar: 'events',
  prints: 'prints',
  collage: 'collage',
  contact_sheet: 'contact-sheet',
};
export function kindIcon(kind: string): IconName {
  return KIND_ICONS[kind] ?? 'prints';
}

/** The first of the weeks a printed calendar can start on; the wire's own values. */
export const WEEK_STARTS = ['monday', 'sunday', 'saturday'] as const;

const WEEKDAY_DATES: Record<(typeof WEEK_STARTS)[number], number> = {
  monday: 1,
  sunday: 7,
  saturday: 6,
};

/** "Monday" in the person's language. */
export function weekdayName(weekStart: (typeof WEEK_STARTS)[number]): string {
  return new Intl.DateTimeFormat(undefined, { weekday: 'long', timeZone: 'UTC' }).format(
    new Date(Date.UTC(2024, 0, WEEKDAY_DATES[weekStart])),
  );
}

/** "January" in the person's language, for month 1 to 12. */
export function monthName(month: number): string {
  return new Intl.DateTimeFormat(undefined, { month: 'long', timeZone: 'UTC' }).format(
    new Date(Date.UTC(2024, month - 1, 1)),
  );
}

export const LAYOUT_BUSY = 'Laying out the pages';
export const LAYOUT_FAILED = 'The pages could not be laid out. Try again in a moment.';

/** A document's own state, as the list marks it; a ready document needs no mark. */
export const STATE_MARKS: Record<string, { text: string; tone: 'info' | 'danger' }> = {
  laying_out: { text: LAYOUT_BUSY, tone: 'info' },
  failed: { text: 'The layout failed', tone: 'danger' },
};

/** The state of a document's newest export, as the list marks it. */
export const OUTPUT_MARKS: Record<
  string,
  { text: string; tone: 'info' | 'success' | 'warn' | 'danger' }
> = {
  queued: { text: 'Exporting', tone: 'info' },
  running: { text: 'Exporting', tone: 'info' },
  done: { text: 'Export ready', tone: 'success' },
  failed: { text: 'The export failed', tone: 'danger' },
  stale: { text: 'Export out of date', tone: 'warn' },
};

/** The tone a served resolution level is shown in; a level the screen does not know is neutral. */
export const RESOLUTION_TONES: Record<string, 'success' | 'warn' | 'danger'> = {
  ok: 'success',
  soft: 'warn',
  low: 'danger',
};

export const EDIT_BUSY = 'The last change is still being saved. Try again in a moment.';

/** What each kind of text on a page is called; a role the screen has no word for shows as served. */
export const TEXT_LABELS: Record<string, string> = {
  title: 'Title',
  subtitle: 'Subtitle',
  chapter: 'Chapter title',
  caption: 'Caption',
  date: 'Date',
  place: 'Place',
  month: 'Month',
  weekday: 'Weekday',
  day: 'Day',
  holiday: 'Holiday',
  birthday: 'Birthday',
  file_name: 'File name',
  page_number: 'Page number',
};

/** The sentences of served warnings, each once: the same sentence is served for every page or photo
 *  it applies to, and a list of a thousand identical lines tells the person nothing more. */
export function distinctSentences(warnings: readonly { sentence: string }[]): string[] {
  return [...new Set(warnings.map((w) => w.sentence))];
}
