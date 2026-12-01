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
