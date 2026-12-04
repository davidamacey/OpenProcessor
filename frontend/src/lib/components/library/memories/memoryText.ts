/** Presentational text for a memory's served facts. */
import { formatDayRange } from '$lib/format/date';
import { plural } from '$lib/format/plural';

/** "Jun 10, 2026", or "Jun 10 – 14, 2026" for a span, in the person's locale; without the year
 *  when the period recurs each year. */
export function periodText(start: string, end: string, recurring = false): string {
  return formatDayRange(start, end, undefined, !recurring);
}

/** The line under a memory's title: when it was and how many photos it holds. */
function cardDetail(card: {
  period_start: string;
  period_end: string;
  photo_count: number;
  recurring: boolean;
}): string {
  // A no-break space keeps "photos" with its number when the line wraps.
  return `${periodText(card.period_start, card.period_end, card.recurring)}, ${plural(card.photo_count, 'photo').replace(' ', '\u00a0')}`;
}

/** "1 year ago", "3 years ago" for a featured photo. */
export function yearsAgo(n: number): string {
  return `${plural(n, 'year')} ago`;
}

/** The served subtitle (which years, how many days) before the dates and count, as the card and
 *  the page both print it; the dates are left out when the title already holds them. */
export function memoryLine(memory: {
  title?: string;
  subtitle: string | null;
  period_start: string;
  period_end: string;
  photo_count: number;
  recurring: boolean;
}): string {
  // A title that already names the date ("December 22, 2020", "All of December 2020") is the date
  // once: the line then holds the count alone.
  if (!memory.subtitle && memory.title?.includes(memory.period_start.slice(0, 4))) {
    return plural(memory.photo_count, 'photo');
  }
  return [memory.subtitle, cardDetail(memory)].filter(Boolean).join(', ');
}
