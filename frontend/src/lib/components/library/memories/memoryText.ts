/** Presentational text for a memory's served facts. */
import { formatDayRange } from '$lib/format/date';
import { plural } from '$lib/format/plural';

/** "Jun 10, 2026", or "Jun 10 – 14, 2026" for a span, in the person's locale. */
export function periodText(start: string, end: string): string {
  return formatDayRange(start, end);
}

/** The line under a memory's title: when it was and how many photos it holds. */
export function cardDetail(card: {
  period_start: string;
  period_end: string;
  photo_count: number;
}): string {
  return `${periodText(card.period_start, card.period_end)}, ${plural(card.photo_count, 'photo')}`;
}

/** "1 year ago", "3 years ago" for a featured photo. */
export function yearsAgo(n: number): string {
  return `${plural(n, 'year')} ago`;
}
