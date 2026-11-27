/** Presentational text for a memory's served facts. */
import { formatDateOnly } from '$lib/format/date';
import { plural } from '$lib/format/plural';

/** "6/10/2026", or "6/10/2026 to 6/14/2026" for a span. */
export function periodText(start: string, end: string): string {
  const a = formatDateOnly(start);
  return start === end ? a : `${a} to ${formatDateOnly(end)}`;
}

/** The line under a memory's title: when it was and how many photos it holds. */
export function cardDetail(card: {
  period_start: string;
  period_end: string;
  photo_count: number;
}): string {
  // A no-break space keeps "photos" with its number when the line wraps.
  return `${periodText(card.period_start, card.period_end)}, ${plural(card.photo_count, 'photo').replace(' ', '\u00a0')}`;
}

/** "1 year ago", "3 years ago" for a featured photo. */
export function yearsAgo(n: number): string {
  return `${plural(n, 'year')} ago`;
}
