/** Presentational text for a memory's served facts. */
import { formatDateOnly } from '$lib/format/date';
import { plural } from '$lib/format/plural';

/** "6/10/2026", or "6/10/2026 to 6/14/2026" for a span. */
export function periodText(start: string, end: string): string {
  const a = formatDateOnly(start);
  return start === end ? a : `${a} to ${formatDateOnly(end)}`;
}

/** The line under a memory's title: when it was and how many photos it holds. */
function cardDetail(card: {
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

/** The served subtitle (which years, how many days) before the dates and count, as the card and
 *  the page both print it. */
export function memoryLine(memory: {
  subtitle: string | null;
  period_start: string;
  period_end: string;
  photo_count: number;
}): string {
  return [memory.subtitle, cardDetail(memory)].filter(Boolean).join(', ');
}
