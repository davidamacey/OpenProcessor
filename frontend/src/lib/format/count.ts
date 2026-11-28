/**
 * OpenProcessor 4c9499a: several export-status fields (`object_count`,
 * `split_object_counts`, `images_with_unlabeled_items`, …) are `null` on
 * an export written before the backend recorded them — genuinely
 * "unknown", not zero. Rendering `0` there would claim something false
 * (e.g. "0 objects" on an export that has objects, just didn't record
 * the count). Every render site for one of these fields must go through
 * this instead of a bare `.toLocaleString()`.
 */
export function formatCount(n: number | null | undefined): string {
  return n == null ? '—' : n.toLocaleString();
}

/**
 * A list total as the person reads it: the exact count, "10,000+" when the server stopped
 * counting at its cap (`total` then is the cap), "many" when the count did not finish in time.
 */
export function formatTotal(total: number, capped: boolean, unknown: boolean): string {
  if (unknown) return 'many';
  return capped ? `${total.toLocaleString()}+` : total.toLocaleString();
}

/**
 * The same where the count may not have finished (`unknown`): "— photos", never "0 photos".
 */
export function pluralOrUnknown(
  total: number,
  capped: boolean,
  unknown: boolean,
  singular: string,
  pluralForm = `${singular}s`,
): string {
  return unknown ? `— ${pluralForm}` : pluralTotal(total, capped, singular, pluralForm);
}

/** "1,204 photos", "10,000+ photos" (a capped count is always plural), "1 photo". */
export function pluralTotal(
  total: number,
  capped: boolean,
  singular: string,
  pluralForm = `${singular}s`,
): string {
  return `${formatTotal(total, capped, false)} ${!capped && total === 1 ? singular : pluralForm}`;
}

/** How much of a paged list is on screen: "48 of 268", "48 of 10,000+", or just "48" when the
 *  server did not finish counting. */
export function shownOfTotal(
  shown: number,
  total: number,
  capped: boolean,
  unknown: boolean,
): string {
  const have = shown.toLocaleString();
  return unknown ? have : `${have} of ${formatTotal(total, capped, false)}`;
}
