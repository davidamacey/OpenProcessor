/**
 * The second a video's player opens at. The second of the search hit that was pressed (the
 * moment its tile showed) wins; a video opened some other way from a search opens at the best
 * moment the server lists. Nothing is chosen here beyond that order.
 */
export function momentToOpenAt(hit: number | null, best: number | null): number | null {
  return hit ?? best;
}
