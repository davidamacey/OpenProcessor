/**
 * The words of the stack and culling screens for the wire's fixed choices. The wire serves the
 * choice (`top_source`, `suggest`, `accept`, `quality`); a sentence about a photo or a count is
 * always the server's.
 */

/** Who chose the top photo of a stack (`Stack.top_source`). */
export const TOP_SOURCE_LABEL: Record<string, string> = {
  human: 'Top photo chosen by you',
  auto: 'Top photo chosen automatically',
};

/** What culling suggests for a photo (`CullingSuggestion.suggest`). */
export const SUGGEST_LABEL: Record<string, string> = {
  pick: 'Suggested pick',
  reject: 'Suggested reject',
};

/** What an apply writes (`CullingApplyRequest.accept`). */
export const ACCEPT_OPTIONS = [
  { value: 'both', label: 'Picks and rejects' },
  { value: 'pick', label: 'Picks only' },
  { value: 'reject', label: 'Rejects only' },
] as const;

/** The suggestions a mark covers for the chosen kind, with whether the served count is only the
 *  least there are (`CullingCounts` carries the cap per kind). */
export function markCount(
  counts: { pick: number; reject: number; pick_capped: boolean; reject_capped: boolean },
  accept: string,
): { n: number; capped: boolean } {
  const pick = accept === 'reject' ? null : counts.pick;
  const reject = accept === 'pick' ? null : counts.reject;
  return {
    n: (pick ?? 0) + (reject ?? 0),
    capped:
      (pick !== null && counts.pick_capped) || (reject !== null && counts.reject_capped),
  };
}
