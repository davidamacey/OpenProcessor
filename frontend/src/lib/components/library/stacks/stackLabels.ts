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
