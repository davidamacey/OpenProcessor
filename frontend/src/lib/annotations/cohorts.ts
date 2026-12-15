/**
 * Training cohorts — a named, previewable slice of crops offered as the
 * input to a training run. Deliberately NOT a general query
 * language: the union below has exactly two arms, and the `predicate`
 * arm's operator set is closed at the four operators every existing
 * region training-candidate mode actually uses (§9.1's mode table).
 *
 * Tier 1 (`endpoint`) requires NO backend change — it is today's
 * `?mode=` call (or `GET {API_PREFIX}/crops`'s existing class-agnostic params)
 * expressed as data. Tier 2 (`predicate`) is the H5 contract offer
 * (§9.4) and is gated at runtime, exactly like the `diverse`/
 * `viz_projection` overlays in `strategies.ts`: invisible until the
 * backend says it exists.
 */

import type { WireField } from './types';

/** Placeholder set is ALLOW-LISTED, mirroring §2.9's template-string
 *  compilation. A deployment profile loaded from JSON can interpolate
 *  these and nothing else — no arbitrary expressions, no field access. */
export type CohortTemplate = string; // e.g. '{classId}', '{slotKey}'

/** Tier 1 — a call the backend already answers. */
export interface CohortEndpointQuery {
  kind: 'endpoint';
  /** Relative to API_PREFIX, joined by apiFetch — never absolute (§2.5). */
  path: CohortTemplate;
  params: Record<string, CohortTemplate | number | boolean>;
}

/** Tier 2 — a predicate the backend compiles. Requires H5. */
export type CohortOp = 'exists' | 'eq' | 'lt' | 'containsAll';

export interface CohortFilter {
  field: WireField;
  op: CohortOp;
  /** Absent for `exists`; string[] for `containsAll`. */
  value?: string | number | boolean | string[];
}

export interface CohortPredicateQuery {
  kind: 'predicate';
  filters: CohortFilter[];
  /** Always applied by the server regardless; listed for documentation
   *  parity with `_training_candidate_query`'s shared `must_not`. */
  excludeTestHoldout?: true;
}

export type CohortQuery = CohortEndpointQuery | CohortPredicateQuery;

export interface CohortSpec {
  /** Stable id. For a region training-candidate cohort this MUST equal
   *  the backend `mode` string so the call is byte-identical (§9.2.3). */
  id: string;
  label: string;
  description: string;
  query: CohortQuery;
  /**
   * Row shape the preview grid should expect. `'slot'` ⇒ rows carry the
   * slot's wire fields and render via SlotCard; `'crop'` ⇒ plain crops,
   * render via CropCard. Fixes the unconditional `<SlotCard>` at the
   * old train/+page.svelte:891.
   */
  rowKind: 'slot' | 'crop';
  /** Where a preview card click should land. Slot cohorts jump to the
   *  slot's queue tab; crop cohorts to `?tab=all`. */
  reviewTarget?: 'slotQueue' | 'all';
  /** The served size for the class (`GET /training_cohorts`); absent on a hand-declared cohort. */
  count?: number | null;
}

export interface TrainingCohortsCapability {
  /**
   * Explicit cohorts for this slot. These are REPLACEMENTS-by-id for
   * any cohort the backend serves for the class — which is how a slot keeps
   * its own hand-tuned server-side modes instead of getting the weaker
   * generic versions.
   */
  cohorts: CohortSpec[];
  /**
   * Suppress specific derived ids without declaring a replacement.
   * Escape hatch for "this slot genuinely has no meaningful X cohort."
   */
  suppressDerived?: string[];
}

/**
 * The tier-1 endpoint shapes `/train`'s `runCohortQuery` knows how
 * to answer today (§9.1's mode table), keyed by
 * a compiled query's final path segment rather than the whole path.
 *
 * Matching the last segment rather than the whole path means a
 * backend base-path rename, or a second slot's endpoint cohort under
 * another base path (e.g. a tier-2 profile's
 * `/widgets/training_candidates`), still dispatches instead of silently
 * returning `{total: 0, items: []}` — the dispatch cares only what kind
 * of endpoint a path names.
 */
export type CohortEndpointKind = 'training_candidates' | 'crops';

export function cohortEndpointKind(path: string): CohortEndpointKind | null {
  const segment = path.split('/').filter(Boolean).pop();
  if (segment === 'training_candidates') return 'training_candidates';
  if (segment === 'crops') return 'crops';
  return null;
}
