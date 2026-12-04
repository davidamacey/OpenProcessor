/**
 * What the near-duplicate screens need beside the generated wire interfaces
 * (`$contracts/ts/curationWire`): the unions their fields share, the 409 `near_dup_stale` body (an
 * error detail, not a response model) and the query parameters of the list routes.
 */
import type {
  NearDupDecisionIn,
  NearDupGroupSummary,
  NearDupLevelStatus,
  NearDupRunRequest,
} from '$contracts/ts/curationWire';

export type NearDupLevel = NearDupRunRequest['level'];
export type NearDupRunMode = NearDupRunRequest['mode'];
export type NearDupDecision = NearDupDecisionIn['decision'];
export type NearDupPurpose = NearDupGroupSummary['purpose'];
export type NearDupStaleReason = NearDupLevelStatus['stale_reasons'][number];

/** One level named by a 409 `near_dup_stale` body. */
export interface NearDupStaleLevel {
  level: NearDupLevel;
  stale_reasons: NearDupStaleReason[];
  pending_count: number;
}

export interface NearDupDecisionQuery {
  level?: NearDupLevel;
  member_id?: string;
  cursor?: string;
  limit?: number;
}

export interface NearDupGroupQuery {
  level: NearDupLevel;
  purpose?: NearDupPurpose;
  min_size?: number;
  has_holdout?: boolean;
  cursor?: string;
  limit?: number;
}
