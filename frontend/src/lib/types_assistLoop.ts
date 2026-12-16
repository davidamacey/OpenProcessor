/**
 * Wire shapes of the auto-label loop (`{prefix}/assist/loops`). Every number,
 * decision and refusal is the server's; the views print them.
 */

export type AssistLoopStatus =
  | 'dry_run'
  | 'queued'
  | 'running'
  | 'paused'
  | 'cancelling'
  | 'completed'
  | 'completed_with_errors'
  | 'cancelled'
  | 'failed'
  | 'interrupted';

export type AssistLoopDecision =
  'pass' | 'split' | 'review_leaf' | 'review_small' | 'stale' | 'unvisited';

export interface AssistLoopRequest {
  scope: { cluster_uids: string[] | null; min_root_size: number | null };
  vlm: string | null;
  prompt_pack: string | null;
  acknowledge_external: boolean;
  seed: number;
  gate: { theta: number; alpha: number; max_dissent: number };
  recursion: { max_depth: number; branching: number; min_node_size: number };
  budget: {
    max_vlm_crops: number;
    max_vlm_requests: number | null;
    max_wall_s: number | null;
  } | null;
  audit: {
    vlm: string | null;
    acknowledge_external: boolean;
    rate: number;
    min_per_batch: number;
    max_crops: number;
    floor: number;
    on_fail: 'pause' | 'rollback';
  };
  on_budget: 'pause' | 'complete';
  vlm_concurrency: number;
  node_concurrency: number;
  dry_run: boolean;
}

export interface LoopVlmPin {
  name: string | null;
  revision: number | null;
  model: string | null;
}

export interface LoopRequiredSample {
  n_members: number;
  required_by_dissent: number[];
}

export interface LoopPlan {
  roots: number;
  eligible_items: number;
  required_sample_table: LoopRequiredSample[];
  estimated_vlm_crops_root_level: number;
  estimated_vlm_requests_root_level: number;
  fits_budget: boolean | null;
}

export interface LoopUnitBudget {
  limit: number | null;
  spent: number;
  reserved: number;
}

export interface LoopPoolBudget {
  max_crops: number;
  max_requests: number;
  crops_spent: number;
  crops_reserved: number;
  requests_spent: number;
  requests_reserved: number;
  prompt_tokens?: LoopUnitBudget | null;
  completion_tokens?: LoopUnitBudget | null;
}

/** Why a loop is paused; the server names it. */
export type AssistLoopPauseReason =
  'user' | 'audit' | 'budget' | 'project_paused' | 'vlm_unavailable';

/** What may be done with the loop now. The backend decides; the buttons print it. */
export interface AssistLoopControl {
  state:
    | 'queued'
    | 'running'
    | 'pausing'
    | 'paused'
    | 'cancelling'
    | 'completed'
    | 'completed_with_errors'
    | 'failed'
    | 'cancelled'
    | 'interrupted';
  can_pause: boolean;
  can_resume: boolean;
  can_cancel: boolean;
  can_edit_budget: boolean;
  can_rollback: boolean;
  resume_blocked_reason?: 'project_paused' | 'vlm_unavailable' | null;
}

export interface LoopBudgetLimit {
  pool: 'vlm' | 'audit';
  unit: 'crops' | 'requests' | 'prompt_tokens' | 'completion_tokens' | 'wall_s';
  limit_value: number | null;
}

export interface LoopLevel {
  level: number;
  nodes: number;
  passed: number;
  split: number;
  review_leaf: number;
  review_small: number;
  stale: number;
  unvisited: number;
  items_propagated: number;
  items_direct: number;
  crops_spent: number;
}

export interface LoopTotals {
  items_propagated: number;
  items_direct: number;
  clusters_left_for_review: number;
  items_left_for_review: number;
  skipped: Record<string, number>;
}

export interface LoopAuditView {
  status: string;
  sampled: number;
  agreed: number;
  agreement: number | null;
  lower_bound: number | null;
  crops_spent: number;
}

export interface AssistLoopState {
  loop_id: string | null;
  status: AssistLoopStatus;
  stop_reason: string | null;
  pause_reason: AssistLoopPauseReason | null;
  /** Absent on a dry run. */
  control?: AssistLoopControl | null;
  iteration?: number;
  slices?: number;
  created_at: string | null;
  started_at: string | null;
  finished_at: string | null;
  updated_at: string | null;
  error: string | null;
  request: AssistLoopRequest;
  pinned: {
    vlm: LoopVlmPin;
    prompt_pack: { name: string | null; revision: number | null };
    audit_vlm: LoopVlmPin | null;
  };
  plan: LoopPlan;
  partition: {
    kind: string;
    digest: string;
    snapshot_at: string;
    roots: number;
    eligible_items: number;
  } | null;
  budget: {
    vlm: LoopPoolBudget;
    audit: LoopPoolBudget | null;
    wall_s: number;
    max_wall_s?: number | null;
    usage_missing?: number;
  } | null;
  levels: LoopLevel[];
  totals: LoopTotals | null;
  audit: LoopAuditView | null;
}

export interface LoopNode {
  path: string;
  level: number;
  parent: string | null;
  n: number;
  sampled: number;
  answered: number;
  decision: AssistLoopDecision | null;
  reason: string | null;
  reason_message: string | null;
  class_name: string | null;
  agree: number | null;
  bound: number | null;
  distribution: { class_name: string; votes: number }[];
  new_class_proposals: { name: string; votes: number }[];
  items_propagated: number;
}

export interface LoopNodePage {
  nodes: LoopNode[];
  next_cursor: string | null;
}

export interface LoopMembersPage {
  crop_ids: string[];
  /** The served thumbnail of each `crop_ids` entry, in order, with its `c` cache key; null for an item that is gone. */
  thumbnail_urls: (string | null)[];
  next_cursor: string | null;
}

export interface LoopRollbackResponse {
  dry_run: boolean;
  matched: number;
  restored: number;
  kept_changed: number;
}

/** The worker owns the loop (or is stopping it) in these: poll until it leaves them. */
export const LIVE_LOOP_STATUSES: AssistLoopStatus[] = ['queued', 'running', 'cancelling'];

/** The two review queues of `GET .../assist/loops/{loop_id}/review`. */
export const REVIEW_QUEUES = ['verify', 'blind_audit'] as const;
export type ReviewQueue = (typeof REVIEW_QUEUES)[number];

export const REVIEW_DECISIONS = ['accept', 'correct', 'reject', 'skip'] as const;
export type ReviewDecision = (typeof REVIEW_DECISIONS)[number];

export const REVIEW_STATUSES = ['recorded', 'repeated', 'refused'] as const;
export type ReviewStatus = (typeof REVIEW_STATUSES)[number];

export const REVIEW_REFUSALS = [
  'item_locked',
  'not_a_label_of_this_loop',
  'class_not_in_registry',
] as const;
export type ReviewRefusal = (typeof REVIEW_REFUSALS)[number];

/** The server's caps on one decision batch (pinned to the contract by assistLoopContract.test.ts). */
export const MAX_REVIEW_DECISIONS = 200;
export const MAX_ACTIVE_MS = 600_000;

export interface ReviewItem {
  crop_id: string;
  thumbnail_url: string | null;
  /** Always null in the blind audit, which never shows the class. */
  proposed_class_name: string | null;
  source: string | null;
  /** Sent back unchanged with the decision. */
  served_at: string;
}

export interface ReviewQueueSizes {
  verify: number;
  blind_audit: number;
}

export interface ReviewPage {
  queue: ReviewQueue;
  items: ReviewItem[];
  next_cursor: string | null;
  /** First page only. */
  pending: ReviewQueueSizes | null;
}

export interface ReviewDecisionIn {
  item_id: string;
  queue: ReviewQueue;
  decision: ReviewDecision;
  class_name: string | null;
  served_at: string;
  active_ms: number | null;
}

export interface ReviewDecisionResult {
  item_id: string;
  queue: ReviewQueue;
  status: ReviewStatus;
  reason: ReviewRefusal | null;
  decision: ReviewDecision | null;
  class_name: string | null;
}

export interface ReviewAnswer {
  results: ReviewDecisionResult[];
  op_id: string | null;
  recorded: number;
  repeated: number;
  refused: number;
}

export interface PrecisionVsHuman {
  n: number;
  agreed: number;
  estimate: number;
  wilson_low: number;
  wilson_high: number;
}

export interface AssistLoopMetrics {
  items_labeled: number;
  labels_per_hour: number | null;
  vlm_crops_per_labeled_item: number | null;
  audit_agreement: number | null;
  precision_vs_human: PrecisionVsHuman | null;
  review_minutes_per_100_labels: number | null;
  reviewed_items: number;
}
