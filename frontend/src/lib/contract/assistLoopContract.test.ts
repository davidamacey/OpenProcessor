/**
 * `types_assistLoop.ts` vs the generated OpenAPI. Each wire interface has a key map that is
 * compile-time exact against it (`satisfies Record<keyof T, true>`) and is compared at run time
 * with the schema's properties, so a renamed or dropped field on either side fails here. The
 * review enums and the batch caps are pinned to the contract too.
 */
import { describe, expect, it } from 'vitest';
import spec from '$contracts/openapi/curation.json';
import {
  MAX_ACTIVE_MS,
  MAX_REVIEW_DECISIONS,
  REVIEW_DECISIONS,
  REVIEW_QUEUES,
  REVIEW_REFUSALS,
  REVIEW_STATUSES,
} from '$lib/types_assistLoop';
import type * as T from '$lib/types_assistLoop';

type Prop = { enum?: string[]; anyOf?: Prop[]; maximum?: number; maxItems?: number };
type Schema = { properties?: Record<string, Prop> };
type Op = { parameters?: { name: string; in: string }[] };
type Spec = {
  components: { schemas: Record<string, Schema> };
  paths: Record<string, Record<string, Op>>;
};
const S = spec as unknown as Spec;

const keys = <K extends string>(o: Record<K, true>) => Object.keys(o).sort();

function props(name: string): Record<string, Prop> {
  const p = S.components.schemas[name]?.properties;
  if (!p) throw new Error(`schema not found: ${name}`);
  return p;
}
const wire = (name: string) => Object.keys(props(name)).sort();

function enumOf(p: Prop | undefined): string[] {
  if (p?.enum) return [...p.enum];
  for (const b of p?.anyOf ?? []) if (b.enum) return [...b.enum];
  throw new Error('no enum on property');
}

const PINNED: Record<string, string[]> = {
  AssistLoopState: keys<keyof T.AssistLoopState & string>({
    audit: true,
    budget: true,
    control: true,
    created_at: true,
    error: true,
    finished_at: true,
    iteration: true,
    levels: true,
    loop_id: true,
    partition: true,
    pause_reason: true,
    pinned: true,
    plan: true,
    request: true,
    slices: true,
    started_at: true,
    status: true,
    stop_reason: true,
    totals: true,
    updated_at: true,
  } satisfies Record<keyof T.AssistLoopState, true>),
  AssistLoopControl: keys<keyof T.AssistLoopControl & string>({
    can_cancel: true,
    can_edit_budget: true,
    can_pause: true,
    can_resume: true,
    can_rollback: true,
    resume_blocked_reason: true,
    state: true,
  } satisfies Record<keyof T.AssistLoopControl, true>),
  LoopVlmPin: keys<keyof T.LoopVlmPin & string>({
    model: true,
    name: true,
    revision: true,
  } satisfies Record<keyof T.LoopVlmPin, true>),
  LoopRequiredSample: keys<keyof T.LoopRequiredSample & string>({
    n_members: true,
    required_by_dissent: true,
  } satisfies Record<keyof T.LoopRequiredSample, true>),
  LoopPlan: keys<keyof T.LoopPlan & string>({
    eligible_items: true,
    estimated_vlm_crops_root_level: true,
    estimated_vlm_requests_root_level: true,
    fits_budget: true,
    required_sample_table: true,
    roots: true,
  } satisfies Record<keyof T.LoopPlan, true>),
  LoopUnitBudget: keys<keyof T.LoopUnitBudget & string>({
    limit: true,
    reserved: true,
    spent: true,
  } satisfies Record<keyof T.LoopUnitBudget, true>),
  LoopPoolBudget: keys<keyof T.LoopPoolBudget & string>({
    completion_tokens: true,
    crops_reserved: true,
    crops_spent: true,
    max_crops: true,
    max_requests: true,
    prompt_tokens: true,
    requests_reserved: true,
    requests_spent: true,
  } satisfies Record<keyof T.LoopPoolBudget, true>),
  LoopBudgetLimit: keys<keyof T.LoopBudgetLimit & string>({
    limit_value: true,
    pool: true,
    unit: true,
  } satisfies Record<keyof T.LoopBudgetLimit, true>),
  LoopLevel: keys<keyof T.LoopLevel & string>({
    crops_spent: true,
    items_direct: true,
    items_propagated: true,
    level: true,
    nodes: true,
    passed: true,
    review_leaf: true,
    review_small: true,
    split: true,
    stale: true,
    unvisited: true,
  } satisfies Record<keyof T.LoopLevel, true>),
  LoopTotals: keys<keyof T.LoopTotals & string>({
    clusters_left_for_review: true,
    items_direct: true,
    items_left_for_review: true,
    items_propagated: true,
    skipped: true,
  } satisfies Record<keyof T.LoopTotals, true>),
  LoopAuditView: keys<keyof T.LoopAuditView & string>({
    agreed: true,
    agreement: true,
    crops_spent: true,
    lower_bound: true,
    sampled: true,
    status: true,
  } satisfies Record<keyof T.LoopAuditView, true>),
  LoopNode: keys<keyof T.LoopNode & string>({
    agree: true,
    answered: true,
    bound: true,
    class_name: true,
    decision: true,
    distribution: true,
    items_propagated: true,
    level: true,
    n: true,
    new_class_proposals: true,
    parent: true,
    path: true,
    reason: true,
    reason_message: true,
    sampled: true,
  } satisfies Record<keyof T.LoopNode, true>),
  LoopNodePage: keys<keyof T.LoopNodePage & string>({
    next_cursor: true,
    nodes: true,
  } satisfies Record<keyof T.LoopNodePage, true>),
  LoopMembersPage: keys<keyof T.LoopMembersPage & string>({
    crop_ids: true,
    next_cursor: true,
    thumbnail_urls: true,
  } satisfies Record<keyof T.LoopMembersPage, true>),
  LoopRollbackResponse: keys<keyof T.LoopRollbackResponse & string>({
    dry_run: true,
    kept_changed: true,
    matched: true,
    restored: true,
  } satisfies Record<keyof T.LoopRollbackResponse, true>),
  ReviewItem: keys<keyof T.ReviewItem & string>({
    crop_id: true,
    proposed_class_name: true,
    served_at: true,
    source: true,
    thumbnail_url: true,
  } satisfies Record<keyof T.ReviewItem, true>),
  ReviewQueueSizes: keys<keyof T.ReviewQueueSizes & string>({
    blind_audit: true,
    verify: true,
  } satisfies Record<keyof T.ReviewQueueSizes, true>),
  ReviewPage: keys<keyof T.ReviewPage & string>({
    items: true,
    next_cursor: true,
    pending: true,
    queue: true,
  } satisfies Record<keyof T.ReviewPage, true>),
  ReviewDecisionIn: keys<keyof T.ReviewDecisionIn & string>({
    active_ms: true,
    class_name: true,
    decision: true,
    item_id: true,
    queue: true,
    served_at: true,
  } satisfies Record<keyof T.ReviewDecisionIn, true>),
  ReviewDecisionResult: keys<keyof T.ReviewDecisionResult & string>({
    class_name: true,
    decision: true,
    item_id: true,
    queue: true,
    reason: true,
    status: true,
  } satisfies Record<keyof T.ReviewDecisionResult, true>),
  ReviewAnswer: keys<keyof T.ReviewAnswer & string>({
    op_id: true,
    recorded: true,
    refused: true,
    repeated: true,
    results: true,
  } satisfies Record<keyof T.ReviewAnswer, true>),
  PrecisionVsHuman: keys<keyof T.PrecisionVsHuman & string>({
    agreed: true,
    estimate: true,
    n: true,
    wilson_high: true,
    wilson_low: true,
  } satisfies Record<keyof T.PrecisionVsHuman, true>),
  AssistLoopMetrics: keys<keyof T.AssistLoopMetrics & string>({
    audit_agreement: true,
    items_labeled: true,
    labels_per_hour: true,
    precision_vs_human: true,
    review_minutes_per_100_labels: true,
    reviewed_items: true,
    vlm_crops_per_labeled_item: true,
  } satisfies Record<keyof T.AssistLoopMetrics, true>),
};

describe('assist-loop wire types equal the contract schemas', () => {
  for (const [name, pinned] of Object.entries(PINNED)) {
    it(name, () => expect(pinned).toEqual(wire(name)));
  }
});

describe('review vocabulary and caps equal the contract', () => {
  it('queues, decisions, statuses and refusals', () => {
    const q = props('ReviewDecisionIn').queue;
    expect([...REVIEW_QUEUES].sort()).toEqual(enumOf(q).sort());
    expect(enumOf(props('ReviewPage').queue).sort()).toEqual([...REVIEW_QUEUES].sort());
    expect([...REVIEW_DECISIONS].sort()).toEqual(
      enumOf(props('ReviewDecisionIn').decision).sort(),
    );
    expect([...REVIEW_STATUSES].sort()).toEqual(
      enumOf(props('ReviewDecisionResult').status).sort(),
    );
    expect([...REVIEW_REFUSALS].sort()).toEqual(
      enumOf(props('ReviewDecisionResult').reason).sort(),
    );
  });

  it('the active_ms and batch caps', () => {
    const ms = props('ReviewDecisionIn').active_ms?.anyOf?.find((b) => b.maximum);
    expect(MAX_ACTIVE_MS).toBe(ms?.maximum);
    expect(MAX_REVIEW_DECISIONS).toBe(props('ReviewDecisionBody').decisions?.maxItems);
  });
});

describe('the routes the client calls exist', () => {
  const base = '/curation/projects/{project}/assist/loops/{loop_id}';
  it.each([
    [`${base}/review`, 'get'],
    [`${base}/review`, 'post'],
    [`${base}/metrics`, 'get'],
  ])('%s %s', (path, method) => {
    expect(S.paths[path]?.[method]).toBeDefined();
  });

  it('the review page takes queue, cursor and limit', () => {
    const names = S.paths[`${base}/review`]?.get?.parameters?.map((p) => p.name) ?? [];
    expect(names).toEqual(expect.arrayContaining(['queue', 'cursor', 'limit']));
  });
});
