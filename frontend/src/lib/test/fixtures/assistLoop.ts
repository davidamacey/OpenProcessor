/** Served-shaped auto-label loop states for the controller and component tests. */
import type { AssistLoopDeps } from '$lib/assistLoop/assistLoopController.svelte';
import type { AssistLoopReviewDeps } from '$lib/assistLoop/assistLoopReview.svelte';
import type {
  AssistLoopControl,
  AssistLoopMetrics,
  AssistLoopRequest,
  AssistLoopState,
  LoopNode,
  ReviewAnswer,
  ReviewDecisionIn,
  ReviewItem,
  ReviewPage,
  ReviewQueue,
} from '$lib/types_assistLoop';

export const LOOP_REQUEST: AssistLoopRequest = {
  scope: { cluster_uids: null, min_root_size: 40 },
  vlm: null,
  prompt_pack: null,
  acknowledge_external: false,
  seed: 0,
  gate: { theta: 0.9, alpha: 0.05, max_dissent: 1 },
  recursion: { max_depth: 3, branching: 4, min_node_size: 40 },
  budget: { max_vlm_crops: 2000, max_vlm_requests: null, max_wall_s: null },
  audit: {
    vlm: null,
    acknowledge_external: false,
    rate: 0.01,
    min_per_batch: 30,
    max_crops: 500,
    floor: 0.85,
    on_fail: 'pause',
  },
  on_budget: 'pause',
  vlm_concurrency: 16,
  node_concurrency: 8,
  dry_run: false,
};

/** The control block as src/domain/assist_loop_control.py serves it (tests mirror the table). */
export function loopControl(
  status: AssistLoopState['status'],
  over: Partial<AssistLoopControl> = {},
): AssistLoopControl {
  const state = over.state ?? (status === 'dry_run' ? 'queued' : status);
  const live = state === 'queued' || state === 'running' || state === 'pausing';
  const resumable = state === 'paused' || state === 'interrupted';
  const stopped =
    resumable ||
    ['completed', 'completed_with_errors', 'failed', 'cancelled'].includes(state);
  return {
    state,
    can_pause: state === 'queued' || state === 'running',
    can_resume: resumable,
    can_cancel: live || resumable,
    can_edit_budget: live || state === 'paused',
    can_rollback: stopped,
    resume_blocked_reason: null,
    ...over,
  };
}

export function loopState(
  status: AssistLoopState['status'],
  over: Partial<AssistLoopState> = {},
): AssistLoopState {
  const started = status !== 'dry_run';
  return {
    loop_id: started ? 'loop_abc123' : null,
    status,
    stop_reason: null,
    pause_reason: null,
    created_at: '2026-10-29T10:00:00+00:00',
    started_at: started ? '2026-10-29T10:00:05+00:00' : null,
    finished_at: null,
    updated_at: null,
    error: null,
    request: { ...LOOP_REQUEST, dry_run: status === 'dry_run' },
    pinned: {
      vlm: { name: 'local_vlm', revision: 3, model: 'qwen3-vl-4b' },
      prompt_pack: { name: 'default', revision: 1 },
      audit_vlm: null,
    },
    plan: {
      roots: 12,
      eligible_items: 3400,
      required_sample_table: [
        { n_members: 300, required_by_dissent: [32, 49] },
        { n_members: 80, required_by_dissent: [25, 40] },
      ],
      estimated_vlm_crops_root_level: 380,
      estimated_vlm_requests_root_level: 95,
      fits_budget: true,
    },
    partition: null,
    budget: started
      ? {
          vlm: {
            max_crops: 2000,
            max_requests: 600,
            crops_spent: 500,
            crops_reserved: 8,
            requests_spent: 130,
            requests_reserved: 2,
          },
          audit: null,
          wall_s: 75,
        }
      : null,
    levels: started
      ? [
          {
            level: 0,
            nodes: 12,
            passed: 7,
            split: 5,
            review_leaf: 0,
            review_small: 0,
            stale: 0,
            unvisited: 0,
            items_propagated: 2100,
            items_direct: 224,
            crops_spent: 400,
          },
        ]
      : [],
    totals: started
      ? {
          items_propagated: 2100,
          items_direct: 224,
          clusters_left_for_review: 1,
          items_left_for_review: 90,
          skipped: { dissent: 0, drifted: 3, locked: 12 },
        }
      : null,
    control: started ? loopControl(status) : null,
    audit: started
      ? {
          status: 'off',
          sampled: 0,
          agreed: 0,
          agreement: null,
          lower_bound: null,
          crops_spent: 0,
        }
      : null,
    ...over,
  };
}

export function loopNode(over: Partial<LoopNode> = {}): LoopNode {
  return {
    path: 'r10001',
    level: 0,
    parent: null,
    n: 300,
    sampled: 33,
    answered: 33,
    decision: 'pass',
    reason: null,
    reason_message: null,
    class_name: 'widget_a',
    agree: 33,
    bound: 0.913,
    distribution: [{ class_name: 'widget_a', votes: 33 }],
    new_class_proposals: [],
    items_propagated: 267,
    ...over,
  };
}

/** Deps that answer from the given state; every call is a vi.fn-compatible plain function. */
export function loopDeps(over: Partial<AssistLoopDeps> = {}): AssistLoopDeps {
  const state = loopState('completed');
  return {
    create: async (body) => loopState(body.dry_run ? 'dry_run' : 'queued'),
    list: async () => ({ loops: [state] }),
    get: async () => state,
    nodes: async () => ({ nodes: [loopNode()], next_cursor: null }),
    members: async () => ({
      crop_ids: ['c1', 'c2'],
      thumbnail_urls: [
        '/p/crops/c1/thumbnail?v=1&c=aaaaaaaaaaaa',
        '/p/crops/c2/thumbnail?v=2&c=aaaaaaaaaaaa',
      ],
      next_cursor: null,
    }),
    cancel: async () => loopState('cancelled'),
    pause: async () => loopState('paused', { pause_reason: 'user' }),
    editBudget: async () => loopState('running'),
    resume: async () => loopState('queued'),
    rollback: async (_id, body) => ({
      dry_run: body.dry_run,
      matched: 267,
      restored: 260,
      kept_changed: 7,
    }),
    metrics: async () => loopMetrics(),
    review: async (_id, queue) => reviewPage(queue, []),
    debounceMs: 0,
    pollMs: 5,
    ...over,
  };
}

export function loopMetrics(over: Partial<AssistLoopMetrics> = {}): AssistLoopMetrics {
  return {
    items_labeled: 1200,
    labels_per_hour: 840.5,
    vlm_crops_per_labeled_item: 0.12,
    audit_agreement: 0.97,
    precision_vs_human: {
      n: 40,
      agreed: 38,
      estimate: 0.95,
      wilson_low: 0.84,
      wilson_high: 0.99,
    },
    review_minutes_per_100_labels: 3.2,
    reviewed_items: 60,
    ...over,
  };
}

export function reviewItem(id: string, over: Partial<ReviewItem> = {}): ReviewItem {
  return {
    crop_id: id,
    thumbnail_url: `/p/crops/${id}/thumbnail?v=1&c=aaaaaaaaaaaa`,
    proposed_class_name: 'widget_a',
    source: 'propagated',
    served_at: '2026-12-16T10:00:00Z',
    ...over,
  };
}

export function reviewPage(
  queue: ReviewQueue,
  items: ReviewItem[],
  over: Partial<ReviewPage> = {},
): ReviewPage {
  return {
    queue,
    items,
    next_cursor: null,
    pending: { verify: items.length, blind_audit: 30 },
    ...over,
  };
}

/** An answer that records every decision as sent. */
export function recordedAnswer(decisions: ReviewDecisionIn[]): ReviewAnswer {
  return {
    results: decisions.map((d) => ({
      item_id: d.item_id,
      queue: d.queue,
      status: 'recorded',
      reason: null,
      decision: d.decision,
      class_name: d.class_name,
    })),
    op_id: 'op1',
    recorded: decisions.length,
    repeated: 0,
    refused: 0,
  };
}

export function reviewDeps(
  over: Partial<AssistLoopReviewDeps> = {},
): AssistLoopReviewDeps {
  return {
    page: async (_id, queue) => reviewPage(queue, [reviewItem('c1'), reviewItem('c2')]),
    decide: async (_id, decisions) => recordedAnswer(decisions),
    classes: async () => ({
      classes: [
        { id: 1, name: 'widget_a', deprecated: false },
        { id: 2, name: 'widget_b', deprecated: false },
        { id: 3, name: 'old', deprecated: true },
      ],
    }),
    now: () => 0,
    batchSize: 2,
    ...over,
  } as AssistLoopReviewDeps;
}
