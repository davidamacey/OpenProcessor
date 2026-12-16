import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount, type Component } from 'svelte';
import { AssistLoopController } from '$lib/assistLoop/assistLoopController.svelte';
import { AssistLoopReviewController } from '$lib/assistLoop/assistLoopReview.svelte';
import type { ReviewDecisionIn } from '$lib/types_assistLoop';
import {
  loopDeps,
  loopMetrics,
  loopState,
  recordedAnswer,
  reviewDeps,
  reviewItem,
  reviewPage,
} from '$lib/test/fixtures/assistLoop';
import { stubSentinels } from '$lib/test/sentinel';
import AssistLoopReview from '$components/assistLoop/AssistLoopReview.svelte';
import AssistLoopMetrics from '$components/assistLoop/AssistLoopMetrics.svelte';
import AssistLoopRun from '$components/assistLoop/AssistLoopRun.svelte';

stubSentinels();

let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | undefined;
let ctl: AssistLoopController;

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  ctl?.dispose();
  target?.remove();
});

const q = (id: string) =>
  target.querySelector(`[data-testid="${id}"]`) as HTMLElement | null;
function mountInto(comp: unknown, props: Record<string, unknown>) {
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(comp as Component<Record<string, unknown>>, { target, props });
  flushSync();
}

describe('AssistLoopReview', () => {
  it('never shows a class in the blind audit, even if the page carried one', async () => {
    ctl = new AssistLoopController(loopDeps());
    const leaky = reviewPage('blind_audit', [
      reviewItem('c1', { proposed_class_name: 'widget_a' }),
    ]);
    const rc = new AssistLoopReviewController(
      'L1',
      'blind_audit',
      reviewDeps({ page: async () => leaky }),
    );
    mountInto(AssistLoopReview, {
      ctl,
      loopId: 'L1',
      onclose: () => {},
      makeReview: () => rc,
    });
    await vi.waitFor(() => {
      flushSync();
      expect(q('review-card')).not.toBeNull();
    });
    expect(q('review-proposed')).toBeNull();
    expect(target.textContent).not.toContain('widget_a');
    expect(q('review-accept')).toBeNull();
  });

  it('shows the proposed class for verify and sends Accept with served_at', async () => {
    ctl = new AssistLoopController(loopDeps());
    const decide = vi.fn(async (_id: string, d: ReviewDecisionIn[]) => recordedAnswer(d));
    const rc = new AssistLoopReviewController(
      'L1',
      'verify',
      reviewDeps({ decide, batchSize: 1 }),
    );
    mountInto(AssistLoopReview, {
      ctl,
      loopId: 'L1',
      onclose: () => {},
      makeReview: () => rc,
    });
    await vi.waitFor(() => {
      flushSync();
      expect(q('review-proposed')?.textContent).toContain('widget_a');
    });
    q('review-accept')!.click();
    await vi.waitFor(() => expect(decide).toHaveBeenCalled());
    expect(decide.mock.calls[0]![1][0]).toMatchObject({
      item_id: 'c1',
      decision: 'accept',
      served_at: '2026-12-16T10:00:00Z',
    });
  });

  it('shows the item_locked sentence and leaves the count alone', async () => {
    ctl = new AssistLoopController(loopDeps());
    const decide = vi.fn(async (_id: string, d: ReviewDecisionIn[]) => ({
      ...recordedAnswer(d),
      results: [
        {
          item_id: 'c1',
          queue: 'verify' as const,
          status: 'refused' as const,
          reason: 'item_locked' as const,
          decision: null,
          class_name: null,
        },
      ],
      recorded: 0,
      refused: 1,
    }));
    const rc = new AssistLoopReviewController(
      'L1',
      'verify',
      reviewDeps({ decide, batchSize: 1 }),
    );
    mountInto(AssistLoopReview, {
      ctl,
      loopId: 'L1',
      onclose: () => {},
      makeReview: () => rc,
    });
    await vi.waitFor(() => {
      flushSync();
      expect(q('review-accept')).not.toBeNull();
    });
    q('review-accept')!.click();
    await vi.waitFor(() => {
      flushSync();
      expect(q('review-refusals')?.textContent).toContain('owns this item');
    });
    expect(q('review-count')?.textContent).toContain('0 answers recorded');
  });
});

describe('AssistLoopMetrics', () => {
  it('says not measured yet for null and shows the Wilson range when set', () => {
    mountInto(AssistLoopMetrics, {
      metrics: loopMetrics({ labels_per_hour: null, precision_vs_human: null }),
    });
    expect(q('metric-labels-per-hour')?.textContent).toContain('not measured yet');
    expect(q('metric-precision')?.textContent).toContain('not measured yet');
    unmount(instance!);
    target.remove();
    mountInto(AssistLoopMetrics, { metrics: loopMetrics() });
    expect(q('metric-precision-range')?.textContent).toMatch(
      /84\.0 percent to\s+99\.0 percent/,
    );
    expect(q('metric-labels-per-hour')?.textContent).not.toContain('not measured');
  });
});

describe('AssistLoopRun review entry', () => {
  it('offers the review with the pending counts and shows the metrics block', async () => {
    ctl = new AssistLoopController(
      loopDeps({
        list: async () => ({ loops: [loopState('completed')] }),
        review: async (_id, queue) =>
          reviewPage(queue, [], { pending: { verify: 12, blind_audit: 30 } }),
      }),
    );
    await ctl.load();
    mountInto(AssistLoopRun, { ctl });
    expect(q('loop-review-pending')?.textContent).toMatch(/12 to verify/);
    expect(q('loop-review-pending')?.textContent).toMatch(/30 in the blind audit/);
    expect(q('loop-metrics')).not.toBeNull();
  });
});
