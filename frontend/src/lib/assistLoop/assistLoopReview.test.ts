import { afterEach, describe, expect, it, vi } from 'vitest';
import { AssistLoopReviewController } from '$lib/assistLoop/assistLoopReview.svelte';
import { MAX_ACTIVE_MS, type ReviewDecisionIn } from '$lib/types_assistLoop';
import {
  recordedAnswer,
  reviewDeps,
  reviewItem,
  reviewPage,
} from '$lib/test/fixtures/assistLoop';

let ctl: AssistLoopReviewController;
afterEach(() => ctl?.dispose());

describe('AssistLoopReviewController', () => {
  it('sends served_at as served and batches the decisions', async () => {
    const decide = vi.fn(async (_id: string, d: ReviewDecisionIn[]) => recordedAnswer(d));
    ctl = new AssistLoopReviewController('L1', 'verify', reviewDeps({ decide }));
    await ctl.load();
    ctl.decide('accept');
    expect(decide).not.toHaveBeenCalled();
    ctl.decide('reject');
    await vi.waitFor(() => expect(decide).toHaveBeenCalledTimes(1));
    const sent = decide.mock.calls[0]![1];
    expect(sent.map((d) => [d.item_id, d.decision, d.served_at])).toEqual([
      ['c1', 'accept', '2026-12-16T10:00:00Z'],
      ['c2', 'reject', '2026-12-16T10:00:00Z'],
    ]);
    expect(ctl.decidedCount).toBe(2);
  });

  it('stops the active clock while the tab is hidden', async () => {
    let t = 0;
    const decide = vi.fn(async (_id: string, d: ReviewDecisionIn[]) => recordedAnswer(d));
    ctl = new AssistLoopReviewController(
      'L1',
      'verify',
      reviewDeps({ decide, now: () => t, batchSize: 1 }),
    );
    await ctl.load();
    t = 2000; // 2 s in front of the screen
    ctl.setVisible(false);
    t = 62_000; // a minute hidden
    ctl.setVisible(true);
    t = 63_000; // 1 s more
    ctl.decide('accept');
    await vi.waitFor(() => expect(decide).toHaveBeenCalled());
    expect(decide.mock.calls[0]![1][0]!.active_ms).toBe(3000);
  });

  it('caps active_ms at the contract maximum and restarts it for the next item', async () => {
    let t = 0;
    const decide = vi.fn(async (_id: string, d: ReviewDecisionIn[]) => recordedAnswer(d));
    ctl = new AssistLoopReviewController(
      'L1',
      'verify',
      reviewDeps({ decide, now: () => t, batchSize: 2 }),
    );
    await ctl.load();
    t = 5_000_000;
    ctl.decide('skip');
    t = 5_000_400;
    ctl.decide('skip');
    await vi.waitFor(() => expect(decide).toHaveBeenCalled());
    const [a, b] = decide.mock.calls[0]![1];
    expect(a!.active_ms).toBe(MAX_ACTIVE_MS);
    expect(b!.active_ms).toBe(400);
  });

  it('sends no class for a blind-audit item and requires one for correct', async () => {
    const page = reviewPage('blind_audit', [
      reviewItem('c1', { proposed_class_name: null, source: null }),
    ]);
    const decide = vi.fn(async (_id: string, d: ReviewDecisionIn[]) => recordedAnswer(d));
    ctl = new AssistLoopReviewController(
      'L1',
      'blind_audit',
      reviewDeps({ page: async () => page, decide, batchSize: 1 }),
    );
    await ctl.load();
    expect(ctl.showsClass).toBe(false);
    ctl.decide('correct');
    expect(decide).not.toHaveBeenCalled();
    ctl.decide('correct', 'widget_b');
    await vi.waitFor(() => expect(decide).toHaveBeenCalled());
    expect(decide.mock.calls[0]![1][0]).toMatchObject({
      queue: 'blind_audit',
      decision: 'correct',
      class_name: 'widget_b',
    });
  });

  it('shows an item_locked refusal and keeps the item out of the count', async () => {
    const decide = vi.fn(async (_id: string, d: ReviewDecisionIn[]) => {
      const a = recordedAnswer(d);
      a.results[1] = {
        ...a.results[1]!,
        status: 'refused',
        reason: 'item_locked',
        decision: null,
        class_name: null,
      };
      return { ...a, recorded: 1, refused: 1 };
    });
    ctl = new AssistLoopReviewController('L1', 'verify', reviewDeps({ decide }));
    await ctl.load();
    ctl.decide('accept');
    ctl.decide('accept');
    await vi.waitFor(() => expect(ctl.decidedCount).toBe(1));
    expect(ctl.refusals).toEqual([
      { itemId: 'c2', text: expect.stringContaining('owns') },
    ]);
  });

  it('offers the registry classes except the deprecated ones', async () => {
    ctl = new AssistLoopReviewController('L1', 'verify', reviewDeps());
    await ctl.load();
    expect(ctl.classNames).toEqual(['widget_a', 'widget_b']);
  });

  it('sends what is left when the queue ends and keeps a failed batch for a retry', async () => {
    let fail = true;
    const decide = vi.fn(async (_id: string, d: ReviewDecisionIn[]) => {
      if (fail) throw new Error('offline');
      return recordedAnswer(d);
    });
    ctl = new AssistLoopReviewController(
      'L1',
      'verify',
      reviewDeps({ decide, batchSize: 5 }),
    );
    await ctl.load();
    ctl.decide('accept');
    ctl.decide('accept');
    expect(ctl.done).toBe(true);
    await vi.waitFor(() => expect(ctl.error).not.toBeNull());
    fail = false;
    await ctl.flush();
    expect(ctl.error).toBeNull();
    expect(ctl.decidedCount).toBe(2);
  });

  it('loads the next page when the current one is used up', async () => {
    const page = vi.fn(
      async (_id: string, q: 'verify' | 'blind_audit', o?: { cursor?: string | null }) =>
        o?.cursor
          ? reviewPage(q, [reviewItem('c3')], { pending: null })
          : reviewPage(q, [reviewItem('c1')], { next_cursor: 'n1' }),
    );
    ctl = new AssistLoopReviewController('L1', 'verify', reviewDeps({ page }));
    await ctl.load();
    ctl.decide('accept');
    await vi.waitFor(() => expect(ctl.current?.crop_id).toBe('c3'));
    expect(page.mock.calls[1]![2]).toMatchObject({ cursor: 'n1' });
  });
});
