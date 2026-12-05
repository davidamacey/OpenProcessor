import { flushSync } from 'svelte';
import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';

const api = vi.hoisted(() => ({ getLabelOps: vi.fn(), undoLabelOpToEnd: vi.fn() }));
vi.mock('$lib/api_labelOps', async (orig) => ({
  ...(await orig<typeof import('$lib/api_labelOps')>()),
  ...api,
}));

import Page from './+page.svelte';

const sentinels = stubSentinels();

const op = (id: string) => ({
  op_id: id,
  kind: 'label',
  at: '2026-10-30T10:00:00+00:00',
  finished_at: '2026-10-30T10:00:05+00:00',
  class_name: 'widget_a',
  target_cluster_uid: null,
  label_source: 'human',
  reason: null,
  target: 'selection',
  selected: 1,
  count: 1,
  current: 1,
  status: 'written',
  undone: false,
  undoable: true,
  last_undo: null,
});
const page = (ids: string[], next: string | null) => ({
  items: ids.map(op),
  limit: 20,
  retention: 200,
  single_retention: 1000,
  next_cursor: next,
});
const rows = (el: HTMLElement) => el.querySelectorAll('[data-testid="label-op-row"]');

describe('label operations history', () => {
  it('reads older operations by itself, one page at a time, with nothing to press', async () => {
    let release: (v: unknown) => void = () => {};
    api.getLabelOps
      .mockResolvedValueOnce(page(['b'], 'b'))
      .mockImplementationOnce(() => new Promise((r) => (release = r)));
    const el = mountUi(Page);
    await vi.waitFor(() => {
      flushSync();
      expect(rows(el)).toHaveLength(1);
    });
    expect(el.querySelector('[data-testid="label-ops-older"] button')).toBeNull();
    sentinels.enter();
    sentinels.enter();
    expect(api.getLabelOps).toHaveBeenCalledTimes(2);
    release(page(['a'], null));
    await vi.waitFor(() => {
      flushSync();
      expect(rows(el)).toHaveLength(2);
    });
    expect(el.querySelector('[data-testid="label-ops-older"]')).toBeNull();
    expect(el.querySelector('[data-testid="label-ops-end"]')).not.toBeNull();
  });
});
