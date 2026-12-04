import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';

const api = vi.hoisted(() => ({ getSharedCopy: vi.fn() }));
vi.mock('$lib/api_sharing', () => api);

import CopyProgress from './CopyProgress.svelte';

const JOB = {
  kind: 'share_copy',
  kind_label: 'Copy to album',
  id: 'j1',
  label: 'Copying 4 photos',
};
const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const status = (over: Record<string, unknown>) => ({
  id: 'j1',
  status: 'running',
  done: 1,
  total: 4,
  result: null,
  message: null,
  ...over,
});

beforeEach(() => {
  vi.useFakeTimers();
  api.getSharedCopy.mockReset();
});
afterEach(() => vi.useRealTimers());

function open(onrefresh = vi.fn(), ondismiss = vi.fn()) {
  const el = mountUi(CopyProgress, { shareId: 's1', job: JOB, onrefresh, ondismiss });
  return { el, onrefresh, ondismiss };
}

describe('CopyProgress', () => {
  it('shows the queued label, then how far the copy is, polling the status route', async () => {
    api.getSharedCopy.mockResolvedValue(status({}));
    const { el } = open();
    expect(el.textContent).toContain('Copying 4 photos');
    await vi.advanceTimersByTimeAsync(2100);
    flushSync();
    expect(api.getSharedCopy).toHaveBeenCalledWith('s1', 'j1', expect.anything());
    expect(q(el, 'copy-progress')?.textContent).toContain('1 of 4');
  });

  it('stops polling at the end and shows the served sentence and the three counts', async () => {
    api.getSharedCopy.mockResolvedValue(
      status({
        status: 'completed',
        done: 4,
        result: { added: 2, not_added: 1, left_out_by_rules: 1, cancelled: false },
        message: 'SERVED SENTENCE',
      }),
    );
    const { el, onrefresh } = open();
    await vi.advanceTimersByTimeAsync(2100);
    flushSync();
    expect(el.textContent).toContain('SERVED SENTENCE');
    expect(q(el, 'copy-added')?.textContent).toContain('2');
    expect(q(el, 'copy-not-added')?.textContent).toContain('1');
    expect(q(el, 'copy-left-out')?.textContent).toContain('1');
    const calls = api.getSharedCopy.mock.calls.length;
    await vi.advanceTimersByTimeAsync(10000);
    expect(api.getSharedCopy.mock.calls.length).toBe(calls);
    q(el, 'copy-refresh')!.click();
    expect(onrefresh).toHaveBeenCalled();
  });

  it('shows the served sentence of a copy that failed, and can be dismissed', async () => {
    api.getSharedCopy.mockResolvedValue(
      status({ status: 'failed', message: 'FAILED SENTENCE' }),
    );
    const { el, ondismiss } = open();
    await vi.advanceTimersByTimeAsync(2100);
    flushSync();
    expect(el.textContent).toContain('FAILED SENTENCE');
    expect(q(el, 'copy-added')).toBeNull();
    el.querySelector<HTMLButtonElement>('[aria-label="Dismiss"]')!.click();
    expect(ondismiss).toHaveBeenCalled();
  });

  it('keeps polling after a read that failed', async () => {
    api.getSharedCopy.mockRejectedValueOnce(new Error('offline')).mockResolvedValue(
      status({
        status: 'completed',
        message: 'DONE',
        result: { added: 1, not_added: 0, left_out_by_rules: 0, cancelled: false },
      }),
    );
    const { el } = open();
    await vi.advanceTimersByTimeAsync(4200);
    flushSync();
    expect(el.textContent).toContain('DONE');
  });
});
