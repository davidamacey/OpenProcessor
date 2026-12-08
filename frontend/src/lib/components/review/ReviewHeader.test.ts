import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

import ReviewHeader from './ReviewHeader.svelte';

let instance: ReturnType<typeof mount> | null = null;
afterEach(() => {
  if (instance) unmount(instance);
  instance = null;
  document.body.innerHTML = '';
});

function render(opts: { items: number; loading: boolean; defaultPending: boolean }) {
  const target = document.createElement('div');
  document.body.appendChild(target);
  const loader = {
    queue: {
      items: Array.from({ length: opts.items }, (_, i) => ({ id: `c${i}` })),
      loading: opts.loading,
      totalText: '2',
    },
    currentPosition: 1,
    hidden: { test_holdout: 0, excluded: 0 },
    sortOptions: [],
    searchActive: false,
    semanticSearchAvailable: false,
  };
  const tabs = {
    queue: 'check_machine',
    activeQueueLabel: 'Check machine labels',
    queueFilterValues: {},
    defaultPending: opts.defaultPending,
  };
  const ws = { itemQuery: () => ({}), url: { q: null }, patchUrl: vi.fn() };
  instance = mount(ReviewHeader, {
    target,
    props: {
      ws,
      tabs,
      loader,
      liveNewCount: 0,
      refreshFromLive: vi.fn(),
      toggleDismissedPanel: vi.fn(),
    } as never,
  });
  flushSync();
  return target.querySelector('[data-testid="queue-counter"]')!.textContent!.trim();
}

describe('ReviewHeader counter', () => {
  it('says Loading while the queue loads, not a bare dash', () => {
    expect(render({ items: 0, loading: true, defaultPending: false })).toBe('Loading…');
  });

  it('says Loading while the default queue is being opened', () => {
    expect(render({ items: 0, loading: false, defaultPending: true })).toBe('Loading…');
  });

  it('keeps the dash for a queue that loaded empty', () => {
    expect(render({ items: 0, loading: false, defaultPending: false })).toBe('—');
  });

  it('shows the position once there are items', () => {
    expect(render({ items: 2, loading: false, defaultPending: false })).toBe('#1 of 2');
  });
});
