import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { Stack } from '$contracts/ts/libraryWire';
import { ApiError } from '$lib/api_errors';
import { toastStore } from '$stores/toast.svelte';

const api = vi.hoisted(() => ({
  getStack: vi.fn(),
  setStackTop: vi.fn(),
  keepStackTop: vi.fn(),
  breakStack: vi.fn(),
}));
vi.mock('$lib/api_libraryStacks', () => api);

import { StackStore } from './stackStore.svelte';

const member = (id: string, rank: number) => ({
  image_id: id,
  aspect: 1.5,
  thumbhash: null,
  thumbnail_url: `/t/${id}`,
  taken_local: null,
  favourite: false,
  pick: 'none',
  badges: [],
  alt: id,
  stack_size: 2,
  rank,
  score: 1 - rank / 10,
  contributions: {},
  reasons: ['Sharper faces'],
});
const stack = (top: string, revision: number): Stack => ({
  group_id: 'g1',
  members: [member('a', top === 'a' ? 1 : 2), member('b', top === 'b' ? 1 : 2)],
  top_image_id: top,
  top_source: top === 'a' ? 'auto' : 'human',
  revision,
});

beforeEach(() => {
  vi.resetAllMocks();
  toastStore.toasts = [];
});

describe('StackStore', () => {
  it('reads the stack and shows it', async () => {
    api.getStack.mockResolvedValue(stack('a', 1));
    const store = new StackStore('g1');
    await store.load();
    expect(store.status).toBe('ready');
    expect(store.stack?.top_image_id).toBe('a');
  });

  it('keeps the served failure when the read fails', async () => {
    const failure = new ApiError(404, '/x', { detail: 'This stack was not found.' });
    api.getStack.mockRejectedValue(failure);
    const store = new StackStore('g1');
    await store.load();
    expect(store.status).toBe('failed');
    expect(store.error).toBe(failure);
  });

  it('writes a top against the revision on screen and takes the answer', async () => {
    api.getStack.mockResolvedValue(stack('a', 1));
    api.setStackTop.mockResolvedValue(stack('b', 2));
    const store = new StackStore('g1');
    await store.load();
    await store.setTop('b');
    expect(api.setStackTop).toHaveBeenCalledWith('g1', {
      image_id: 'b',
      expected_revision: 1,
    });
    expect(store.stack?.top_image_id).toBe('b');
    expect(store.busyTop).toBeNull();
  });

  it('on a stale revision says why and reads the stack again', async () => {
    api.getStack
      .mockResolvedValueOnce(stack('a', 1))
      .mockResolvedValueOnce(stack('b', 3));
    api.setStackTop.mockRejectedValue(
      new ApiError(409, '/x', { detail: 'This stack was changed since you opened it.' }),
    );
    const store = new StackStore('g1');
    await store.load();
    await store.setTop('a');
    expect(toastStore.toasts.map((t) => t.text)).toContain(
      'This stack was changed since you opened it.',
    );
    expect(store.stack?.revision).toBe(3);
  });
});
