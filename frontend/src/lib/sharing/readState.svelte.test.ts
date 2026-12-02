import { describe, expect, it } from 'vitest';
import { ReadState } from '$lib/sharing/readState.svelte';

describe('ReadState', () => {
  it('goes from loading to ready with the served answer', async () => {
    const state = new ReadState(() => Promise.resolve({ n: 1 }));
    expect(state.status).toBe('loading');
    await state.load();
    expect(state.status).toBe('ready');
    expect(state.data).toEqual({ n: 1 });
  });

  it('keeps the old answer on screen during a quiet re-read', async () => {
    let n = 0;
    const state = new ReadState(() => Promise.resolve(++n));
    await state.load();
    const second = state.load(true);
    expect(state.status).toBe('ready');
    await second;
    expect(state.data).toBe(2);
  });

  it('fails with the error and recovers on a retry', async () => {
    let fail = true;
    const state = new ReadState<string>(() =>
      fail ? Promise.reject(new Error('down')) : Promise.resolve('up'),
    );
    await state.load();
    expect(state.status).toBe('failed');
    expect((state.error as Error).message).toBe('down');
    fail = false;
    await state.load();
    expect(state.status).toBe('ready');
    expect(state.error).toBeNull();
  });

  it('drops an answer that was superseded by a newer read', async () => {
    const resolvers: Array<(v: string) => void> = [];
    const state = new ReadState<string>(
      () => new Promise<string>((res) => resolvers.push(res)),
    );
    const first = state.load();
    const second = state.load();
    resolvers[1]!('new');
    resolvers[0]!('old');
    await Promise.all([first, second]);
    expect(state.data).toBe('new');
  });
});
