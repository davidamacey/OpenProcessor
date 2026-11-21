import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_library', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_library')>('$lib/api_library');
  return { ...actual, undoLibraryOperation: vi.fn() };
});
import { undoLibraryOperation } from '$lib/api_library';
import { runAct } from '$lib/library/libraryActs';
import { toastStore } from '$stores/toast.svelte';

const answer = (n: number, op: string | null) => ({
  dry_run: false,
  n_photos: n,
  changes: {},
  op_id: op,
  job_id: null,
});
const part = { image_ids: ['a'], filter: null, buckets: null };

afterEach(() => {
  vi.restoreAllMocks();
  vi.mocked(undoLibraryOperation).mockReset();
});

describe('runAct', () => {
  it('writes every part, tells the served count and undoes every operation', async () => {
    const push = vi.spyOn(toastStore, 'push');
    const write = vi
      .fn()
      .mockResolvedValueOnce(answer(2, 'op-1'))
      .mockResolvedValueOnce(answer(500, 'op-2'));
    const onchanged = vi.fn();
    const ok = await runAct(
      { write, done: (n) => `${n} added to Favourites` },
      [part, part],
      onchanged,
    );
    expect(ok).toBe(true);
    expect(write).toHaveBeenCalledTimes(2);
    const toast = push.mock.calls[0]![0];
    expect(toast.text).toBe('502 photos added to Favourites');
    expect(onchanged).toHaveBeenCalledTimes(1);
    vi.mocked(undoLibraryOperation).mockResolvedValue({} as never);
    toast.action!.run();
    await vi.waitFor(() => expect(onchanged).toHaveBeenCalledTimes(2));
    expect(vi.mocked(undoLibraryOperation).mock.calls.map((c) => c[0])).toEqual([
      'op-1',
      'op-2',
    ]);
  });

  it('shows the served reason when a write fails', async () => {
    const error = vi.spyOn(toastStore, 'error');
    const write = vi.fn().mockRejectedValue(new Error('The library is read-only.'));
    const ok = await runAct({ write, done: (n) => n }, [part], vi.fn());
    expect(ok).toBe(false);
    expect(error).toHaveBeenCalledWith('The library is read-only.');
  });
});
