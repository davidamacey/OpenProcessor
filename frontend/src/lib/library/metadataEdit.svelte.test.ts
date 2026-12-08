import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_library', () => ({ undoLibraryOperation: vi.fn() }));
vi.mock('$lib/jobs/followJob', () => ({ followJob: vi.fn() }));
import { undoLibraryOperation } from '$lib/api_library';
import { followJob } from '$lib/jobs/followJob';
import { EditSession } from '$lib/library/metadataEdit.svelte';
import { toastStore } from '$stores/toast.svelte';

const answer = (over: Record<string, unknown> = {}) => ({
  dry_run: true,
  n_media: 3,
  samples: [
    { media_id: 'm1', before: { taken_local: 'a' }, after: { taken_local: 'b' } },
  ],
  op_id: null,
  job_id: null,
  sentence: null,
  ...over,
});

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.mocked(undoLibraryOperation).mockReset();
  vi.mocked(followJob).mockReset();
});

describe('EditSession.schedule', () => {
  it('asks the dry run once after the input settles, and shows its answer', async () => {
    const call = vi.fn().mockResolvedValue(answer());
    const s = new EditSession();
    s.schedule(call);
    s.schedule(call);
    s.schedule(call);
    expect(s.status).toBe('checking');
    expect(call).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(400);
    expect(call).toHaveBeenCalledTimes(1);
    expect(call).toHaveBeenCalledWith(true);
    expect(s.status).toBe('ready');
    expect(s.preview?.n_media).toBe(3);
  });

  it('keeps only the newest answer when two checks overlap', async () => {
    let first: (v: never) => void = () => {};
    const s = new EditSession();
    s.schedule(() => new Promise((r) => (first = r)));
    await vi.advanceTimersByTimeAsync(400);
    s.schedule(() => Promise.resolve(answer({ n_media: 9 })));
    await vi.advanceTimersByTimeAsync(400);
    first(answer({ n_media: 1 }) as never);
    await vi.advanceTimersByTimeAsync(0);
    expect(s.preview?.n_media).toBe(9);
  });

  it('shows the served reason when the dry run is refused', async () => {
    const s = new EditSession();
    s.schedule(() => Promise.reject(new Error('Latitude must be between -90 and 90.')));
    await vi.advanceTimersByTimeAsync(400);
    expect(s.status).toBe('failed');
    expect(s.error).toBe('Latitude must be between -90 and 90.');
    expect(s.preview).toBeNull();
  });

  it('reset drops a pending check and what was shown', async () => {
    const call = vi.fn().mockResolvedValue(answer());
    const s = new EditSession();
    s.schedule(call);
    s.reset();
    await vi.advanceTimersByTimeAsync(400);
    expect(call).not.toHaveBeenCalled();
    expect(s.status).toBe('idle');
  });
});

describe('EditSession.apply', () => {
  it('writes for real, tells the served count and offers Undo that undoes the operation', async () => {
    const push = vi.spyOn(toastStore, 'push');
    const call = vi.fn().mockResolvedValue(answer({ dry_run: false, op_id: 'op-7' }));
    const changed = vi.fn();
    const s = new EditSession();
    const ok = await s.apply(call, (n) => `Capture time changed for ${n}`, changed);
    expect(ok).toBe(true);
    expect(call).toHaveBeenCalledWith(false);
    const toast = push.mock.calls[0]![0];
    expect(toast.text).toBe('Capture time changed for 3 photos');
    expect(changed).toHaveBeenCalledTimes(1);
    vi.mocked(undoLibraryOperation).mockResolvedValue({} as never);
    toast.action!.run();
    await vi.advanceTimersByTimeAsync(0);
    expect(undoLibraryOperation).toHaveBeenCalledWith('op-7');
    expect(changed).toHaveBeenCalledTimes(2);
  });

  it('says one photo in the singular', async () => {
    const push = vi.spyOn(toastStore, 'push');
    const call = vi
      .fn()
      .mockResolvedValue(answer({ dry_run: false, n_media: 1, op_id: 'op-1' }));
    await new EditSession().apply(call, (n) => `Location set for ${n}`, vi.fn());
    expect(push.mock.calls[0]![0].text).toBe('Location set for 1 photo');
  });

  it('a large edit runs as a job: says so, follows it, then tells the result', async () => {
    const push = vi.spyOn(toastStore, 'push');
    const call = vi
      .fn()
      .mockResolvedValue(answer({ dry_run: false, n_media: 4000, job_id: 'job-1' }));
    vi.mocked(followJob).mockResolvedValue({ status: 'completed' } as never);
    const changed = vi.fn();
    const ok = await new EditSession().apply(
      call,
      (n) => `Keywords changed for ${n}`,
      changed,
    );
    expect(ok).toBe(true);
    expect(push.mock.calls[0]![0].text).toBe('Changing 4,000 photos in the background');
    await vi.advanceTimersByTimeAsync(0);
    expect(push.mock.calls[1]![0].text).toBe('Keywords changed for 4,000 photos');
    expect(changed).toHaveBeenCalled();
  });

  it('a job that fails says so with its served message', async () => {
    const error = vi.spyOn(toastStore, 'error');
    const call = vi.fn().mockResolvedValue(answer({ dry_run: false, job_id: 'job-1' }));
    vi.mocked(followJob).mockResolvedValue({
      status: 'failed',
      error_message: 'The library is read-only.',
    } as never);
    await new EditSession().apply(call, (n) => n, vi.fn());
    await vi.advanceTimersByTimeAsync(0);
    expect(error).toHaveBeenCalledWith('The library is read-only.');
  });

  it('a refused write stays in the dialog with the served reason, and applies nothing', async () => {
    const s = new EditSession();
    const ok = await s.apply(
      () => Promise.reject(new Error('Some of these photos are in the Trash.')),
      (n) => n,
      vi.fn(),
    );
    expect(ok).toBe(false);
    expect(s.status).toBe('failed');
    expect(s.error).toBe('Some of these photos are in the Trash.');
  });
});
