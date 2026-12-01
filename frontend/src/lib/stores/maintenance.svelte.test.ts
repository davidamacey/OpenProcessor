/**
 * The maintenance store: holds the served `MaintenanceState`, and while it is not `off` polls
 * `GET /maintenance` every 2 s (one read in flight, 10 s after 5 failures in a row) until the
 * server says `off`, then reloads the page it was on. After a restore is started it also
 * watches that job until the server has entered maintenance, so a restore that never began is
 * said so instead of waited for.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { MaintenanceState } from '$contracts/ts/libraryWire';
import type { JobView } from '$lib/types_jobs';
import { apiFetch } from '$lib/api';
import { createMaintenanceStore, maintenance } from './maintenance.svelte';

const OFF: MaintenanceState = {
  level: 'off',
  reason: null,
  run_id: null,
  step: 0,
  steps_total: 0,
  label: '',
  message: '',
  since: null,
};
const READ_ONLY: MaintenanceState = {
  level: 'read_only',
  reason: 'restore',
  run_id: 'r1',
  step: 2,
  steps_total: 11,
  label: 'Restoring your library',
  message:
    'Photos can be looked at but nothing can be changed until the restore is done.',
  since: '2026-11-30T03:12:00Z',
};
const OFFLINE: MaintenanceState = { ...READ_ONLY, level: 'offline', step: 6 };

const job = (over: Partial<JobView>): JobView =>
  ({ id: 'j1', status: 'queued', ...over }) as JobView;

let read: ReturnType<typeof vi.fn>;
let readJob: ReturnType<typeof vi.fn>;
let reload: ReturnType<typeof vi.fn>;
let onRestoreFailed: ReturnType<typeof vi.fn>;

function make() {
  return createMaintenanceStore({ read, readJob, reload, onRestoreFailed } as never);
}

beforeEach(() => {
  vi.useFakeTimers();
  read = vi.fn(async () => READ_ONLY);
  readJob = vi.fn(async () => job({ status: 'running' }));
  reload = vi.fn();
  onRestoreFailed = vi.fn();
});
afterEach(() => {
  maintenance.reset();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe('polling', () => {
  it('starts off and reads nothing', async () => {
    const store = make();
    await vi.advanceTimersByTimeAsync(60_000);
    expect(store.state.level).toBe('off');
    expect(read).not.toHaveBeenCalled();
    expect(vi.getTimerCount()).toBe(0);
  });

  it('reads every 2 s once a state that is not off is accepted', async () => {
    const store = make();
    store.accept(READ_ONLY);
    expect(store.state).toEqual(READ_ONLY);
    await vi.advanceTimersByTimeAsync(1999);
    expect(read).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1);
    expect(read).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(4000);
    expect(read).toHaveBeenCalledTimes(3);
  });

  it('takes the newest served state on every read', async () => {
    read.mockResolvedValueOnce(OFFLINE);
    const store = make();
    store.accept(READ_ONLY);
    await vi.advanceTimersByTimeAsync(2000);
    expect(store.state.level).toBe('offline');
    expect(store.state.step).toBe(6);
  });

  it('never has more than one read in flight', async () => {
    let finish: (s: MaintenanceState) => void = () => {};
    read.mockImplementationOnce(() => new Promise<MaintenanceState>((r) => (finish = r)));
    const store = make();
    store.accept(READ_ONLY);
    store.accept(OFFLINE);
    await vi.advanceTimersByTimeAsync(30_000);
    expect(read).toHaveBeenCalledTimes(1);
    finish(READ_ONLY);
    await vi.advanceTimersByTimeAsync(2000);
    expect(read).toHaveBeenCalledTimes(2);
  });

  it('stops on off, reloads the page once and reads no more', async () => {
    read.mockResolvedValueOnce(READ_ONLY).mockResolvedValue(OFF);
    const store = make();
    store.accept(READ_ONLY);
    await vi.advanceTimersByTimeAsync(4000);
    expect(store.state.level).toBe('off');
    expect(reload).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(read).toHaveBeenCalledTimes(2);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('backs off to 10 s after 5 failures in a row and returns to 2 s after a success', async () => {
    read.mockRejectedValue(new Error('down'));
    const store = make();
    store.accept(OFFLINE);
    await vi.advanceTimersByTimeAsync(10_000);
    expect(read).toHaveBeenCalledTimes(5);
    await vi.advanceTimersByTimeAsync(9999);
    expect(read).toHaveBeenCalledTimes(5);
    await vi.advanceTimersByTimeAsync(1);
    expect(read).toHaveBeenCalledTimes(6);
    read.mockResolvedValue(OFFLINE);
    await vi.advanceTimersByTimeAsync(10_000);
    expect(read).toHaveBeenCalledTimes(7);
    await vi.advanceTimersByTimeAsync(2000);
    expect(read).toHaveBeenCalledTimes(8);
  });

  it('an off state served by the overview stops the polling without a reload', async () => {
    const store = make();
    store.accept(READ_ONLY);
    store.accept(OFF);
    await vi.advanceTimersByTimeAsync(10_000);
    expect(read).not.toHaveBeenCalled();
    expect(reload).not.toHaveBeenCalled();
  });
});

describe('watching a restore that was started', () => {
  it('polls while the state is still off and reads the job until maintenance begins', async () => {
    read.mockResolvedValueOnce(OFF).mockResolvedValue(READ_ONLY);
    const store = make();
    store.expectRestore('j1');
    await vi.advanceTimersByTimeAsync(2000);
    expect(readJob).toHaveBeenCalledTimes(1);
    expect(store.state.level).toBe('off');
    await vi.advanceTimersByTimeAsync(2000);
    expect(store.state.level).toBe('read_only');
    expect(readJob).toHaveBeenCalledTimes(1);
  });

  it('says so, with the served sentence, when the job failed before maintenance began', async () => {
    read.mockResolvedValue(OFF);
    readJob.mockResolvedValue(
      job({ status: 'failed', error_message: 'There is not enough space to restore.' }),
    );
    const store = make();
    store.expectRestore('j1');
    await vi.advanceTimersByTimeAsync(2000);
    expect(onRestoreFailed).toHaveBeenCalledWith('There is not enough space to restore.');
    await vi.advanceTimersByTimeAsync(60_000);
    expect(read).toHaveBeenCalledTimes(1);
    expect(reload).not.toHaveBeenCalled();
  });

  it('reloads when the job completed and the server is already open again', async () => {
    read.mockResolvedValue(OFF);
    readJob.mockResolvedValue(job({ status: 'completed' }));
    const store = make();
    store.expectRestore('j1');
    await vi.advanceTimersByTimeAsync(2000);
    expect(reload).toHaveBeenCalledTimes(1);
    expect(onRestoreFailed).not.toHaveBeenCalled();
  });

  it('keeps waiting while the job is queued behind another', async () => {
    read.mockResolvedValue(OFF);
    readJob.mockResolvedValue(job({ status: 'queued' }));
    const store = make();
    store.expectRestore('j1');
    await vi.advanceTimersByTimeAsync(20_000);
    expect(read).toHaveBeenCalledTimes(10);
    expect(onRestoreFailed).not.toHaveBeenCalled();
  });
});

describe('the app wiring', () => {
  it('takes the state of a maintenance 503 from any request', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(
        async () =>
          new Response(
            JSON.stringify({ detail: 'x', error: 'maintenance', maintenance: OFFLINE }),
            { status: 503 },
          ),
      ),
    );
    await apiFetch('/anything').catch(() => {});
    expect(maintenance.state.level).toBe('offline');
    expect(maintenance.offline).toBe(true);
    expect(maintenance.readOnly).toBe(false);
  });
});
