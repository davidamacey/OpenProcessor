import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { setScopedPrefix } from '$lib/api';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';
import QueueTable from './QueueTable.svelte';

const getQueues = vi.fn();
const setQueuePaused = vi.fn();
const clearFailedJobs = vi.fn();
const getFailedJobs = vi.fn();
const retryJob = vi.fn();
const runStage = vi.fn();
vi.mock('$lib/api_libraryRunning', () => ({
  getQueues: (...a: unknown[]) => getQueues(...a),
  setQueuePaused: (...a: unknown[]) => setQueuePaused(...a),
  clearFailedJobs: (...a: unknown[]) => clearFailedJobs(...a),
  getFailedJobs: (...a: unknown[]) => getFailedJobs(...a),
  retryJob: (...a: unknown[]) => retryJob(...a),
  runStage: (...a: unknown[]) => runStage(...a),
}));

const getJob = vi.fn();
vi.mock('$lib/api_jobs', () => ({ getJob: (...a: unknown[]) => getJob(...a) }));

const jobView = (status: string, over: Record<string, unknown> = {}) => ({
  id: 'job-1',
  status,
  progress: {},
  error_message: null,
  pause_reason: null,
  ...over,
});
const elapse = async (ms: number) => {
  await vi.advanceTimersByTimeAsync(ms);
  flushSync();
};
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const queues = (over: Record<string, unknown> = {}) => ({
  queues: [
    {
      queue: 'library',
      label: 'Library work',
      paused: false,
      counts: { queued: 3, running: 1, failed: 2 },
      gpu_hold: null,
    },
    {
      queue: 'places',
      label: 'Places work',
      paused: true,
      counts: { queued: 0, failed: 0 },
      gpu_hold: null,
    },
  ],
  stages: [
    {
      stage: 'places',
      label: 'Places',
      job_kind: 'library_places',
      n_missing: 120,
    },
  ],
  count_labels: {
    queued: 'Lined up',
    running: 'In progress',
    paused: 'On hold',
    failed: 'Gave up',
  },
  sentence: 'Pausing a queue holds it for every library on this server.',
  ...over,
});
const failedJob = {
  id: 'j1',
  kind: 'library_places',
  status: 'failed',
  queue: 'library',
  error_message: 'The places reader stopped.',
  finished_at: '2026-11-27T02:10:00Z',
  created_at: '2026-11-27T02:00:00Z',
};

beforeEach(() => {
  vi.clearAllMocks();
  toastStore.toasts = [];
  setScopedPrefix('/curation/projects/p');
  getQueues.mockResolvedValue(queues());
  getFailedJobs.mockResolvedValue({ items: [failedJob], next_cursor: null });
});

afterEach(() => {
  vi.useRealTimers();
});

describe('QueueTable', () => {
  it('names the queue in the accessible name of its pause button', async () => {
    const el = mountUi(QueueTable);
    await settle();
    const label = el
      .querySelector('[data-testid="queue-pause-library"]')!
      .getAttribute('aria-label');
    expect(label).toBe('Pause Library work');
  });

  it('shows the served video analysis line while videos wait, and no section when none do', async () => {
    getQueues.mockResolvedValue(
      queues({
        video_backlog: {
          videos_done: 1240,
          videos_total: 9800,
          eta_s: 21600,
          words: '1,240 of 9,800 videos, about 6 hours left',
        },
      }),
    );
    const el = mountUi(QueueTable);
    await settle();
    expect(el.querySelector('[data-testid="video-backlog"]')!.textContent).toContain(
      '1,240 of 9,800 videos, about 6 hours left',
    );

    getQueues.mockResolvedValue(queues({ video_backlog: null }));
    const idle = mountUi(QueueTable);
    await settle();
    expect(idle.querySelector('[data-testid="video-backlog"]')).toBeNull();
    expect(idle.textContent).not.toContain('Video analysis');
  });

  it('shows one row per served queue with the served sentence', async () => {
    const el = mountUi(QueueTable);
    await settle();
    expect(el.querySelectorAll('[data-testid="queue-row"]').length).toBe(2);
    expect(el.textContent).toContain('Pausing a queue holds it for every library');
    expect(el.textContent).toContain('Library work');
  });

  it('shows why a queue the GPU sequencer holds is waiting, and nothing for the others', async () => {
    const view = queues();
    view.queues[0]!.gpu_hold = {
      reason: 'Paused while training uses the GPU.',
      since: '2026-12-06T15:04:05+00:00',
    } as never;
    getQueues.mockResolvedValue(view);
    const el = mountUi(QueueTable);
    await settle();
    expect(
      el.querySelector('[data-testid="queue-gpu-hold-library"]')!.textContent,
    ).toContain('Paused while training uses the GPU.');
    expect(el.querySelector('[data-testid="queue-gpu-hold-places"]')).toBeNull();
  });

  it('writes each count with the word the server serves for its key', async () => {
    const el = mountUi(QueueTable);
    await settle();
    const first = el.querySelector('[data-testid="queue-row"]')!.textContent!;
    expect(first).toMatch(/Lined up\s*3/);
    expect(first).toMatch(/In progress\s*1/);
    expect(first).toMatch(/Gave up\s*2/);
    expect(first).not.toContain('Waiting');
    expect(first).not.toContain('Failed');
  });

  it('pauses a queue and Undo resumes it', async () => {
    setQueuePaused.mockResolvedValue(queues());
    const el = mountUi(QueueTable);
    await settle();
    el.querySelector<HTMLButtonElement>('[data-testid="queue-pause-library"]')!.click();
    await settle();
    expect(setQueuePaused).toHaveBeenCalledWith('library', true);
    toastStore.toasts.find((t) => t.action?.label === 'Undo')!.action!.run();
    await settle();
    expect(setQueuePaused).toHaveBeenLastCalledWith('library', false);
  });

  it('resumes a paused queue', async () => {
    setQueuePaused.mockResolvedValue(queues());
    const el = mountUi(QueueTable);
    await settle();
    el.querySelector<HTMLButtonElement>('[data-testid="queue-resume-places"]')!.click();
    await settle();
    expect(setQueuePaused).toHaveBeenCalledWith('places', false);
  });

  it('clears failed jobs only after the served count is confirmed', async () => {
    clearFailedJobs.mockResolvedValue(queues());
    const el = mountUi(QueueTable);
    await settle();
    el.querySelector<HTMLButtonElement>('[data-testid="queue-clear-library"]')!.click();
    await settle();
    expect(clearFailedJobs).not.toHaveBeenCalled();
    expect(document.body.textContent).toContain('2 failed jobs');
    document.querySelector<HTMLButtonElement>('[data-testid="clear-confirm"]')!.click();
    await settle();
    expect(clearFailedJobs).toHaveBeenCalledWith('library', 2);
  });

  it('retries a failed job once while the retry is on its way', async () => {
    let release: (v: unknown) => void = () => {};
    retryJob.mockReturnValue(new Promise((r) => (release = r)));
    const el = mountUi(QueueTable);
    await settle();
    const btn = el.querySelector<HTMLButtonElement>('[data-testid="failed-retry"]')!;
    expect(el.textContent).toContain('The places reader stopped.');
    btn.click();
    btn.click();
    flushSync();
    expect(retryJob).toHaveBeenCalledTimes(1);
    expect(retryJob).toHaveBeenCalledWith('j1');
    release({ id: 'n', label: 'Places', kind: 'k', kind_label: 'k', started_at: null });
    await settle();
  });

  const busy = () => queues();
  const idle = (failed = 2) => {
    const view = queues();
    view.queues[0]!.counts = { queued: 0, running: 0, failed };
    return view;
  };
  const click = (el: HTMLElement, testid: string) =>
    el.querySelector<HTMLButtonElement>(`[data-testid="${testid}"]`)!.click();

  it('reads the queues again while work is queued or running, and stops when none is', async () => {
    vi.useFakeTimers();
    getQueues
      .mockResolvedValueOnce(busy())
      .mockResolvedValueOnce(busy())
      .mockResolvedValue(idle());
    const el = mountUi(QueueTable);
    await elapse(0);
    expect(getQueues).toHaveBeenCalledTimes(1);
    await elapse(10_000);
    expect(getQueues).toHaveBeenCalledTimes(3);
    expect(el.querySelector('[data-testid="queue-row"]')!.textContent).toMatch(
      /In progress\s*0/,
    );
    await elapse(60_000);
    expect(getQueues).toHaveBeenCalledTimes(3);
  });

  it('does not read again when nothing is queued or running', async () => {
    vi.useFakeTimers();
    getQueues.mockResolvedValue(idle());
    mountUi(QueueTable);
    await elapse(60_000);
    expect(getQueues).toHaveBeenCalledTimes(1);
  });

  it('stops reading when the screen closes', async () => {
    vi.useFakeTimers();
    const target = document.body.appendChild(document.createElement('div'));
    const screen = mount(QueueTable, { target });
    await elapse(10_000);
    const before = getQueues.mock.calls.length;
    expect(before).toBeGreaterThan(1);
    await unmount(screen);
    target.remove();
    await elapse(60_000);
    expect(getQueues).toHaveBeenCalledTimes(before);
  });

  it('reads the failed jobs again when a job fails while the page is open', async () => {
    vi.useFakeTimers();
    getQueues.mockResolvedValueOnce(busy()).mockResolvedValue(idle(3));
    getFailedJobs
      .mockResolvedValueOnce({ items: [], next_cursor: null })
      .mockResolvedValue({ items: [failedJob], next_cursor: null });
    const el = mountUi(QueueTable);
    await elapse(10_000);
    expect(el.textContent).toContain('The places reader stopped.');
    expect(getFailedJobs).toHaveBeenCalledTimes(2);
  });

  it('says so when the queues stop being read, and reads them again on request', async () => {
    vi.useFakeTimers();
    getQueues.mockResolvedValueOnce(busy()).mockRejectedValue(new Error('No route.'));
    const el = mountUi(QueueTable);
    await elapse(60_000);
    const stale = el.querySelector('[data-testid="queues-stale"]')!;
    expect(stale.textContent).toContain('No route.');
    expect(el.querySelectorAll('[data-testid="queue-row"]').length).toBe(2);
    getQueues.mockResolvedValue(idle());
    stale.querySelector('button')!.click();
    await elapse(0);
    expect(el.querySelector('[data-testid="queues-stale"]')).toBeNull();
  });

  it('keeps the rows on screen when the read after an act fails', async () => {
    getQueues.mockResolvedValueOnce(idle()).mockRejectedValue(new Error('No route.'));
    retryJob.mockResolvedValue({ id: 'job-1', label: 'Places' });
    getJob.mockResolvedValue(jobView('completed'));
    const el = mountUi(QueueTable);
    await settle();
    click(el, 'failed-retry');
    await settle();
    expect(el.querySelectorAll('[data-testid="queue-row"]').length).toBe(2);
    expect(el.querySelector('[data-testid="queues-stale"]')!.textContent).toContain(
      'No route.',
    );
  });

  it('shows the state of a started stage and reads the queues again when it ends', async () => {
    vi.useFakeTimers();
    getQueues.mockResolvedValue(idle());
    runStage.mockResolvedValue({ id: 'job-1', label: 'Places' });
    getJob
      .mockResolvedValueOnce(jobView('running', { progress: { done: 5, total: 120 } }))
      .mockResolvedValue(jobView('completed'));
    const el = mountUi(QueueTable);
    await elapse(0);
    click(el, 'stage-run-places');
    flushSync();
    document.querySelector<HTMLButtonElement>('[data-testid="stage-confirm"]')!.click();
    await elapse(0);
    const line = () => el.querySelector('[data-testid="followed-job"]')!.textContent;
    expect(line()).toContain('Running 5 of 120');
    const before = getQueues.mock.calls.length;
    await elapse(5_000);
    expect(getJob).toHaveBeenCalledWith('job-1', expect.anything());
    expect(line()).toContain('Places finished');
    expect(getQueues.mock.calls.length).toBeGreaterThan(before);
  });

  it('shows the message of a retried job that failed again', async () => {
    vi.useFakeTimers();
    getQueues.mockResolvedValue(idle());
    retryJob.mockResolvedValue({ id: 'job-1', label: 'Places' });
    getJob.mockResolvedValue(
      jobView('failed', { error_message: 'The places index is missing.' }),
    );
    const el = mountUi(QueueTable);
    await elapse(0);
    click(el, 'failed-retry');
    await elapse(1_000);
    const alert = el.querySelector('[data-testid="followed-job"] [role="alert"]')!;
    expect(alert.textContent).toContain('The places index is missing.');
  });

  it('promises a stage run only for the photos that miss it', async () => {
    const el = mountUi(QueueTable);
    await settle();
    const stage = el.querySelector('[data-testid="stage-row"]')!.textContent!;
    expect(stage).toContain('120 photos miss it');
    expect(stage).not.toContain('every');
  });
});
