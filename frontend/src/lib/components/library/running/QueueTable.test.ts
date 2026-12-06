import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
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
      scopes: ['missing', 'all'],
      n_missing: 120,
      n_all: 48000,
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

describe('QueueTable', () => {
  it('names the queue in the accessible name of its pause button', async () => {
    const el = mountUi(QueueTable);
    await settle();
    const label = el
      .querySelector('[data-testid="queue-pause-library"]')!
      .getAttribute('aria-label');
    expect(label).toBe('Pause Library work');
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
});
