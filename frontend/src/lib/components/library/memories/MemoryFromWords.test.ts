import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, unmount } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { ApiError } from '$lib/api_errors';
import MemoryFromWords from './MemoryFromWords.svelte';

const memoryFromWords = vi.fn();
vi.mock('$lib/api_libraryMemories', () => ({
  memoryFromWords: (...a: unknown[]) => memoryFromWords(...a),
}));
const getJob = vi.fn();
vi.mock('$lib/api_jobs', () => ({ getJob: (...a: unknown[]) => getJob(...a) }));
const goto = vi.fn();
vi.mock('$app/navigation', () => ({ goto: (...a: unknown[]) => goto(...a) }));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const q = <T extends HTMLElement = HTMLInputElement>(root: HTMLElement, id: string) =>
  root.querySelector<T>(`[data-testid="${id}"]`)!;
const ref = { id: 'job-1', label: 'Make a memory from your words' };
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const submit = async (root: HTMLElement, words: string) => {
  const input = q(root, 'words-input');
  input.value = words;
  input.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
  q<HTMLButtonElement>(root, 'words-make').click();
  await settle();
};

beforeEach(() => {
  memoryFromWords.mockReset();
  getJob.mockReset();
  goto.mockReset();
});

describe('MemoryFromWords', () => {
  it('starts the job with the words and the length, and opens the memory it made', async () => {
    memoryFromWords.mockResolvedValue(ref);
    getJob.mockResolvedValue({
      id: 'job-1',
      status: 'completed',
      progress: {},
      result: { created: 1, memory_id: 'm-9' },
    });
    const root = mountUi(MemoryFromWords);
    expect(q<HTMLButtonElement>(root, 'words-make').disabled).toBe(true);
    await submit(root, '  our hikes in autumn ');
    expect(memoryFromWords).toHaveBeenCalledWith({
      prompt: 'our hikes in autumn',
      length: 'standard',
    });
    await vi.waitFor(() => expect(goto).toHaveBeenCalled());
    expect(goto.mock.calls[0]![0]).toContain('/library/memories/m-9');
  });

  it('shows the job waiting while it is queued', async () => {
    memoryFromWords.mockResolvedValue(ref);
    getJob.mockResolvedValue({ id: 'job-1', status: 'queued', progress: {} });
    const root = mountUi(MemoryFromWords);
    await submit(root, 'beach');
    expect(q(root, 'words-status').textContent).toContain('waiting to start');
    expect(q<HTMLButtonElement>(root, 'words-make').disabled).toBe(true);
  });

  it('says how few photos matched when there is no memory', async () => {
    memoryFromWords.mockResolvedValue(ref);
    getJob.mockResolvedValue({
      id: 'job-1',
      status: 'completed',
      progress: {},
      result: { created: 0, skipped: 'too_few_photos', photos: 2 },
    });
    const root = mountUi(MemoryFromWords);
    await submit(root, 'snow leopards');
    await vi.waitFor(() =>
      expect(q(root, 'words-status').textContent).toContain('2 photos'),
    );
    expect(goto).not.toHaveBeenCalled();
  });

  it('shows the served sentence of a refusal and of a failed job', async () => {
    memoryFromWords.mockRejectedValueOnce(
      new ApiError(409, '/x', { detail: 'memories are switched off' }),
    );
    const root = mountUi(MemoryFromWords);
    await submit(root, 'beach');
    expect(q(root, 'words-failure').textContent).toContain('memories are switched off');
    memoryFromWords.mockResolvedValue(ref);
    getJob.mockResolvedValue({
      id: 'job-1',
      status: 'failed',
      progress: {},
      error_message: 'The text model is not ready',
    });
    await submit(root, 'beach');
    await vi.waitFor(() =>
      expect(q(root, 'words-failure').textContent).toContain(
        'The text model is not ready',
      ),
    );
  });

  it('stops following the job when the screen closes', async () => {
    memoryFromWords.mockResolvedValue(ref);
    getJob.mockResolvedValue({ id: 'job-1', status: 'running', progress: {} });
    const target = document.createElement('div');
    document.body.appendChild(target);
    const { mount } = await import('svelte');
    const app = mount(MemoryFromWords, { target });
    flushSync();
    await submit(target, 'beach');
    void unmount(app);
    const reads = getJob.mock.calls.length;
    await new Promise((r) => setTimeout(r, 900));
    expect(getJob.mock.calls.length).toBe(reads);
    target.remove();
  });
});
