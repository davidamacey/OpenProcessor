import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import type { LibraryEncoder } from '$contracts/ts/libraryWire';
import { ApiError } from '$lib/api_errors';
import { mountUi } from '$lib/test/mountUi';

const api = vi.hoisted(() => ({ get: vi.fn(), start: vi.fn(), choose: vi.fn() }));
vi.mock('$lib/api_libraryEncoder', () => ({
  getLibraryEncoder: api.get,
  reEmbedLibrary: api.start,
  chooseLibraryEncoder: api.choose,
}));
import LibraryEncoderRow from './LibraryEncoderRow.svelte';

const served = (over: Partial<LibraryEncoder>): LibraryEncoder => ({
  encoder: 'pe',
  label: 'PE-Core L/14-336',
  model: 'pe_core_l14_336@1',
  chosen_encoder: 'pe',
  chosen_label: 'PE-Core L/14-336',
  install_encoder: 'mobileclip',
  install_label: 'MobileCLIP2-S2',
  options: [
    { encoder: 'pe', label: 'PE-Core L/14-336', built: true },
    { encoder: 'mobileclip', label: 'MobileCLIP2-S2', built: true },
  ],
  revision: 3,
  state: 'ready',
  reason: 'Served sentence.',
  progress: null,
  job_ids: [],
  ...over,
});
const settle = async () => {
  for (let i = 0; i < 5; i++) await Promise.resolve();
  flushSync();
};
const q = (root: HTMLElement, id: string) => root.querySelector(`[data-testid="${id}"]`);

beforeEach(() => {
  api.get.mockReset();
  api.start.mockReset();
  api.choose.mockReset();
});
const radio = (root: HTMLElement, value: string) =>
  root.querySelector<HTMLButtonElement>(
    `[data-testid="encoder-choice"] [data-value="${value}"]`,
  );
afterEach(() => vi.useRealTimers());

describe('LibraryEncoderRow', () => {
  it('ready: label, chip and served sentence, no Re-embed button', async () => {
    api.get.mockResolvedValue(served({}));
    const root = mountUi(LibraryEncoderRow);
    await settle();
    expect(q(root, 'encoder-label')?.textContent).toBe('PE-Core L/14-336');
    expect(q(root, 'encoder-state')?.textContent).toContain('Ready');
    expect(q(root, 'encoder-reason')?.textContent).toBe('Served sentence.');
    expect(q(root, 'encoder-re-embed')).toBeNull();
    expect(q(root, 'encoder-progress')).toBeNull();
  });

  it.each(['switch_needed', 'failed'])('%s offers Re-embed', async (state) => {
    api.get.mockResolvedValue(served({ state }));
    const root = mountUi(LibraryEncoderRow);
    await settle();
    expect(q(root, 'encoder-re-embed')).not.toBeNull();
  });

  it('re_embedding shows done / total, no button, and polls only then', async () => {
    vi.useFakeTimers();
    api.get.mockResolvedValue(
      served({ state: 're_embedding', progress: { done: 1204, total: 5000 } }),
    );
    const root = mountUi(LibraryEncoderRow);
    await settle();
    expect(q(root, 'encoder-counts')?.textContent?.replace(/\s+/g, ' ').trim()).toBe(
      '1,204 / 5,000',
    );
    expect(q(root, 'encoder-re-embed')).toBeNull();
    const before = api.get.mock.calls.length;
    api.get.mockResolvedValue(served({ state: 'ready' }));
    await vi.advanceTimersByTimeAsync(5100);
    flushSync();
    expect(api.get.mock.calls.length).toBe(before + 1);
    expect(q(root, 'encoder-progress')).toBeNull();
    await vi.advanceTimersByTimeAsync(20000);
    expect(api.get.mock.calls.length).toBe(before + 1);
  });

  it('does not poll while ready', async () => {
    vi.useFakeTimers();
    api.get.mockResolvedValue(served({}));
    mountUi(LibraryEncoderRow);
    await settle();
    await vi.advanceTimersByTimeAsync(20000);
    expect(api.get).toHaveBeenCalledTimes(1);
  });

  it('a click starts the re-embed and shows the answered state', async () => {
    api.get.mockResolvedValue(served({ state: 'switch_needed' }));
    api.start.mockResolvedValue(
      served({ state: 're_embedding', progress: { done: 0, total: 10 } }),
    );
    const root = mountUi(LibraryEncoderRow);
    await settle();
    (q(root, 'encoder-re-embed') as HTMLButtonElement).click();
    await settle();
    expect(api.start).toHaveBeenCalledTimes(1);
    expect(typeof api.start.mock.calls[0][0]).toBe('string');
    expect(q(root, 'encoder-progress')).not.toBeNull();
  });

  it('a refused start shows the served message; embedding_space_state adds the retry hint', async () => {
    api.get.mockResolvedValue(served({ state: 'switch_needed' }));
    api.start.mockRejectedValue(
      new ApiError(409, '/x', {
        detail: {
          error: 'embedding_space_state',
          message: 'Old vectors are being cleared.',
        },
      }),
    );
    const root = mountUi(LibraryEncoderRow);
    await settle();
    (q(root, 'encoder-re-embed') as HTMLButtonElement).click();
    await settle();
    expect(q(root, 'encoder-notice')?.textContent?.trim()).toBe(
      'Old vectors are being cleared. Try again shortly.',
    );
    api.start.mockRejectedValue(
      new ApiError(409, '/x', {
        detail: { error: 'embedding_capacity_unknown', message: 'Counts unreadable.' },
      }),
    );
    (q(root, 'encoder-re-embed') as HTMLButtonElement).click();
    await settle();
    expect(q(root, 'encoder-notice')?.textContent?.trim()).toBe('Counts unreadable.');
  });

  it('a failed read shows a retry', async () => {
    api.get.mockRejectedValue(new Error('down'));
    const root = mountUi(LibraryEncoderRow);
    await settle();
    expect(q(root, 'encoder-failed')).not.toBeNull();
  });

  it('picking the other model asks to confirm; the confirm sends the choice and the revision', async () => {
    api.get.mockResolvedValue(served({}));
    api.choose.mockResolvedValue(
      served({
        chosen_encoder: 'mobileclip',
        chosen_label: 'MobileCLIP2-S2',
        state: 're_embedding',
        progress: { done: 0, total: 10 },
      }),
    );
    const root = mountUi(LibraryEncoderRow);
    await settle();
    expect(q(root, 'encoder-confirm')).toBeNull();
    radio(root, 'mobileclip')!.click();
    flushSync();
    expect(q(root, 'encoder-confirm')?.textContent).toContain(
      'Switching to MobileCLIP2-S2',
    );
    expect(api.choose).not.toHaveBeenCalled();
    (q(root, 'encoder-confirm-switch') as HTMLButtonElement).click();
    await settle();
    expect(api.choose).toHaveBeenCalledTimes(1);
    expect(api.choose.mock.calls[0][0]).toEqual({
      encoder: 'mobileclip',
      expected_revision: 3,
    });
    expect(typeof api.choose.mock.calls[0][1]).toBe('string');
    expect(q(root, 'encoder-confirm')).toBeNull();
    expect(q(root, 'encoder-progress')).not.toBeNull();
  });

  it('cancel drops the pick without a write', async () => {
    api.get.mockResolvedValue(served({}));
    const root = mountUi(LibraryEncoderRow);
    await settle();
    radio(root, 'mobileclip')!.click();
    flushSync();
    (q(root, 'encoder-confirm-cancel') as HTMLButtonElement).click();
    flushSync();
    expect(q(root, 'encoder-confirm')).toBeNull();
    expect(api.choose).not.toHaveBeenCalled();
  });

  it('a model this server has not installed cannot be picked', async () => {
    api.get.mockResolvedValue(
      served({
        options: [
          { encoder: 'pe', label: 'PE-Core L/14-336', built: true },
          { encoder: 'mobileclip', label: 'MobileCLIP2-S2', built: false },
        ],
      }),
    );
    const root = mountUi(LibraryEncoderRow);
    await settle();
    const mobile = radio(root, 'mobileclip')!;
    expect(mobile.disabled).toBe(true);
    expect(mobile.title).toBe('This model is not installed on this server.');
  });

  it('a refused choice shows the served sentence and keeps the pick', async () => {
    api.get.mockResolvedValue(served({}));
    api.choose.mockRejectedValue(
      new ApiError(409, '/x', {
        detail: { error: 'encoder_not_built', message: 'MobileCLIP2-S2 is not built.' },
      }),
    );
    const root = mountUi(LibraryEncoderRow);
    await settle();
    radio(root, 'mobileclip')!.click();
    flushSync();
    (q(root, 'encoder-confirm-switch') as HTMLButtonElement).click();
    await settle();
    expect(q(root, 'encoder-notice')?.textContent?.trim()).toBe(
      'MobileCLIP2-S2 is not built.',
    );
    expect(q(root, 'encoder-confirm')).not.toBeNull();
  });
});
