import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import type { PointsInstall, PointsStatus } from '$contracts/ts/libraryWire';
import { ApiError } from '$lib/api_errors';
import { librarySettings } from '$lib/test/fixtures/libraryWire';
import { mountUi } from '$lib/test/mountUi';

const api = vi.hoisted(() => ({ get: vi.fn(), install: vi.fn() }));
vi.mock('$lib/api_libraryPoints', () => ({
  getPoints: api.get,
  installPoints: api.install,
}));
import PointsSettings from './PointsSettings.svelte';

const install = (over: Partial<PointsInstall> = {}): PointsInstall => ({
  job_id: 'j1',
  state: 'running',
  state_label: 'Served state',
  phase: 'load',
  phase_label: 'Served phase',
  done: 1_200,
  total: 4_800,
  error: null,
  ...over,
});
const served = (over: Partial<PointsStatus> = {}): PointsStatus => ({
  sentence: 'Served: not downloaded.',
  offer: {
    release: 'r1',
    download_label: 'up to 375 MB',
    loaded_label: 'about 730 MB',
    sentence: 'Served: downloads up to 375 MB.',
  },
  loaded: null,
  install: null,
  licence_sentence: 'Served licence.',
  attribution_sentence: 'Served credit.',
  ...over,
});

const settle = async () => {
  for (let i = 0; i < 5; i++) await Promise.resolve();
  flushSync();
};
const q = (root: HTMLElement, id: string) => root.querySelector(`[data-testid="${id}"]`);
const open = (busy = false) =>
  mountUi(PointsSettings, {
    settings: librarySettings(),
    apply: vi.fn(),
    busy,
  });

beforeEach(() => {
  api.get.mockReset();
  api.install.mockReset();
});
afterEach(() => vi.useRealTimers());

describe('PointsSettings', () => {
  it('says the served sentences and offers the download when nothing is loaded', async () => {
    api.get.mockResolvedValue(served());
    const root = open();
    await settle();
    expect(q(root, 'points-sentence')?.textContent?.trim()).toBe(
      'Served: not downloaded.',
    );
    expect(q(root, 'points-offer')?.textContent?.trim()).toBe(
      'Served: downloads up to 375 MB.',
    );
    expect(q(root, 'points-licence')?.textContent?.trim()).toBe('Served licence.');
    expect(q(root, 'points-credit')?.textContent?.trim()).toBe('Served credit.');
    expect(q(root, 'points-install-start')?.textContent?.trim()).toBe(
      'Download the places',
    );
    expect(q(root, 'points-progress')).toBeNull();
  });

  it('offers "Download again" once a set is loaded', async () => {
    api.get.mockResolvedValue(
      served({
        loaded: {
          dataset_version: 'v',
          release: 'r1',
          countries: null,
          sentence: 'Served: loaded.',
        },
      }),
    );
    const root = open();
    await settle();
    expect(q(root, 'points-install-start')?.textContent?.trim()).toBe('Download again');
  });

  it('shows the served state, phase and progress while an install runs, and cannot start another', async () => {
    api.get.mockResolvedValue(served({ install: install() }));
    const root = open();
    await settle();
    expect(q(root, 'points-install')?.textContent).toContain('Served state');
    expect(q(root, 'points-phase')?.textContent).toBe('Served phase');
    const bar = q(root, 'points-progress')!;
    expect(bar.getAttribute('aria-valuenow')).toBe('25');
    expect(q(root, 'points-counts')?.textContent?.trim()).toBe('1,200 / 4,800');
    expect(
      (q(root, 'points-install-start') as HTMLButtonElement).hasAttribute('disabled') ||
        q(root, 'points-install-start')?.getAttribute('aria-disabled') === 'true',
    ).toBe(true);
  });

  it('shows a bar with no value when the total is not known yet', async () => {
    api.get.mockResolvedValue(served({ install: install({ total: null, done: 0 }) }));
    const root = open();
    await settle();
    const bar = q(root, 'points-progress')!;
    expect(bar.hasAttribute('aria-valuenow')).toBe(false);
    expect(q(root, 'points-counts')?.textContent?.trim()).toBe('0');
  });

  it('shows the served error of a failed install and lets it be started again', async () => {
    api.get.mockResolvedValue(
      served({
        install: install({
          state: 'failed',
          error: 'Served: the file is not published yet.',
        }),
      }),
    );
    const root = open();
    await settle();
    expect(q(root, 'points-error')?.textContent?.trim()).toBe(
      'Served: the file is not published yet.',
    );
    expect(q(root, 'points-progress')).toBeNull();
    expect(q(root, 'points-install-start')?.hasAttribute('disabled')).toBe(false);
  });

  it('starts the install on a press and draws what the server answers', async () => {
    api.get.mockResolvedValue(served());
    api.install.mockResolvedValue(served({ install: install({ state: 'queued' }) }));
    const root = open();
    await settle();
    (q(root, 'points-install-start') as HTMLButtonElement).click();
    await settle();
    expect(api.install).toHaveBeenCalledWith({ countries: null });
    expect(q(root, 'points-progress')).not.toBeNull();
  });

  it('says the served sentence when an install is already running elsewhere', async () => {
    api.get.mockResolvedValue(served());
    api.install.mockRejectedValue(
      new ApiError(409, '/library/points/install', {
        detail: { error: 'job_busy', message: 'Served: wait for the other install.' },
      }),
    );
    const root = open();
    await settle();
    (q(root, 'points-install-start') as HTMLButtonElement).click();
    await settle();
    expect(q(root, 'points-notice')?.textContent?.trim()).toBe(
      'Served: wait for the other install.',
    );
  });

  it('a failed read says so and the retry reads again', async () => {
    api.get.mockRejectedValueOnce(new Error('down')).mockResolvedValueOnce(served());
    const root = open();
    await settle();
    expect(q(root, 'points-failed')).not.toBeNull();
    (q(root, 'points-failed')!.querySelector('button') as HTMLButtonElement).click();
    await settle();
    expect(q(root, 'points-sentence')).not.toBeNull();
  });

  it('polls only while an install runs', async () => {
    vi.useFakeTimers();
    api.get.mockResolvedValue(served({ install: install() }));
    open();
    await settle();
    expect(api.get).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(3100);
    expect(api.get).toHaveBeenCalledTimes(2);
    api.get.mockResolvedValue(served({ install: install({ state: 'completed' }) }));
    await vi.advanceTimersByTimeAsync(3100);
    const reads = api.get.mock.calls.length;
    await vi.advanceTimersByTimeAsync(10_000);
    expect(api.get.mock.calls.length).toBe(reads);
  });
});
