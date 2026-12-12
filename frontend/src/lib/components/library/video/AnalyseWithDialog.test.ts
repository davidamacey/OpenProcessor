import { flushSync } from 'svelte';
import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { videoView } from '$lib/test/fixtures/processingVideo';
import { AnalyseWith, type AnalyseWithDeps } from '$lib/library/analyseWith.svelte';
import AnalyseWithDialog from './AnalyseWithDialog.svelte';

const part = { image_ids: ['v1'], filter: null, buckets: null };
const loss = {
  kind: 'detector_replaced' as const,
  stage: 'detect' as const,
  sentence: 'Served: another detector replaces the objects of 1 video.',
  videos: 1,
};
const started = {
  kind: 'library_video_analyse',
  kind_label: 'Video analysis',
  id: 'j1',
  label: 'Video analysis',
  started_at: null,
  videos: 1,
  skipped: [],
  more_remain: false,
};

const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid="${id}"]`);

function setup(preview: AnalyseWithDeps['preview']) {
  const deps: AnalyseWithDeps = {
    analyse: vi.fn(async () => started),
    preview,
    debounceMs: 0,
  };
  const analyse = new AnalyseWith(
    part,
    {
      get: vi.fn(async () => videoView()),
      put: vi.fn(),
      preview: vi.fn(async () => videoView()),
      debounceMs: 0,
    },
    deps,
  );
  const onclose = vi.fn();
  const onstarted = vi.fn();
  mountUi(AnalyseWithDialog, { part, analyse, onclose, onstarted });
  return { deps, analyse, onclose, onstarted };
}

const ready = () =>
  vi.waitFor(() => {
    flushSync();
    expect(q('analyse-preview')!.textContent).toContain('would be analyzed again');
  });

describe('AnalyseWithDialog', () => {
  it('shows the served count and analyzes with the library default', async () => {
    const { deps, onclose, onstarted } = setup(async () => ({
      videos: 1,
      losses: [],
      more_remain: false,
    }));
    await ready();
    expect(q('analyse-preview')!.textContent).toContain(
      '1 video would be analyzed again.',
    );
    q('analyse-start')!.click();
    await vi.waitFor(() => expect(onclose).toHaveBeenCalled());
    expect(deps.analyse).toHaveBeenCalledWith(
      expect.objectContaining({
        choice: { library_default: true },
        confirm_losses: false,
      }),
    );
    expect(onstarted).toHaveBeenCalled();
  });

  it('shows the served losses on a confirm step and sends nothing until it is pressed', async () => {
    const { deps, onclose } = setup(async () => ({
      videos: 1,
      losses: [loss],
      more_remain: false,
    }));
    await ready();
    q('analyse-start')!.click();
    await vi.waitFor(() => {
      flushSync();
      expect(q('analyse-losses')).not.toBeNull();
    });
    expect(q('analyse-loss-detector_replaced-detect')!.textContent).toContain(
      loss.sentence,
    );
    expect(deps.analyse).not.toHaveBeenCalled();
    q('analyse-confirm')!.click();
    await vi.waitFor(() => expect(onclose).toHaveBeenCalled());
    expect(deps.analyse).toHaveBeenCalledWith(
      expect.objectContaining({ confirm_losses: true }),
    );
  });

  it('draws the served task fields once Choose tasks is picked', async () => {
    setup(async () => ({ videos: 1, losses: [], more_remain: false }));
    await ready();
    expect(q('analyse-fields')).toBeNull();
    document
      .querySelector<HTMLElement>('[role="radio"]:not([aria-checked="true"])')!
      .click();
    await vi.waitFor(() => {
      flushSync();
      expect(q('analyse-fields')).not.toBeNull();
    });
    expect(q('stage-row-detect')!.textContent).toContain('Find objects');
  });

  it('shows the served refusal and keeps Analyze off', async () => {
    setup(async () => Promise.reject(new Error('Served: pick a video.')));
    await vi.waitFor(() => {
      flushSync();
      expect(q('analyse-refusal')!.textContent).toContain('Served: pick a video.');
    });
    expect(q('analyse-start')!.hasAttribute('disabled')).toBe(true);
  });
});
