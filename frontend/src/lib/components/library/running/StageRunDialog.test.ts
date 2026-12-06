import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import StageRunDialog from './StageRunDialog.svelte';

const stage = {
  stage: 'places',
  label: 'Places',
  job_kind: 'library_places',
  n_missing: 120,
};
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

describe('StageRunDialog', () => {
  it('runs for the photos that miss it and says how many', async () => {
    const onrun = vi.fn().mockResolvedValue(undefined);
    const onclose = vi.fn();
    mountUi(StageRunDialog, { stage, onrun, onclose });
    flushSync();
    expect(document.querySelector('[data-testid="stage-count"]')!.textContent).toContain(
      '120',
    );
    expect(document.querySelector('[data-testid="stage-scope-all"]')).toBeNull();
    document.querySelector<HTMLButtonElement>('[data-testid="stage-confirm"]')!.click();
    await settle();
    expect(onrun).toHaveBeenCalledTimes(1);
    expect(onclose).toHaveBeenCalled();
  });

  it('shows the refusal and stays open when the run is refused', async () => {
    const onrun = vi.fn().mockRejectedValue(new Error('This queue is paused.'));
    const onclose = vi.fn();
    mountUi(StageRunDialog, { stage, onrun, onclose });
    flushSync();
    document.querySelector<HTMLButtonElement>('[data-testid="stage-confirm"]')!.click();
    await settle();
    expect(document.querySelector('[data-testid="stage-error"]')).not.toBeNull();
    expect(onclose).not.toHaveBeenCalled();
  });
});
