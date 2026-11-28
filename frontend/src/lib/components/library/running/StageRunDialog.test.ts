import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import StageRunDialog from './StageRunDialog.svelte';

const stage = {
  stage: 'places',
  label: 'Places',
  job_kind: 'library_places',
  scopes: ['missing', 'all'],
  n_missing: 120,
  n_all: 48000,
};
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

describe('StageRunDialog', () => {
  it('runs for the photos that miss it with the served count', async () => {
    const onrun = vi.fn().mockResolvedValue(undefined);
    mountUi(StageRunDialog, { stage, onrun, onclose: vi.fn() });
    flushSync();
    expect(document.body.textContent).toContain('120');
    document.querySelector<HTMLButtonElement>('[data-testid="stage-confirm"]')!.click();
    await settle();
    expect(onrun).toHaveBeenCalledWith({ scope: 'missing', confirm_count: null });
  });

  it('confirms the served count for all photos', async () => {
    const onrun = vi.fn().mockResolvedValue(undefined);
    mountUi(StageRunDialog, { stage, onrun, onclose: vi.fn() });
    flushSync();
    document.querySelector<HTMLInputElement>('[data-testid="stage-scope-all"]')!.click();
    flushSync();
    expect(document.body.textContent).toContain('48,000');
    document.querySelector<HTMLButtonElement>('[data-testid="stage-confirm"]')!.click();
    await settle();
    expect(onrun).toHaveBeenCalledWith({ scope: 'all', confirm_count: 48000 });
  });

  it('offers only the scopes the server serves', () => {
    mountUi(StageRunDialog, {
      stage: { ...stage, scopes: ['missing'] },
      onrun: vi.fn(),
      onclose: vi.fn(),
    });
    flushSync();
    expect(document.querySelector('[data-testid="stage-scope-all"]')).toBeNull();
  });
});
