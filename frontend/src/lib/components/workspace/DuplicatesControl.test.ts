import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$lib/api_processing', () => ({
  getProcessing: vi.fn(() =>
    Promise.resolve({
      effects: [
        {
          feature: 'near_duplicate_stacks',
          label: 'Duplicate stacks',
          available: false,
          sentence: 'New photos are not grouped into duplicate stacks.',
          needs: ['near_duplicates'],
        },
      ],
    }),
  ),
}));

import DuplicatesControl from './DuplicatesControl.svelte';

describe('DuplicatesControl', () => {
  it('shows the served sentence in its panel when duplicate grouping is off', async () => {
    const el = mountUi(DuplicatesControl, { value: null, onchange: vi.fn() });
    el.querySelector<HTMLButtonElement>('[data-testid=duplicates-toggle]')!.click();
    flushSync();
    await vi.waitFor(() => {
      flushSync();
      expect(document.querySelector('[data-testid=stage-off-banner]')).not.toBeNull();
    });
    expect(
      document.querySelector('[data-testid=stage-off-banner]')!.textContent,
    ).toContain('New photos are not grouped into duplicate stacks.');
  });
});
