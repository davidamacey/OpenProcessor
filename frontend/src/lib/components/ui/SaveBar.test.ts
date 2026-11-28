import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import SaveBar from './SaveBar.svelte';

describe('SaveBar', () => {
  it('is a padded card as wide as its column, not a bar that bleeds into the gutter', () => {
    const bar = mountUi(SaveBar, {
      dirty: false,
      onsave: () => {},
      ondiscard: () => {},
    }).querySelector('[data-testid="save-bar"]')!;
    expect(bar.className).not.toMatch(/-mx-|-mx-gutter/);
    expect(bar.className).toContain('px-4');
    expect(bar.className).toContain('rounded-card');
  });
});
