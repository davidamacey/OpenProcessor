import { describe, expect, it } from 'vitest';
import { mountUi, snip } from '$lib/test/mountUi';
import ScrollRegion from './ScrollRegion.svelte';
import DataTableHarness from './DataTableHarness.test.svelte';

describe('scroll cue', () => {
  it('a ScrollRegion shows a fade where it has more to scroll to', () => {
    const el = mountUi(ScrollRegion, { label: 'Rows', children: snip('<p>x</p>') });
    const region = el.querySelector('[role="region"]')!;
    expect(region.className).toContain('scroll-cue-y');
    expect(region.getAttribute('aria-label')).toBe('Rows');
  });

  it('a DataTable frame, which also scrolls on its own, shows the same fade', () => {
    const el = mountUi(DataTableHarness);
    expect(el.querySelector('[data-testid="data-table"]')!.className).toContain(
      'scroll-cue-y',
    );
  });
});
