import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import type { Facets } from '$contracts/ts/libraryWire';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';
import { mountUi } from '$lib/test/mountUi';
import FacetPanel from './FacetPanel.svelte';

const values = (n: number, prefix: string) =>
  Array.from({ length: n }, (_, i) => ({
    value: `${prefix}${i}`,
    label: `${prefix}${i}`,
    count: 100 - i,
  }));
const facets = {
  fields: { year: values(12, 'y'), keyword: values(8, 'k') },
  values_total: {},
} as unknown as Facets;

function mount() {
  return mountUi(FacetPanel, {
    facets,
    status: 'ready',
    error: null,
    filter: NO_FILTER,
    ontoggle: vi.fn(),
    onretry: vi.fn(),
  });
}

describe('FacetPanel Show more', () => {
  it('names the facet it opens, so two "Show more" buttons are told apart', () => {
    const el = mount();
    const buttons = [
      ...el.querySelectorAll<HTMLButtonElement>('[data-testid="facet-more"]'),
    ];
    expect(buttons.map((b) => b.getAttribute('aria-label'))).toEqual([
      'Show 7 more in Year',
      'Show 3 more in Keyword',
    ]);
    buttons[0]!.click();
    flushSync();
    expect(buttons[0]!.getAttribute('aria-label')).toBe('Show fewer in Year');
  });
});
