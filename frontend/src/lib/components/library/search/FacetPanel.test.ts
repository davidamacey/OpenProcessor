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

const valueButtons = (el: HTMLElement, field: string) =>
  el.querySelectorAll(`[data-testid="facet-value"][data-field="${field}"]`);

describe('FacetPanel long fields', () => {
  it('has no button to press: every value is in the list', () => {
    const el = mount();
    expect(el.querySelector('[data-testid="facet-more"]')).toBeNull();
    expect(valueButtons(el, 'year')).toHaveLength(12);
    expect(valueButtons(el, 'keyword')).toHaveLength(8);
  });

  it('puts a long field in a named, focusable scrolling region with a filter box', () => {
    const el = mount();
    const region = el.querySelector('[role="region"]')!;
    expect(region.getAttribute('aria-label')).toBe('Year values');
    expect(region.getAttribute('tabindex')).toBe('0');
    expect(region.querySelectorAll('[data-testid="facet-value"]')).toHaveLength(12);
    expect(el.querySelectorAll('[data-testid="facet-filter"]')).toHaveLength(1);
    expect(el.querySelectorAll('[role="region"]')).toHaveLength(1);
  });

  it('narrows the values as you type in the filter box', () => {
    const el = mount();
    const box = el.querySelector<HTMLInputElement>('[data-testid="facet-filter"]')!;
    box.value = 'y1';
    box.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    expect(
      [...valueButtons(el, 'year')].map((b) => b.getAttribute('data-value')),
    ).toEqual(['y1', 'y10', 'y11']);
    expect(valueButtons(el, 'keyword')).toHaveLength(8);
  });
});
