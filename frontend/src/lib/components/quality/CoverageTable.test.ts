import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import CoverageTable from './CoverageTable.svelte';

const row = (n: number) => ({
  class_name: `class_${n}`,
  display_name: `Class ${n}`,
  validated: n,
  machine_only: 0,
  detector_only: 0,
  test: 0,
  photos: n,
});

describe('CoverageTable', () => {
  it('states how many classes it lists, since the box shows only some at a time', () => {
    const rows = Array.from({ length: 41 }, (_, i) => row(i));
    const el = mountUi(CoverageTable, { coverage: rows as never });
    expect(el.querySelector('[data-testid="coverage-total"]')!.textContent).toMatch(
      /41\s+classes/,
    );
  });

  it('with no classes shows an empty state, not a bare header row', () => {
    const el = mountUi(CoverageTable, { coverage: [] });
    expect(el.querySelector('[data-testid="empty-state"]')).not.toBeNull();
    expect(el.querySelector('table')).toBeNull();
  });

  it('names a class by its served display name, not by the id it is stored by', () => {
    const el = mountUi(CoverageTable, {
      coverage: [
        { ...row(1), class_name: 'dining_table', display_name: 'Dining table' },
      ] as never,
    });
    expect(el.textContent).toContain('Dining table');
    expect(el.textContent).not.toContain('dining_table');
  });
});
