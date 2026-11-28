import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import CoverageTable from './CoverageTable.svelte';

const row = (n: number) => ({
  class_name: `class_${n}`,
  validated: n,
  machine_only: 0,
  detector_only: 0,
  test: 0,
});

describe('CoverageTable', () => {
  it('states how many classes it lists, since the box shows only some at a time', () => {
    const rows = Array.from({ length: 41 }, (_, i) => row(i));
    const el = mountUi(CoverageTable, { coverage: rows as never });
    expect(el.querySelector('[data-testid="coverage-total"]')!.textContent).toMatch(
      /41\s+classes/,
    );
  });
});
