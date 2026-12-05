import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { SLOTS } from '$lib/library/slots';
import { mountUi } from '$lib/test/mountUi';
import ClassChip from './ClassChip.svelte';

const kept = [...SLOTS['class.chip.menu']];
beforeEach(() => {
  SLOTS['class.chip.menu'].length = 0;
  SLOTS['class.chip.menu'].push((name) => [
    { id: 'exclude', label: `Exclude ${name}`, onselect: () => {} },
  ]);
});
afterEach(() => {
  SLOTS['class.chip.menu'].length = 0;
  SLOTS['class.chip.menu'].push(...kept);
});

describe('ClassChip as an applied filter', () => {
  it('has its own remove button like every other filter chip, with the extra items in a menu beside it', () => {
    const onremove = vi.fn();
    const el = mountUi(ClassChip, { className: 'car', onremove });
    const x = el.querySelector<HTMLButtonElement>('[data-testid="filter-chip-remove"]');
    expect(x).not.toBeNull();
    expect(el.querySelector('[data-testid="class-chip"]')!.textContent).toContain(
      'Object: car',
    );
    expect(el.querySelector('[data-testid="class-chip-menu"]')).not.toBeNull();
    x!.click();
    expect(onremove).toHaveBeenCalledOnce();
  });
});
