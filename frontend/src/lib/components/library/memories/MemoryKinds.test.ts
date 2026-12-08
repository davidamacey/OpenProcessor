import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import MemoryKinds from './MemoryKinds.svelte';

const KINDS = [
  { kind: 'trip', label: 'Trips', count: 1204 },
  { kind: 'person', label: 'People', count: 3 },
];
const chips = (el: HTMLElement) => [...el.querySelectorAll('button')];

describe('the memory kind picker', () => {
  it('shows the served label and count of every kind, and a chip for all of them', () => {
    const el = mountUi(MemoryKinds, { kinds: KINDS, value: null, onselect: vi.fn() });
    expect(chips(el).map((b) => b.textContent!.replace(/\s+/g, ' ').trim())).toEqual([
      'All kinds',
      'Trips 1,204',
      'People 3',
    ]);
    expect(chips(el)[0]!.getAttribute('aria-pressed')).toBe('true');
  });

  it('sends the kind the person picks, and null for a kind picked again', () => {
    const onselect = vi.fn();
    const el = mountUi(MemoryKinds, { kinds: KINDS, value: 'trip', onselect });
    chips(el)[2]!.click();
    chips(el)[1]!.click();
    chips(el)[0]!.click();
    expect(onselect.mock.calls).toEqual([['person'], [null], [null]]);
  });

  it('leaves the picker out when the server serves no kinds', () => {
    const el = mountUi(MemoryKinds, { kinds: [], value: null, onselect: vi.fn() });
    expect(el.querySelector('[data-testid="memory-kinds"]')).toBeNull();
  });
});
