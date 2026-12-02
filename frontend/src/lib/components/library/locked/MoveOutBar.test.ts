import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { LibrarySelection } from '$lib/library/librarySelection.svelte';
import MoveOutBar from './MoveOutBar.svelte';

const q = (el: ParentNode, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const selectionOf = (ids: string[]) => {
  const s = new LibrarySelection({ buckets: [], photosOf: () => null });
  for (const id of ids) s.toggle({ id, month: 'locked' });
  return s;
};

describe('MoveOutBar', () => {
  it('shows nothing while nothing is selected', () => {
    const el = mountUi(MoveOutBar, {
      selection: selectionOf([]),
      busy: false,
      onmoveout: vi.fn(),
    });
    expect(q(el, 'locked-bar')).toBeNull();
  });

  it('shows the count and runs the move out', () => {
    const onmoveout = vi.fn();
    const el = mountUi(MoveOutBar, {
      selection: selectionOf(['a', 'b']),
      busy: false,
      onmoveout,
    });
    expect(q(el, 'locked-count')!.textContent).toContain('2 photos selected');
    q(el, 'locked-move-out')!.click();
    expect(onmoveout).toHaveBeenCalledOnce();
  });

  it('Clear empties the selection', () => {
    const selection = selectionOf(['a']);
    const el = mountUi(MoveOutBar, { selection, busy: false, onmoveout: vi.fn() });
    el.querySelector<HTMLButtonElement>('[aria-label="Clear the selection"]')!.click();
    expect(selection.empty).toBe(true);
  });
});
