import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { ACT_LABELS, ACTS } from '$lib/library/bulkActions';
import { LibrarySelection } from '$lib/library/librarySelection.svelte';
import LibraryBulkBar from './LibraryBulkBar.svelte';

function bar(): HTMLElement {
  const selection = new LibrarySelection({ buckets: [], photosOf: () => null });
  selection.toggle({ id: 'p1', month: '2024-12' });
  return mountUi(LibraryBulkBar, {
    selection,
    busy: null,
    onact: () => undefined,
    parts: () => [],
  });
}

describe('LibraryBulkBar', () => {
  it('words its acts from the one label table, in sentence case', () => {
    const el = bar();
    const favourite = el.querySelector('[data-testid="bulk-favourite"]')!;
    const trash = el.querySelector('[data-testid="bulk-trash"]')!;
    expect(favourite.getAttribute('aria-label')).toBe(ACT_LABELS.favourite);
    expect(favourite.textContent!.trim()).toBe(ACT_LABELS.favourite);
    expect(favourite.getAttribute('title')).toContain(ACT_LABELS.favourite);
    expect(trash.getAttribute('aria-label')).toBe(ACT_LABELS.trash);
    expect(trash.textContent!.trim()).toBe(ACT_LABELS.trash);
    expect(ACT_LABELS.favourite).toBe('Add to favourites');
    expect(ACT_LABELS.trash).toBe('Move to trash');
  });

  it('says what happened in the same words', () => {
    expect(ACTS.favourite.done('3 photos')).toBe('3 photos added to favourites');
    expect(ACTS.trash.done('2 photos')).toBe('2 photos moved to trash');
  });
});
