import { flushSync } from 'svelte';
import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { ACT_LABELS, ACTS } from '$lib/library/bulkActions';
import { LibrarySelection } from '$lib/library/librarySelection.svelte';
import LibraryBulkBar from './LibraryBulkBar.svelte';

function bar(onact: (id: string, act: unknown) => void = () => undefined): HTMLElement {
  const selection = new LibrarySelection({ buckets: [], photosOf: () => null });
  selection.toggle({ id: 'p1', month: '2024-12' });
  return mountUi(LibraryBulkBar, {
    selection,
    busy: null,
    onact,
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

  it('the More menu moves the selection to the locked folder through the lock act', () => {
    const onact = vi.fn();
    const el = bar(onact);
    el.querySelector<HTMLButtonElement>('[data-testid="bulk-more"]')!.click();
    flushSync();
    const item = document.querySelector<HTMLElement>('[data-testid="bulk-lock"]')!;
    expect(item.textContent).toContain(ACT_LABELS.lock);
    expect(ACT_LABELS.lock).toBe('Move to locked folder');
    item.click();
    expect(onact).toHaveBeenCalledWith('lock', ACTS.lock);
  });

  it('says what happened in the same words', () => {
    expect(ACTS.favourite.done('3 photos')).toBe('3 photos added to favourites');
    expect(ACTS.trash.done('2 photos')).toBe('2 photos moved to trash');
    expect(ACTS.lock.done('2 photos')).toBe('2 photos moved to the locked folder');
  });
});
