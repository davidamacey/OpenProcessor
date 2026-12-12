import { flushSync } from 'svelte';
import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { ACT_LABELS, ACTS } from '$lib/library/bulkActions';
import { LibrarySelection } from '$lib/library/librarySelection.svelte';
import LibraryBulkBar from './LibraryBulkBar.svelte';

const openPrint = vi.fn();
const openAnalyse = vi.fn();
vi.mock('$components/library/video/openAnalyseWith', () => ({
  ANALYSE_WITH_LABEL: 'Analyze videos again with...',
  openAnalyseWith: (...a: unknown[]) => openAnalyse(...a),
}));
vi.mock('$components/library/prints/openPrintCreate', async (orig) => ({
  ...(await orig<object>()),
  openPrintCreate: (...a: unknown[]) => openPrint(...a),
}));

function bar(
  parts: () => unknown[] = () => [],
  onact: (id: string, act: unknown) => void = () => undefined,
): HTMLElement {
  const selection = new LibrarySelection({ buckets: [], photosOf: () => null });
  selection.toggle({ id: 'p1', month: '2024-12' });
  return mountUi(LibraryBulkBar, {
    selection,
    busy: null,
    onact,
    parts: parts as never,
  });
}

function printItem(): HTMLButtonElement {
  document.querySelector<HTMLElement>('[data-testid="bulk-more"]')!.click();
  flushSync();
  return document.querySelector<HTMLButtonElement>('[data-testid="bulk-print"]')!;
}

describe('LibraryBulkBar', () => {
  it('offers Make a book or calendar in More with the selection as the source', () => {
    const part = { image_ids: ['p1'], filter: null, buckets: null };
    bar(() => [part]);
    const item = printItem();
    expect(item.textContent).toContain('Make a book or calendar');
    expect(item.disabled).toBe(false);
    item.click();
    expect(openPrint).toHaveBeenCalledWith(
      { memory_id: null, album_id: null, range: null, selection: part },
      'These 1 photo',
    );
  });

  it('turns it off, saying why, when the selection comes as several parts', () => {
    bar(() => [
      { image_ids: ['p1'], filter: null, buckets: null },
      { image_ids: ['p2'], filter: null, buckets: null },
    ]);
    const item = printItem();
    expect(item.disabled).toBe(true);
    expect(item.textContent).toContain('choose fewer photos');
  });

  it('words its acts from the one label table, in sentence case', () => {
    const el = bar();
    const favourite = el.querySelector('[data-testid="bulk-favourite"]')!;
    const trash = el.querySelector('[data-testid="bulk-trash"]')!;
    expect(favourite.getAttribute('aria-label')).toBe(ACT_LABELS.favourite);
    expect(favourite.textContent!.trim()).toBe(ACT_LABELS.favourite);
    expect(favourite.getAttribute('title')).toContain(ACT_LABELS.favourite);
    expect(trash.getAttribute('aria-label')).toBe(ACT_LABELS.trash);
    expect(trash.textContent!.trim()).toBe(ACT_LABELS.trash);
    expect(ACT_LABELS.favourite).toBe('Add to favorites');
    expect(ACT_LABELS.trash).toBe('Move to trash');
  });

  it('the More menu moves the selection to the locked folder through the lock act', () => {
    const onact = vi.fn();
    const el = bar(undefined, onact);
    el.querySelector<HTMLButtonElement>('[data-testid="bulk-more"]')!.click();
    flushSync();
    const item = document.querySelector<HTMLElement>('[data-testid="bulk-lock"]')!;
    expect(item.textContent).toContain(ACT_LABELS.lock);
    expect(ACT_LABELS.lock).toBe('Move to locked folder');
    item.click();
    expect(onact).toHaveBeenCalledWith('lock', ACTS.lock);
  });

  it('says what happened in the same words', () => {
    expect(ACTS.favourite.done('3 photos')).toBe('3 photos added to favorites');
    expect(ACTS.trash.done('2 photos')).toBe('2 photos moved to trash');
    expect(ACTS.lock.done('2 photos')).toBe('2 photos moved to the locked folder');
  });

  it('offers Analyze videos again with in More with the one selection part', () => {
    const part = { image_ids: ['v1'], filter: null, buckets: null };
    bar(() => [part]);
    document.querySelector<HTMLElement>('[data-testid="bulk-more"]')!.click();
    flushSync();
    const item = document.querySelector<HTMLButtonElement>(
      '[data-testid="bulk-analyse"]',
    )!;
    expect(item.textContent).toContain('Analyze videos again with...');
    expect(item.disabled).toBe(false);
    item.click();
    expect(openAnalyse).toHaveBeenCalledWith(part);
  });

  it('turns Analyze off, saying why, when the selection comes as several parts', () => {
    bar(() => [
      { image_ids: ['p1'], filter: null, buckets: null },
      { image_ids: ['p2'], filter: null, buckets: null },
    ]);
    document.querySelector<HTMLElement>('[data-testid="bulk-more"]')!.click();
    flushSync();
    const item = document.querySelector<HTMLButtonElement>(
      '[data-testid="bulk-analyse"]',
    )!;
    expect(item.disabled).toBe(true);
    expect(item.textContent).toContain('choose fewer photos');
  });
});
