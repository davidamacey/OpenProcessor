import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { setScopedPrefix } from '$lib/api';
import { laidOut } from '$lib/test/layout';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';

const api = vi.hoisted(() => ({
  getLibraryOperations: vi.fn(),
  getLibraryOperation: vi.fn(),
  undoLibraryOperation: vi.fn(),
}));
vi.mock('$lib/api_library', () => api);

import HistoryPanel from './HistoryPanel.svelte';

const NOTE = 'Undoing an older step keeps later changes to the same photos.';
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const q = (id: string) =>
  document.body.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const all = (id: string) => [
  ...document.body.querySelectorAll<HTMLElement>(`[data-testid="${id}"]`),
];
const row = (i: number, undone = false) => ({
  op_id: `op${i}`,
  kind: 'annotate',
  label: `Added ${i} photos to Favorites`,
  created_at: '2026-12-01T10:00:00Z',
  n_media: i,
  undone,
});
const page = (rows: unknown[], next: string | null = null) => ({
  operations: rows,
  next_cursor: next,
  total: rows.length,
  total_capped: false,
  total_unknown: false,
  undo_note: NOTE,
});
const tile = (i: number) => ({
  image_id: `img${i}`,
  thumbnail_url: `/curation/projects/holiday/images/img${i}/thumbnail`,
  alt: `Photo ${i}`,
});

beforeEach(() => {
  for (const f of Object.values(api)) f.mockReset();
  toastStore.toasts = [];
  setScopedPrefix('/curation/projects/holiday');
});

laidOut();

describe('HistoryPanel', () => {
  it('lists the served sentence, the count, an Undone badge and the served note', async () => {
    api.getLibraryOperations.mockResolvedValue(page([row(3), row(1, true)]));
    mountUi(HistoryPanel, { onclose: vi.fn() });
    await settle();
    expect(all('history-label').map((e) => e.textContent)).toEqual([
      'Added 3 photos to Favorites',
      'Added 1 photos to Favorites',
    ]);
    expect(all('history-row')[1]!.textContent).toContain('Undone');
    expect(all('history-row')[0]!.textContent).not.toContain('Undone');
    expect(all('history-undo')).toHaveLength(2);
    expect(q('history-note')!.textContent).toBe(NOTE);
  });

  it('undoes an older row, says the served sentence and reads the list again', async () => {
    api.getLibraryOperations.mockResolvedValue(page([row(3), row(1)]));
    api.undoLibraryOperation.mockResolvedValue({
      dry_run: false,
      n_media: 1,
      samples: [],
      op_id: 'op1',
      job_id: null,
      sentence: 'Brought 1 photo back.',
    });
    mountUi(HistoryPanel, { onclose: vi.fn() });
    await settle();
    all('history-undo')[1]!.click();
    await settle();
    expect(api.undoLibraryOperation).toHaveBeenCalledWith('op1');
    expect(toastStore.toasts[0]!.text).toBe('Brought 1 photo back.');
    expect(api.getLibraryOperations).toHaveBeenCalledTimes(2);
  });

  it('pages older operations by the served cursor', async () => {
    api.getLibraryOperations
      .mockResolvedValueOnce(page([row(3)], 'c1'))
      .mockResolvedValueOnce(page([row(2)]));
    mountUi(HistoryPanel, { onclose: vi.fn() });
    await settle();
    q('history-more')!.click();
    await settle();
    expect(api.getLibraryOperations.mock.calls[1]![0]).toMatchObject({ cursor: 'c1' });
    expect(all('history-row')).toHaveLength(2);
  });

  it('opens a row to its photos and loads the next page of them', async () => {
    api.getLibraryOperations.mockResolvedValue(page([row(3)]));
    api.getLibraryOperation
      .mockResolvedValueOnce({ ...row(3), photos: [tile(1), tile(2)], next_cursor: 'p1' })
      .mockResolvedValueOnce({ ...row(3), photos: [tile(3)], next_cursor: null });
    mountUi(HistoryPanel, { onclose: vi.fn() });
    await settle();
    q('history-open')!.click();
    await settle();
    expect(api.getLibraryOperation).toHaveBeenCalledWith('op3', null, 24);
    expect(q('history-photos')!.querySelectorAll('img')).toHaveLength(2);
    q('history-more-photos')!.click();
    await settle();
    expect(api.getLibraryOperation).toHaveBeenLastCalledWith('op3', 'p1', 24);
    expect(q('history-photos')!.querySelectorAll('img')).toHaveLength(3);
    expect(q('history-more-photos')).toBeNull();
  });

  it('Mine asks the server for the caller own operations', async () => {
    api.getLibraryOperations.mockResolvedValue(page([row(3)]));
    mountUi(HistoryPanel, { onclose: vi.fn() });
    await settle();
    expect(api.getLibraryOperations.mock.calls[0]![0]).toMatchObject({ mine: false });
    document.body.querySelector<HTMLElement>('[data-value="mine"]')!.click();
    await settle();
    expect(api.getLibraryOperations.mock.calls[1]![0]).toMatchObject({
      cursor: null,
      mine: true,
    });
  });

  it('shows an empty list in words', async () => {
    api.getLibraryOperations.mockResolvedValue(page([]));
    mountUi(HistoryPanel, { onclose: vi.fn() });
    await settle();
    expect(q('history-empty')).not.toBeNull();
  });
});
