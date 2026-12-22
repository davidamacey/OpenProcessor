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
  state: null as string | null,
  state_label: null as string | null,
});
const page = (rows: unknown[], next: string | null = null) => ({
  operations: rows,
  next_cursor: next,
  total: rows.length,
  total_capped: false,
  total_unknown: false,
  undo_note: NOTE,
  kind_options: [
    { value: 'trash', label: 'Moved to the trash' },
    { value: 'annotate', label: 'Favorites, picks and hiding' },
  ],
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

  it('names an unfinished act by the served word and offers Undo only once no job owns it', async () => {
    api.getLibraryOperations.mockResolvedValue(
      page([
        { ...row(3), state: 'writing', state_label: 'In progress' },
        { ...row(2), state: 'interrupted', state_label: 'Interrupted' },
      ]),
    );
    mountUi(HistoryPanel, { onclose: vi.fn() });
    await settle();
    expect(all('history-state').map((e) => e.textContent!.trim())).toEqual([
      'In progress',
      'Interrupted',
    ]);
    expect(all('history-undo').map((e) => (e as HTMLButtonElement).disabled)).toEqual([
      true,
      false,
    ]);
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

  it('draws the served blur and cover over each photo of a row, and covers one that is pending', async () => {
    api.getLibraryOperations.mockResolvedValue(page([row(2)]));
    api.getLibraryOperation.mockResolvedValue({
      ...row(2),
      photos: [
        {
          ...tile(1),
          redact: [{ kind: 'face', style: 'blur', box: [0.2, 0.2, 0.4, 0.4] }],
          redact_pending: false,
        },
        { ...tile(2), redact: [], redact_pending: true },
      ],
      next_cursor: null,
    });
    mountUi(HistoryPanel, { onclose: vi.fn() });
    await settle();
    q('history-open')!.click();
    await settle();
    const [covered, pending] = [...q('history-photos')!.querySelectorAll('li')];
    const img = covered!.querySelector('img')!;
    Object.defineProperty(img, 'naturalWidth', { value: 1500 });
    Object.defineProperty(img, 'naturalHeight', { value: 1000 });
    img.dispatchEvent(new Event('load'));
    flushSync();
    expect(covered!.querySelectorAll('[data-testid="redact-box"]')).toHaveLength(1);
    expect(pending!.querySelector('[data-testid="redact-pending"]')).not.toBeNull();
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

  it('shows a chip per served kind and asks only for the pressed kinds', async () => {
    api.getLibraryOperations.mockResolvedValue(page([row(3)]));
    mountUi(HistoryPanel, { onclose: vi.fn() });
    await settle();
    const chips = all('history-kind');
    expect(chips.map((c) => c.textContent!.trim())).toEqual([
      'Moved to the trash',
      'Favorites, picks and hiding',
    ]);
    expect(api.getLibraryOperations.mock.calls[0]![0].kinds).toBeUndefined();
    chips[0]!.querySelector('button')!.click();
    await settle();
    expect(api.getLibraryOperations.mock.calls[1]![0]).toMatchObject({
      cursor: null,
      kinds: ['trash'],
    });
    chips[1]!.querySelector('button')!.click();
    await settle();
    expect(api.getLibraryOperations.mock.calls[2]![0].kinds).toEqual([
      'trash',
      'annotate',
    ]);
    all('history-kind')[0]!.querySelector('button')!.click();
    await settle();
    expect(api.getLibraryOperations.mock.calls[3]![0].kinds).toEqual(['annotate']);
  });
});
