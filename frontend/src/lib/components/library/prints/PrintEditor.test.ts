import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { ApiError } from '$lib/api_errors';
import type { PrintCandidate } from '$contracts/ts/libraryWire';
import type { PrintDocument, PrintPage, PrintSlot } from '$contracts/ts/libraryWire';
import PrintEditor from './PrintEditor.svelte';

const api = { getPrint: vi.fn(), putPrint: vi.fn(), getPrintCandidates: vi.fn() };
vi.mock('$lib/api_libraryPrints', () => ({
  getPrint: (...a: unknown[]) => api.getPrint(...a),
  putPrint: (...a: unknown[]) => api.putPrint(...a),
  getPrintCandidates: (...a: unknown[]) => api.getPrintCandidates(...a),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$lib/jobs/followJob', () => ({
  pollWhile: async (
    read: (s?: AbortSignal) => Promise<unknown>,
    isActive: (v: unknown) => boolean,
    opts: { onUpdate?: (v: unknown) => void } = {},
  ) => {
    for (;;) {
      const value = await read();
      opts.onUpdate?.(value);
      if (!isActive(value)) return value;
    }
  },
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const q = <T extends HTMLElement>(testid: string) =>
  document.querySelector<T>(`[data-testid="${testid}"]`);
const all = (testid: string) => [
  ...document.querySelectorAll<HTMLElement>(`[data-testid="${testid}"]`),
];

const slot = (id: string, over: Partial<PrintSlot> = {}): PrintSlot => ({
  slot_id: id,
  box_mm: [10, 10, 100, 100],
  image_id: `img-${id}`,
  thumb_url: `/t/${id}`,
  crop: [0, 0, 1, 1],
  fit: 'fill',
  ppi: 212,
  ppi_level: 'soft',
  ppi_words: 'May look soft at this size.',
  locked: false,
  stale: false,
  ...over,
});
const page = (
  id: string,
  side: string,
  slots: PrintSlot[] = [slot(`${id}-s1`)],
): PrintPage => ({
  page_id: id,
  role: 'photos',
  template_id: 't',
  slots,
  texts: [],
  shapes: [],
  trim_mm: [210, 210],
  bleed_mm: 0,
  safe_mm: 10,
  gutter_mm: 0,
  side,
});
const doc = (over: Partial<PrintDocument> = {}): PrintDocument =>
  ({
    print_id: 'p1',
    kind: 'book',
    title: 'Lisbon 2026',
    state: 'draft',
    revision: 4,
    pages: [page('cover', 'single'), page('a', 'left'), page('b', 'right')],
    warnings: [],
    output: null,
    ...over,
  }) as unknown as PrintDocument;

beforeEach(() => {
  api.getPrint.mockReset();
  api.putPrint.mockReset();
  api.getPrintCandidates.mockReset();
});
afterEach(() => vi.unstubAllGlobals());

function viewWidth(width: number): void {
  vi.stubGlobal(
    'ResizeObserver',
    class {
      constructor(private cb: (entries: unknown[]) => void) {}
      observe() {
        this.cb([{ contentRect: { width } }]);
      }
      disconnect() {}
    },
  );
}

describe('PrintEditor', () => {
  it('shows the title, the first page, the page strip and the count of pages', async () => {
    api.getPrint.mockResolvedValue(doc());
    mountUi(PrintEditor, { printId: 'p1' });
    await settle();
    expect(document.querySelector('h1')!.textContent).toContain('Lisbon 2026');
    expect(all('page-view')).toHaveLength(1 + 3);
    expect(all('strip-page')).toHaveLength(3);
    expect(q('editor-position')!.textContent).toBe('Page 1 of 3');
  });

  it('shows the two pages of a spread side by side, and steps through pages', async () => {
    api.getPrint.mockResolvedValue(doc());
    mountUi(PrintEditor, { printId: 'p1' });
    await settle();
    q<HTMLButtonElement>('editor-next')!.click();
    flushSync();
    expect(q('editor-position')!.textContent).toBe('Page 2 of 3');
    expect(all('stage-page').map((p) => p.dataset.pageId)).toEqual(['a', 'b']);
    expect(q<HTMLButtonElement>('editor-prev')!.disabled).toBe(false);
    q<HTMLButtonElement>('editor-next')!.click();
    flushSync();
    expect(q('editor-position')!.textContent).toBe('Page 3 of 3');
    expect(q<HTMLButtonElement>('editor-next')!.disabled).toBe(true);
  });

  it('shows one page at a time on a narrow screen, each as wide as the screen', async () => {
    viewWidth(400);
    api.getPrint.mockResolvedValue(doc());
    mountUi(PrintEditor, { printId: 'p1' });
    await settle();
    q<HTMLButtonElement>('editor-next')!.click();
    flushSync();
    expect(all('stage-page').map((p) => p.dataset.pageId)).toEqual(['a']);
    expect(
      all('stage-page')[0]!.querySelector<HTMLElement>('[data-testid="page-view"]')!.style
        .width,
    ).toBe('400px');
  });

  it('shares the width of a wide screen between the two pages of a spread', async () => {
    viewWidth(1000);
    api.getPrint.mockResolvedValue(doc());
    mountUi(PrintEditor, { printId: 'p1' });
    await settle();
    q<HTMLButtonElement>('editor-next')!.click();
    flushSync();
    const widths = all('stage-page').map(
      (p) => p.querySelector<HTMLElement>('[data-testid="page-view"]')!.style.width,
    );
    expect(widths).toEqual(['492px', '492px']);
  });

  it('shows the served resolution sentence of the selected photo and changes it when another is chosen', async () => {
    api.getPrint.mockResolvedValue(
      doc({
        pages: [
          page('a', 'single', [
            slot('s1'),
            slot('s2', { ppi_level: 'low', ppi_words: 'Too small to print sharp here.' }),
          ]),
        ],
      }),
    );
    mountUi(PrintEditor, { printId: 'p1' });
    await settle();
    expect(q('slot-panel')!.textContent).toContain('May look soft at this size.');
    document
      .querySelectorAll<HTMLElement>(
        '[data-testid="stage-page"] [data-testid="page-slot"]',
      )[1]!
      .click();
    flushSync();
    expect(q('slot-panel')!.textContent).toContain('Too small to print sharp here.');
  });

  it("says a photo can no longer be printed, with the server's own warning for it", async () => {
    api.getPrint.mockResolvedValue(
      doc({
        pages: [
          page('a', 'single', [
            slot('s1', {
              stale: true,
              image_id: null,
              thumb_url: null,
              ppi: null,
              ppi_level: null,
              ppi_words: null,
            }),
          ]),
        ],
        warnings: [
          {
            code: 'print_slot_stale',
            sentence: 'A photo of this page can no longer be printed.',
            page_id: 'a',
            slot_id: 's1',
          },
        ],
      }),
    );
    mountUi(PrintEditor, { printId: 'p1' });
    await settle();
    expect(q('slot-warning')!.textContent).toContain(
      'A photo of this page can no longer be printed.',
    );
    expect(
      all('strip-page')[0]!.querySelector('[data-testid="strip-warning"]'),
    ).not.toBeNull();
  });

  it('shows a document still being laid out, then the finished one', async () => {
    api.getPrint
      .mockResolvedValueOnce(doc({ state: 'laying_out', pages: [] }))
      .mockResolvedValueOnce(doc());
    mountUi(PrintEditor, { printId: 'p1' });
    await settle();
    expect(q('print-laying-out')).toBeNull();
    expect(all('page-view').length).toBeGreaterThan(0);
  });

  it('says a layout failed with the served sentence, and does not draw pages', async () => {
    api.getPrint.mockResolvedValue(
      doc({
        state: 'failed',
        pages: [],
        warnings: [
          {
            code: 'print_too_few_photos',
            sentence: 'Only 3 photos: a book needs 20.',
            page_id: null,
            slot_id: null,
          },
        ],
      }),
    );
    mountUi(PrintEditor, { printId: 'p1' });
    await settle();
    expect(q('print-layout-failed')!.textContent).toContain(
      'Only 3 photos: a book needs 20.',
    );
    expect(all('page-view')).toHaveLength(0);
  });

  it('shows the failure to read with a retry', async () => {
    api.getPrint.mockRejectedValueOnce(
      new ApiError(404, '/prints/p1', { detail: 'That document does not exist.' }),
    );
    mountUi(PrintEditor, { printId: 'p1' });
    await settle();
    expect(document.body.textContent).toContain('That document does not exist.');
    api.getPrint.mockResolvedValueOnce(doc());
    [...document.querySelectorAll('button')]
      .find((b) => b.textContent?.includes('Retry'))!
      .click();
    await settle();
    expect(all('page-view').length).toBeGreaterThan(0);
  });
});

describe('PrintEditor: the acts on a photo', () => {
  const press = (testid: string) => q<HTMLButtonElement>(testid)!.click();
  const candidate = (id: string, level: string, words: string): PrintCandidate =>
    ({
      image_id: id,
      alt: `Photo ${id}`,
      thumbnail_url: `/t/${id}`,
      ppi: 180,
      ppi_level: level,
      ppi_words: words,
    }) as PrintCandidate;
  const one = (over: Partial<PrintSlot> = {}) =>
    doc({ pages: [page('a', 'single', [slot('s1', over)])] });
  const edited = (revision: number) => ({ ...one(), revision }) as PrintDocument;

  it('swaps the photo for one chosen from the candidates, with the served resolution on each, and sends the revision on screen', async () => {
    api.getPrint.mockResolvedValue(one());
    api.getPrintCandidates.mockResolvedValue({
      candidates: [
        candidate('n1', 'ok', 'Sharp at this size.'),
        candidate('n2', 'low', 'Too small to print sharp here.'),
      ],
      next_cursor: null,
    });
    api.putPrint.mockResolvedValue(edited(5));
    mountUi(PrintEditor, { printId: 'p1' });
    await settle();
    press('slot-swap');
    await settle();
    expect(api.getPrintCandidates.mock.calls[0]!.slice(0, 4)).toEqual([
      'p1',
      'a',
      's1',
      null,
    ]);
    const marks = all('add-photo-mark').map((m) => m.textContent!.trim());
    expect(marks).toEqual(['Sharp at this size.', 'Too small to print sharp here.']);
    q<HTMLInputElement>('add-photo-check')!.click();
    flushSync();
    press('add-photos-submit');
    await settle();
    expect(api.putPrint).toHaveBeenCalledExactlyOnceWith('p1', {
      expected_revision: 4,
      title: null,
      page_order: null,
      pages: [
        {
          page_id: 'a',
          template_id: null,
          after_page_id: null,
          remove: false,
          slots: [
            { slot_id: 's1', image_id: 'n1', crop: null, locked: null, reset: false },
          ],
          texts: [],
        },
      ],
    });
    expect(q('add-photos-dialog')).toBeNull();
  });

  it("adjusts the crop and sends it as a rectangle, showing the server's sentence when it refuses", async () => {
    api.getPrint.mockResolvedValue(
      one({ crop: [0, 0, 0.5, 1], box_mm: [0, 0, 50, 100] }),
    );
    api.putPrint.mockRejectedValueOnce(
      new ApiError(422, '/prints/p1', {
        detail: { error: 'print_cut_face', message: 'That crop would cut a face.' },
      }),
    );
    api.putPrint.mockResolvedValueOnce(edited(5));
    mountUi(PrintEditor, { printId: 'p1' });
    await settle();
    press('slot-crop');
    flushSync();
    q('crop-frame')!.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }),
    );
    flushSync();
    press('crop-save');
    await settle();
    expect(api.putPrint.mock.calls[0]![1].pages[0].slots[0]).toEqual({
      slot_id: 's1',
      image_id: null,
      crop: [0.02, 0, 0.52, 1],
      locked: null,
      reset: false,
    });
    expect(q('crop-error')!.textContent).toContain('That crop would cut a face.');
    expect(document.querySelector('[data-testid="print-edit-error"]')).toBeNull();
    press('crop-save');
    await settle();
    expect(q('crop-dialog')).toBeNull();
  });

  it('hands a photo back to the layout, only when the person had chosen it', async () => {
    api.getPrint.mockResolvedValue(one({ locked: true }));
    api.putPrint.mockResolvedValue(edited(5));
    mountUi(PrintEditor, { printId: 'p1' });
    await settle();
    press('slot-reset');
    await settle();
    expect(api.putPrint.mock.calls[0]![1].pages[0].slots).toEqual([
      { slot_id: 's1', image_id: null, crop: null, locked: null, reset: true },
    ]);
  });

  it('offers no reset for a photo the layout chose', async () => {
    api.getPrint.mockResolvedValue(one({ locked: false }));
    mountUi(PrintEditor, { printId: 'p1' });
    await settle();
    expect(q('slot-reset')).toBeNull();
  });

  it('lets a photo that can no longer be printed be swapped but not cropped, and says why', async () => {
    api.getPrint.mockResolvedValue(
      one({
        stale: true,
        image_id: null,
        thumb_url: null,
        ppi: null,
        ppi_level: null,
        ppi_words: null,
      }),
    );
    mountUi(PrintEditor, { printId: 'p1' });
    await settle();
    expect(q<HTMLButtonElement>('slot-swap')!.disabled).toBe(false);
    expect(q('slot-crop')!.getAttribute('aria-disabled')).toBe('true');
    expect(q('slot-crop')!.title).toBe(
      'Swap this photo first: it can no longer be printed',
    );
  });

  it('says the document changed elsewhere on a 409 and reloads it on request', async () => {
    api.getPrint.mockResolvedValue(one({ locked: true }));
    api.putPrint.mockRejectedValue(new ApiError(409, '/prints/p1', null));
    mountUi(PrintEditor, { printId: 'p1' });
    await settle();
    press('slot-reset');
    await settle();
    expect(q('print-edit-error')!.textContent).toContain('changed elsewhere');
    api.getPrint.mockResolvedValue({ ...one({ locked: false }), revision: 9 });
    press('print-reload');
    await settle();
    expect(q('print-edit-error')).toBeNull();
    expect(q('slot-reset')).toBeNull();
  });

  it("shows a refusal of a one-press act in the page, in the server's words, and lets it be dismissed", async () => {
    api.getPrint.mockResolvedValue(one({ locked: true }));
    api.putPrint.mockRejectedValue(
      new ApiError(422, '/prints/p1', {
        detail: { error: 'print_cut_face', message: 'That would cut a face.' },
      }),
    );
    mountUi(PrintEditor, { printId: 'p1' });
    await settle();
    press('slot-reset');
    await settle();
    expect(q('print-edit-error')!.textContent).toContain('That would cut a face.');
    expect(q('print-reload')).toBeNull();
    press('print-edit-dismiss');
    flushSync();
    expect(q('print-edit-error')).toBeNull();
  });
});
