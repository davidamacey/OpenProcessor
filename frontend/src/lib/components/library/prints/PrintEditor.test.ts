import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { ApiError } from '$lib/api_errors';
import type { PrintDocument, PrintPage, PrintSlot } from '$contracts/ts/libraryWire';
import PrintEditor from './PrintEditor.svelte';

const api = { getPrint: vi.fn() };
vi.mock('$lib/api_libraryPrints', () => ({
  getPrint: (...a: unknown[]) => api.getPrint(...a),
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

beforeEach(() => api.getPrint.mockReset());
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
