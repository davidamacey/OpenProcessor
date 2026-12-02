import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { ApiError } from '$lib/api_errors';
import type { PrintDocument, PrintOutput, PrintSlot } from '$contracts/ts/libraryWire';
import ExportPanel from './ExportPanel.svelte';

const api = {
  getPrintProfiles: vi.fn(),
  exportPrint: vi.fn(),
  getPrintOutput: vi.fn(),
};
vi.mock('$lib/api_libraryPrints', () => ({
  getPrintProfiles: (...a: unknown[]) => api.getPrintProfiles(...a),
  exportPrint: (...a: unknown[]) => api.exportPrint(...a),
  getPrintOutput: (...a: unknown[]) => api.getPrintOutput(...a),
}));
vi.mock('$lib/api', () => ({ resolveApiUrl: (u: string) => `http://api${u}` }));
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

const slot = (id: string, over: Partial<PrintSlot> = {}): PrintSlot =>
  ({
    slot_id: id,
    box_mm: [0, 0, 10, 10],
    image_id: `i-${id}`,
    thumb_url: null,
    crop: [0, 0, 1, 1],
    fit: 'fill',
    ppi: 320,
    ppi_level: 'ok',
    ppi_words: 'Prints sharp at this size.',
    locked: false,
    stale: false,
    ...over,
  }) as PrintSlot;
const doc = (slots: PrintSlot[][], over: Partial<PrintDocument> = {}): PrintDocument =>
  ({
    print_id: 'p1',
    kind: 'book',
    title: 'Lisbon',
    state: 'draft',
    revision: 5,
    profile_id: 'shop',
    pages: slots.map((s, i) => ({ page_id: `pg${i + 1}`, slots: s })),
    warnings: [],
    output: null,
    ...over,
  }) as unknown as PrintDocument;
const output = (over: Partial<PrintOutput> = {}) =>
  ({
    output_id: 'o1',
    status: 'done',
    progress: 1,
    media: 'pdf',
    size_bytes: 12_400_000,
    page_count: 24,
    warnings: [],
    file_url: '/files/o1',
    created_at: '2026-12-01T10:00:00Z',
    ...over,
  }) as PrintOutput;

beforeEach(() => {
  for (const f of Object.values(api)) f.mockReset();
  api.getPrintProfiles.mockResolvedValue({
    profiles: [
      {
        profile_id: 'shop',
        title: 'Print shop',
        description: 'PDF/X-4 for print shops, 3 mm bleed',
        bleed_mm: 3,
      },
    ],
  });
});

describe('ExportPanel', () => {
  it('says in served words what the document profile makes', async () => {
    mountUi(ExportPanel, { doc: doc([[slot('a')]]), onjump: vi.fn() });
    await settle();
    expect(q('export-profile')!.textContent).toContain(
      'PDF/X-4 for print shops, 3 mm bleed',
    );
  });

  it('counts soft and low photos and links to each one', async () => {
    const onjump = vi.fn();
    mountUi(ExportPanel, {
      doc: doc([
        [slot('a'), slot('b', { ppi_level: 'soft', ppi_words: 'May look soft.' })],
        [slot('c', { ppi_level: 'low', ppi_words: 'Too small to print sharp.' })],
        [slot('d', { ppi_level: 'soft', ppi_words: 'May look soft.' })],
      ]),
      onjump,
    });
    await settle();
    expect(q('export-soft')!.textContent).toContain('2 photos');
    expect(q('export-soft')!.textContent).toContain('May look soft.');
    expect(q('export-low')!.textContent).toContain('1 photo');
    const links = all('export-jump');
    expect(links).toHaveLength(3);
    links[1]!.click();
    expect(onjump).toHaveBeenCalledWith('pg3', 'd');
  });

  it('refuses stale photos and links to each page that holds one', async () => {
    const onjump = vi.fn();
    mountUi(ExportPanel, {
      doc: doc([[slot('a')], [slot('b', { stale: true })]]),
      onjump,
    });
    await settle();
    expect(q('export-start')!.getAttribute('aria-disabled')).toBe('true');
    const links = all('export-stale-jump');
    expect(links).toHaveLength(1);
    expect(links[0]!.textContent).toContain('Page 2');
    links[0]!.click();
    expect(onjump).toHaveBeenCalledWith('pg2', 'b');
  });

  it('starts the export, follows it and offers the download with size and pages', async () => {
    api.exportPrint.mockResolvedValue({ output_id: 'o1', job_id: 'j1' });
    api.getPrintOutput
      .mockResolvedValueOnce(output({ status: 'running', progress: 0.4, file_url: null }))
      .mockResolvedValueOnce(output());
    mountUi(ExportPanel, { doc: doc([[slot('a')]]), onjump: vi.fn() });
    await settle();
    q<HTMLButtonElement>('export-start')!.click();
    await settle();
    await settle();
    expect(api.exportPrint).toHaveBeenCalledWith('p1');
    const link = q<HTMLAnchorElement>('export-download')!;
    expect(link.getAttribute('href')).toBe('http://api/files/o1');
    expect(q('export-status')!.textContent).toContain('12.4 MB');
    expect(q('export-status')!.textContent).toContain('24 pages');
  });

  it('shows the served sentence of a refused export', async () => {
    api.exportPrint.mockRejectedValue(
      new ApiError(422, 'http://x', { detail: 'Two photos can no longer be printed.' }),
    );
    mountUi(ExportPanel, { doc: doc([[slot('a')]]), onjump: vi.fn() });
    await settle();
    q<HTMLButtonElement>('export-start')!.click();
    await settle();
    expect(q('export-error')!.textContent).toContain(
      'Two photos can no longer be printed.',
    );
  });
});
