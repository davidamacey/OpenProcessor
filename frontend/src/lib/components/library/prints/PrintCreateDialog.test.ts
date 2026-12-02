import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { ApiError } from '$lib/api_errors';
import type { PrintDocument, PrintProfiles } from '$contracts/ts/libraryWire';
import PrintCreateDialog from './PrintCreateDialog.svelte';

const api = {
  getPrintProfiles: vi.fn(),
  createPrint: vi.fn(),
  getPrint: vi.fn(),
  listMemories: vi.fn(),
  listAlbums: vi.fn(),
  goto: vi.fn(),
};
vi.mock('$lib/api_libraryPrints', () => ({
  getPrintProfiles: (...a: unknown[]) => api.getPrintProfiles(...a),
  createPrint: (...a: unknown[]) => api.createPrint(...a),
  getPrint: (...a: unknown[]) => api.getPrint(...a),
}));
vi.mock('$lib/api_libraryMemories', () => ({
  listMemories: (...a: unknown[]) => api.listMemories(...a),
}));
vi.mock('$lib/api_libraryCollections', () => ({
  listAlbums: (...a: unknown[]) => api.listAlbums(...a),
}));
vi.mock('$app/navigation', () => ({ goto: (...a: unknown[]) => api.goto(...a) }));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$lib/jobs/followJob', () => ({
  pollWhile: async (read: (s?: AbortSignal) => Promise<unknown>) => read(),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const q = <T extends HTMLElement>(testid: string) =>
  document.querySelector<T>(`[data-testid="${testid}"]`);

const profiles: PrintProfiles = {
  kinds: [
    { kind: 'book', label: 'Photo book', description: 'Pages of photos, one story' },
    { kind: 'calendar', label: 'Printed calendar', description: 'Twelve months' },
    { kind: 'prints', label: 'Prints', description: 'Photos at print sizes' },
  ],
  profiles: [
    {
      profile_id: 'office',
      title: 'Office printer',
      description: 'PDF for an office printer',
      kinds: ['book', 'calendar'],
      standard: 'pdf_plain',
      bleed_mm: 0,
      safe_mm: 5,
      gutter_mm: 0,
      page_size_ids: ['a4'],
      min_pages: 1,
      max_pages: 100,
      page_step: 1,
      cover_pages: 'none',
      first_page_side: 'any',
      summary: 'Plain PDF, no bleed',
      source_url: null,
      checked_on: null,
    },
    {
      profile_id: 'photo_prints',
      title: 'Photo prints',
      description: 'JPEG files at 300 ppi',
      kinds: ['prints'],
      standard: 'pdf_plain',
      bleed_mm: 0,
      safe_mm: 0,
      gutter_mm: 0,
      page_size_ids: ['a4'],
      min_pages: 1,
      max_pages: 1,
      page_step: 1,
      cover_pages: 'none',
      first_page_side: 'any',
      summary: 'Plain PDF, no bleed',
      source_url: null,
      checked_on: null,
    },
  ],
  page_sizes: [{ page_size_id: 'a4', title: 'A4', width_mm: 210, height_mm: 297 }],
  print_sizes: [
    { print_size_id: '4x6', title: '4 x 6 in', width_mm: 152, height_mm: 102 },
  ],
  default_profile_id: 'office',
  default_page_size_id: 'a4',
};
const memory = { memory_id: 'm1', album_id: null, range: null, selection: null };
const doc = (state: string, warnings: PrintDocument['warnings'] = []) =>
  ({ print_id: 'p1', state, warnings }) as unknown as PrintDocument;

function open(props: Record<string, unknown> = {}) {
  const onclose = vi.fn();
  mountUi(PrintCreateDialog, {
    source: memory,
    sourceTitle: 'Lisbon',
    onclose,
    ...props,
  });
  return { onclose };
}

beforeEach(() => {
  for (const f of Object.values(api)) f.mockReset();
  api.getPrintProfiles.mockResolvedValue(profiles);
  api.listMemories.mockResolvedValue({ memories: [], next_cursor: null });
  api.listAlbums.mockResolvedValue({ albums: [], next_cursor: null });
});

describe('PrintCreateDialog', () => {
  it('lists the served kinds with their sentences and the served profile help, and names a given source without asking for one', async () => {
    open();
    await settle();
    const kinds = [...document.querySelectorAll('[data-testid="print-kind"]')].map(
      (k) => (k as HTMLElement).dataset.kind,
    );
    expect(kinds).toEqual(['book', 'calendar', 'prints']);
    expect(document.body.textContent).toContain('Pages of photos, one story');
    expect(q('print-profile-help')!.textContent).toContain('PDF for an office printer');
    expect(document.body.textContent).toContain('From Lisbon.');
    expect(q('print-source')).toBeNull();
    expect(api.listMemories).not.toHaveBeenCalled();
  });

  it('starts the layout with the request the form built, follows the document and opens the editor', async () => {
    api.createPrint.mockResolvedValue({ print_id: 'p1', job_id: 'j1' });
    api.getPrint.mockResolvedValue(doc('draft'));
    const { onclose } = open();
    await settle();
    q<HTMLInputElement>('print-title')!.value = 'Lisbon 2026';
    q<HTMLInputElement>('print-title')!.dispatchEvent(
      new Event('input', { bubbles: true }),
    );
    flushSync();
    q<HTMLButtonElement>('print-start')!.click();
    await settle();
    expect(api.createPrint).toHaveBeenCalledExactlyOnceWith({
      kind: 'book',
      source: memory,
      profile_id: 'office',
      page_size_id: 'a4',
      title: 'Lisbon 2026',
      options: { kind: 'book', captions: true },
    });
    expect(api.getPrint.mock.calls[0]![0]).toBe('p1');
    expect(api.goto).toHaveBeenCalledWith('/p/default/library/prints/p1');
    expect(onclose).toHaveBeenCalled();
  });

  it("switching the kind shows that kind's own options and the profiles that serve it", async () => {
    open();
    await settle();
    expect(q('print-captions')).not.toBeNull();
    const calendar = document.querySelector<HTMLInputElement>('[data-kind="calendar"]')!;
    calendar.click();
    flushSync();
    expect(q('print-calendar-options')).not.toBeNull();
    expect(q('print-captions')).toBeNull();
    document.querySelector<HTMLInputElement>('[data-kind="prints"]')!.click();
    flushSync();
    expect(q('print-sizes')).not.toBeNull();
    const profile = q<HTMLSelectElement>('print-profile')!;
    expect([...profile.options].map((o) => o.value)).toEqual(['photo_prints']);
  });

  it('says why it cannot start until a source and a print size are chosen', async () => {
    open({ source: null, sourceTitle: null });
    await settle();
    const start = q<HTMLButtonElement>('print-start')!;
    expect(start.getAttribute('aria-disabled')).toBe('true');
    expect(start.title).toBe('Choose a memory');
    expect(q('print-source-empty')!.textContent).toContain('no memories');
    start.click();
    await settle();
    expect(api.createPrint).not.toHaveBeenCalled();
  });

  it('has a Cancel while the choices load and when they fail to load', async () => {
    api.getPrintProfiles.mockRejectedValue(new Error('down'));
    const { onclose } = open();
    expect(
      [...document.querySelectorAll('button')].some(
        (b) => b.textContent?.trim() === 'Cancel',
      ),
    ).toBe(true);
    await settle();
    expect(document.body.textContent).toContain('The choices did not load');
    [...document.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Cancel')!
      .click();
    expect(onclose).toHaveBeenCalled();
  });

  it('shows the served refusal of a start and stays open', async () => {
    api.createPrint.mockRejectedValue(
      new ApiError(422, '/prints', {
        detail: {
          error: 'print_source_empty',
          message: 'That memory has no photos to print.',
        },
      }),
    );
    const { onclose } = open();
    await settle();
    q<HTMLButtonElement>('print-start')!.click();
    await settle();
    expect(q('print-start-error')!.textContent).toContain(
      'That memory has no photos to print.',
    );
    expect(onclose).not.toHaveBeenCalled();
    expect(api.goto).not.toHaveBeenCalled();
  });

  it('shows the served sentence of a layout that failed', async () => {
    api.createPrint.mockResolvedValue({ print_id: 'p1', job_id: 'j1' });
    api.getPrint.mockResolvedValue(
      doc('failed', [
        {
          code: 'print_too_few_photos',
          sentence: 'Only 3 photos: a book needs 20.',
          page_id: null,
          slot_id: null,
        },
      ]),
    );
    open();
    await settle();
    q<HTMLButtonElement>('print-start')!.click();
    await settle();
    expect(q('print-start-error')!.textContent).toContain(
      'Only 3 photos: a book needs 20.',
    );
    expect(api.goto).not.toHaveBeenCalled();
  });
});
