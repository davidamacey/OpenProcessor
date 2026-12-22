import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';
import type { PrintCard, PrintProfiles } from '$contracts/ts/libraryWire';
import PrintsList from './PrintsList.svelte';

const sentinels = stubSentinels();

const api = {
  listPrints: vi.fn(),
  getPrintProfiles: vi.fn(),
  deletePrint: vi.fn(),
};
vi.mock('$lib/api_libraryPrints', () => ({
  listPrints: (...a: unknown[]) => api.listPrints(...a),
  getPrintProfiles: (...a: unknown[]) => api.getPrintProfiles(...a),
  deletePrint: (...a: unknown[]) => api.deletePrint(...a),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$app/navigation', () => ({ goto: vi.fn() }));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const q = <T extends HTMLElement>(testid: string) =>
  document.querySelector<T>(`[data-testid="${testid}"]`);
const all = (testid: string) => [
  ...document.querySelectorAll(`[data-testid="${testid}"]`),
];

const profiles = {
  kinds: [
    { kind: 'book', label: 'Photo book', description: 'Pages of photos' },
    { kind: 'calendar', label: 'Printed calendar', description: 'Twelve months' },
  ],
  profiles: [],
  page_sizes: [],
  print_sizes: [],
  default_profile_id: '',
  default_page_size_id: '',
} as PrintProfiles;
const card = (over: Partial<PrintCard> = {}): PrintCard => ({
  print_id: 'p1',
  kind: 'book',
  title: 'Lisbon 2026',
  state: 'draft',
  page_count: 24,
  photo_count: 60,
  profile_title: 'Prodigi photo book',
  page_size_title: '210 x 210 mm',
  cover_url: '/c.jpg',
  output_status: null,
  created_at: '2026-06-10T10:00:00Z',
  updated_at: '2026-06-11T10:00:00Z',
  redact: [],
  redact_pending: false,
  ...over,
});

beforeEach(() => {
  api.listPrints.mockReset();
  api.getPrintProfiles.mockReset();
  api.deletePrint.mockReset();
  api.getPrintProfiles.mockResolvedValue(profiles);
});

describe('PrintsList', () => {
  it('shows a card per document with its title, served kind label and page count, linking to its editor', async () => {
    api.listPrints.mockResolvedValue({ prints: [card()], next_cursor: null });
    mountUi(PrintsList);
    await settle();
    const link = q<HTMLAnchorElement>('print-link')!;
    expect(link.getAttribute('href')).toContain('/library/prints/p1');
    expect(link.textContent).toContain('Lisbon 2026');
    expect(link.textContent).toContain(
      'Photo book, Prodigi photo book, 210 x 210 mm, 24 pages',
    );
    expect(q('print-card-marks')).toBeNull();
  });

  it('marks a document that is still being laid out, one that failed and the state of its newest export', async () => {
    api.listPrints.mockResolvedValue({
      prints: [
        card({ print_id: 'a', state: 'laying_out' }),
        card({ print_id: 'b', state: 'failed' }),
        card({ print_id: 'c', output_status: 'running' }),
        card({ print_id: 'd', output_status: 'done' }),
        card({ print_id: 'e', output_status: 'failed' }),
      ],
      next_cursor: null,
    });
    mountUi(PrintsList);
    await settle();
    const marks = all('print-card-marks').map((m) => m.textContent!.trim());
    expect(marks).toEqual([
      'Laying out the pages',
      'The layout failed',
      'Exporting',
      'Export ready',
      'The export failed',
    ]);
  });

  it('pages by the served cursor when the end of the list nears', async () => {
    api.listPrints
      .mockResolvedValueOnce({ prints: [card({ print_id: 'a' })], next_cursor: 'c2' })
      .mockResolvedValueOnce({ prints: [card({ print_id: 'b' })], next_cursor: null });
    mountUi(PrintsList);
    await settle();
    sentinels.enter();
    await settle();
    expect(api.listPrints.mock.calls[1]![0]).toBe('c2');
    expect(all('print-card')).toHaveLength(2);
    expect(q('more-prints')).toBeNull();
  });

  it('names the served kinds when there is nothing yet, with one way to start', async () => {
    api.listPrints.mockResolvedValue({ prints: [], next_cursor: null });
    mountUi(PrintsList);
    await settle();
    const empty = q('empty-state')!;
    expect(empty.textContent).toContain('Photo book');
    expect(empty.textContent).toContain('Pages of photos');
    expect(empty.textContent).toContain('Printed calendar');
    expect(all('print-start-first')).toHaveLength(1);
    expect(all('print-new')).toHaveLength(0);
  });

  it('shows the failure with a retry that reads again', async () => {
    api.listPrints.mockRejectedValueOnce(new Error('down'));
    mountUi(PrintsList);
    await settle();
    expect(document.body.textContent).toContain('Your prints and books did not load');
    api.listPrints.mockResolvedValueOnce({ prints: [card()], next_cursor: null });
    [...document.querySelectorAll('button')]
      .find((b) => b.textContent?.includes('Retry'))!
      .click();
    await settle();
    expect(all('print-card')).toHaveLength(1);
  });

  it('opens the create dialog from the header and closes it again', async () => {
    api.listPrints.mockResolvedValue({ prints: [card()], next_cursor: null });
    mountUi(PrintsList);
    await settle();
    q<HTMLButtonElement>('print-new')!.click();
    await settle();
    expect(q('print-create-dialog')).not.toBeNull();
    [...document.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Cancel')!
      .click();
    flushSync();
    expect(q('print-create-dialog')).toBeNull();
  });
});

describe('PrintsList, deleting a document', () => {
  it('asks first, and takes the card away only once the server deleted it', async () => {
    api.listPrints.mockResolvedValue({ prints: [card()], next_cursor: null });
    api.deletePrint.mockRejectedValueOnce(new Error('the server is busy'));
    mountUi(PrintsList);
    await settle();
    q<HTMLButtonElement>('print-delete')!.click();
    await settle();
    expect(q('print-delete-dialog')!.textContent).toContain('Lisbon 2026');
    expect(api.deletePrint).not.toHaveBeenCalled();
    q<HTMLButtonElement>('print-delete-confirm')!.click();
    await settle();
    expect(q('print-delete-error')!.textContent).toContain('the server is busy');
    expect(all('print-card')).toHaveLength(1);
    api.deletePrint.mockResolvedValue(undefined);
    q<HTMLButtonElement>('print-delete-confirm')!.click();
    await settle();
    expect(api.deletePrint).toHaveBeenLastCalledWith('p1');
    expect(all('print-card')).toHaveLength(0);
    expect(q('print-delete-dialog')).toBeNull();
  });
});
