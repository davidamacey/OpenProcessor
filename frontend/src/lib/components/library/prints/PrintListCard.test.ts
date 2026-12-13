import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import type { PrintCard } from '$contracts/ts/libraryWire';
import PrintListCard from './PrintListCard.svelte';

const card = (over: Partial<PrintCard> = {}): PrintCard => ({
  print_id: 'p1',
  kind: 'book',
  title: 'Summer in Lisbon',
  state: 'draft',
  page_count: 24,
  photo_count: 60,
  profile_title: 'Prodigi photo book',
  page_size_title: '210 x 210 mm',
  cover_url: null,
  output_status: null,
  created_at: '2026-12-01T10:00:00Z',
  updated_at: '2026-12-01T10:00:00Z',
  redact: [],
  redact_pending: false,
  ...over,
});

const marks = (): string =>
  document.querySelector('[data-testid="print-card-marks"]')?.textContent ?? '';

describe('PrintListCard', () => {
  it('tells documents apart by kind, profile, page size, pages, photos and the day made', () => {
    const el = mountUi(PrintListCard, { print: card(), kindLabel: 'Photo book' });
    const line = el.querySelector('p.text-meta')!.textContent!;
    expect(line).toContain(
      'Photo book, Prodigi photo book, 210 x 210 mm, 24 pages, 60 photos, made ',
    );
    expect(line).toContain('2026');
  });

  it('marks an export that is ready', () => {
    mountUi(PrintListCard, {
      print: card({ output_status: 'done' }),
      kindLabel: 'Photo book',
    });
    expect(marks()).toContain('Export ready');
  });

  it('marks an export the server serves stale, so it is not shown as ready', () => {
    mountUi(PrintListCard, {
      print: card({ output_status: 'stale' }),
      kindLabel: 'Photo book',
    });
    expect(marks()).toContain('Export out of date');
    expect(marks()).not.toContain('Export ready');
  });
});
