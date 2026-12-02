import { describe, expect, it } from 'vitest';
import type { PrintProfiles } from '$contracts/ts/libraryWire';
import { PrintCreateForm } from './printCreateForm.svelte';

const profiles: PrintProfiles = {
  kinds: [
    { kind: 'book', label: 'Photo book', description: 'Pages of photos' },
    { kind: 'calendar', label: 'Printed calendar', description: 'Twelve months' },
    { kind: 'prints', label: 'Prints', description: 'Photos at print sizes' },
    { kind: 'collage', label: 'Collage', description: 'One poster' },
    { kind: 'contact_sheet', label: 'Contact sheet', description: 'Small photos' },
  ],
  profiles: [
    {
      profile_id: 'office',
      title: 'Office printer',
      description: 'PDF for an office printer',
      kinds: ['book', 'calendar', 'collage', 'contact_sheet'],
      standard: 'pdf_plain',
      bleed_mm: 0,
      safe_mm: 5,
      gutter_mm: 0,
      page_size_ids: ['a4', 'letter'],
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
      profile_id: 'shop_bleed',
      title: 'Print shop',
      description: 'PDF/X-4, 3 mm bleed',
      kinds: ['book', 'calendar'],
      standard: 'pdf_x4',
      bleed_mm: 3,
      safe_mm: 10,
      gutter_mm: 5,
      page_size_ids: ['a4', 'square_21'],
      min_pages: 20,
      max_pages: 200,
      page_step: 2,
      cover_pages: 'first_last',
      first_page_side: 'right',
      summary: 'PDF/X-4 for print shops, 3 mm bleed',
      source_url: null,
      checked_on: null,
    },
    {
      profile_id: 'photo_prints',
      title: 'Photo prints',
      description: 'JPEG files',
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
  page_sizes: [
    { page_size_id: 'a4', title: 'A4', width_mm: 210, height_mm: 297 },
    { page_size_id: 'letter', title: 'Letter', width_mm: 216, height_mm: 279 },
    { page_size_id: 'square_21', title: '21 cm square', width_mm: 210, height_mm: 210 },
  ],
  print_sizes: [
    { print_size_id: '4x6', title: '4 x 6 in', width_mm: 152, height_mm: 102 },
    { print_size_id: '5x7', title: '5 x 7 in', width_mm: 178, height_mm: 127 },
  ],
  default_profile_id: 'shop_bleed',
  default_page_size_id: 'letter',
};
const memory = { memory_id: 'm1', album_id: null, range: null, selection: null };

describe('PrintCreateForm', () => {
  it('starts on the served default profile, and the first page size it offers when the default size is not one of its own', () => {
    const form = new PrintCreateForm(profiles, {
      kind: 'book',
      source: memory,
      year: 2027,
    });
    expect(form.profileId).toBe('shop_bleed');
    expect(form.pageSizeId).toBe('a4');
    expect(form.profilesForKind.map((p) => p.profile_id)).toEqual([
      'office',
      'shop_bleed',
    ]);
    expect(form.pageSizesForProfile.map((s) => s.page_size_id)).toEqual([
      'a4',
      'square_21',
    ]);
  });

  it('moves to a profile that serves the kind chosen, and keeps the current one when it does', () => {
    const form = new PrintCreateForm(profiles, {
      kind: 'book',
      source: memory,
      year: 2027,
    });
    form.setKind('prints');
    expect(form.profileId).toBe('photo_prints');
    form.setKind('collage');
    expect(form.profileId).toBe('office');
    form.setKind('book');
    expect(form.profileId).toBe('office');
    form.setProfile('shop_bleed');
    form.setKind('calendar');
    expect(form.profileId).toBe('shop_bleed');
  });

  it('builds the body of a book from a given source, with the title left out when empty', () => {
    const form = new PrintCreateForm(profiles, {
      kind: 'book',
      source: memory,
      year: 2027,
    });
    form.title = '   ';
    expect(form.problem).toBeNull();
    expect(form.body).toEqual({
      kind: 'book',
      source: memory,
      profile_id: 'shop_bleed',
      page_size_id: 'a4',
      title: null,
      options: { kind: 'book', captions: true },
    });
    form.title = ' Lisbon ';
    form.captions = false;
    expect(form.body?.title).toBe('Lisbon');
    expect(form.body?.options).toEqual({ kind: 'book', captions: false });
  });

  it('builds a calendar with the library default week start unless one is chosen', () => {
    const form = new PrintCreateForm(profiles, {
      kind: 'calendar',
      source: memory,
      year: 2027,
    });
    expect(form.body?.options).toEqual({
      kind: 'calendar',
      year: 2027,
      start_month: 1,
      week_starts: null,
      holidays: true,
      birthdays: true,
    });
    form.weekStarts = 'sunday';
    form.startMonth = 7;
    form.birthdays = false;
    expect(form.body?.options).toEqual({
      kind: 'calendar',
      year: 2027,
      start_month: 7,
      week_starts: 'sunday',
      holidays: true,
      birthdays: false,
    });
  });

  it('needs at least one print size, then sends the chosen ones and the border', () => {
    const form = new PrintCreateForm(profiles, {
      kind: 'prints',
      source: memory,
      year: 2027,
    });
    expect(form.problem).toBe('Choose at least one print size');
    expect(form.body).toBeNull();
    form.toggleSize('5x7');
    form.toggleSize('4x6');
    form.borderMm = 3;
    expect(form.problem).toBeNull();
    expect(form.body?.options).toEqual({
      kind: 'prints',
      size_ids: ['5x7', '4x6'],
      border_mm: 3,
    });
    form.toggleSize('5x7');
    expect(form.body?.options).toMatchObject({ size_ids: ['4x6'] });
  });

  it('builds a collage and a contact sheet', () => {
    const form = new PrintCreateForm(profiles, {
      kind: 'collage',
      source: memory,
      year: 2027,
    });
    expect(form.body?.options).toEqual({ kind: 'collage' });
    form.setKind('contact_sheet');
    form.columns = 6;
    form.dates = false;
    expect(form.body?.options).toEqual({
      kind: 'contact_sheet',
      columns: 6,
      file_names: true,
      dates: false,
    });
  });

  it('asks for a memory, an album or both ends of a range when the source is not given', () => {
    const form = new PrintCreateForm(profiles, {
      kind: 'book',
      source: null,
      year: 2027,
    });
    expect(form.problem).toBe('Choose a memory');
    form.sourceMode = 'album';
    expect(form.problem).toBe('Choose an album');
    form.albumId = 'a1';
    expect(form.body?.source).toEqual({
      memory_id: null,
      album_id: 'a1',
      range: null,
      selection: null,
    });
    form.sourceMode = 'range';
    expect(form.problem).toBe('Choose the first and the last day');
    form.rangeStart = '2026-06-10';
    form.rangeEnd = '2026-06-01';
    expect(form.problem).toBe('The last day is before the first day');
    form.rangeEnd = '2026-06-14';
    expect(form.body?.source).toEqual({
      memory_id: null,
      album_id: null,
      range: { start: '2026-06-10', end: '2026-06-14' },
      selection: null,
    });
  });
});
