import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { setScopedPrefix } from '$lib/api';
import { laidOut } from '$lib/test/layout';
import { mountUi } from '$lib/test/mountUi';
import ImportRuns from './ImportRuns.svelte';

const getImports = vi.fn();
vi.mock('$lib/api_libraryTidy', () => ({
  getImports: (...a: unknown[]) => getImports(...a),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const LIST =
  'Imports run from the command line, outside this page. Run an import again to bring in changes.';
const EMPTY = 'Bring in a Google Takeout or an Immich library from the command line.';
const page = (rows: unknown[]) => ({
  next_cursor: null,
  total: rows.length,
  total_capped: false,
  total_unknown: false,
  imports: rows,
  sentence: rows.length ? LIST : EMPTY,
});

beforeEach(() => {
  getImports.mockReset();
  setScopedPrefix('/curation/projects/holiday');
});

laidOut();

describe('ImportRuns', () => {
  it('shows the served sentence and each item with its source and kind', async () => {
    getImports.mockResolvedValue(
      page([
        {
          source_kind: 'takeout',
          source_label: 'Google Takeout',
          subject_kind: 'album',
          subject_label: 'Album',
          source_ref: 'Google Photos/Trip',
          image_id: null,
          album_id: 'a1',
          imported_at: '2026-11-20T09:00:00Z',
          op_id: null,
        },
      ]),
    );
    const el = mountUi(ImportRuns, {});
    await settle();
    expect(el.querySelector('[data-testid="imports-sentence"]')!.textContent).toBe(LIST);
    const row = el.querySelector('[data-testid="import-row"]')!.textContent!;
    expect(row).toContain('Google Photos/Trip');
    expect(row).toContain('Google Takeout');
    expect(row).toContain('Album');
  });

  it('says why it is empty with the served sentence', async () => {
    getImports.mockResolvedValue(page([]));
    const el = mountUi(ImportRuns, {});
    await settle();
    expect(el.querySelector('[data-testid="empty-state"]')!.textContent).toContain(EMPTY);
    expect(
      el
        .querySelector<HTMLAnchorElement>('[data-testid="imports-guide"]')!
        .getAttribute('href'),
    ).toContain('/guides/library-import-export-health');
  });

  it('makes the guide the one primary act of the empty state', async () => {
    getImports.mockResolvedValue(page([]));
    const el = mountUi(ImportRuns, {});
    await settle();
    expect(
      el
        .querySelector('[data-testid="imports-guide"]')!
        .classList.contains('btn-primary'),
    ).toBe(true);
  });
});
