import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import type { PrintOutput } from '$contracts/ts/libraryWire';
import OutputStatus from './OutputStatus.svelte';

vi.mock('$lib/api', () => ({ resolveApiUrl: (u: string) => `http://api${u}` }));

const q = <T extends HTMLElement>(testid: string) =>
  document.querySelector<T>(`[data-testid="${testid}"]`);
const out = (over: Partial<PrintOutput & { layout_revision: number }> = {}) =>
  ({
    output_id: 'o1',
    status: 'done',
    progress: 1,
    media: 'pdf',
    size_bytes: 1000,
    page_count: 2,
    warnings: [],
    warnings_total: 0,
    warnings_note: null,
    file_url: '/files/o1',
    created_at: '2026-12-01T10:00:00Z',
    ...over,
  }) as PrintOutput;

describe('OutputStatus', () => {
  it('shows a running export with its progress', () => {
    mountUi(OutputStatus, {
      output: out({ status: 'running', progress: 0.5, file_url: null }),
      revision: 3,
    });
    expect(q('export-status')!.textContent).toContain('Exporting');
    expect(q<HTMLProgressElement>('export-progress')!.value).toBe(0.5);
    expect(q('export-download')).toBeNull();
  });

  it('shows the served warnings of a failed export', () => {
    mountUi(OutputStatus, {
      output: out({
        status: 'failed',
        file_url: null,
        warnings: [
          {
            code: 'x',
            sentence: 'The file was too large.',
            page_id: null,
            slot_id: null,
          },
        ],
      }),
      revision: 3,
    });
    expect(q('export-status')!.textContent).toContain('The export failed');
    expect(q('export-status')!.textContent).toContain('The file was too large.');
  });

  it('shows the served sentence when the warnings are only the first ones', () => {
    mountUi(OutputStatus, {
      output: out({
        warnings_total: 1638,
        warnings_note: 'Showing the first 1,000 of 1,638 notes.',
      }),
      revision: 3,
    });
    expect(q('export-warnings-note')!.textContent).toContain(
      'Showing the first 1,000 of 1,638 notes.',
    );
  });

  it('shows a sentence once however many places it was served for', () => {
    const note = { code: 'print_text_shortened', sentence: 'A text was shortened.' };
    mountUi(OutputStatus, {
      output: out({
        warnings: [
          { ...note, page_id: 'page-0001', slot_id: null },
          { ...note, page_id: 'page-0001', slot_id: null },
          { ...note, page_id: 'page-0002', slot_id: null },
        ],
      }),
      revision: 3,
    });
    expect(q('export-status')!.textContent!.split('A text was shortened.')).toHaveLength(
      2,
    );
  });

  it('shows no note when every warning is listed', () => {
    mountUi(OutputStatus, { output: out(), revision: 3 });
    expect(q('export-warnings-note')).toBeNull();
  });

  it('marks a file made from an earlier layout as out of date and offers no download', () => {
    mountUi(OutputStatus, { output: out({ layout_revision: 2 }), revision: 3 });
    expect(q('export-stale')).not.toBeNull();
    expect(q('export-download')).toBeNull();
  });

  it('offers the download of a file made from this layout', () => {
    mountUi(OutputStatus, { output: out({ layout_revision: 3 }), revision: 3 });
    expect(q('export-stale')).toBeNull();
    expect(q('export-download')).not.toBeNull();
  });
});
