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
