import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { processingView, stageRows } from '$lib/test/fixtures/processing';

vi.mock('$lib/api_processing', () => ({ getProcessing: vi.fn() }));

import { getProcessing } from '$lib/api_processing';
import SkipStages from './SkipStages.svelte';

const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLInputElement>(`[data-testid="${id}"]`);

async function mountWith(rows = stageRows(), props: Record<string, unknown> = {}) {
  vi.mocked(getProcessing).mockResolvedValue(processingView({ stage_rows: rows }));
  const el = mountUi(SkipStages, props);
  await vi.waitFor(() => {
    flushSync();
    expect(q(el, 'skip-stages')).not.toBeNull();
  });
  return el;
}

describe('SkipStages', () => {
  it('lists only the stages the project has on', async () => {
    const rows = stageRows().map((r) => (r.stage === 'ocr' ? { ...r, on: false } : r));
    const el = await mountWith(rows);
    expect(q(el, 'skip-stage-faces')).not.toBeNull();
    expect(q(el, 'skip-stage-ocr')).toBeNull();
  });

  it('reports a ticked stage through the bound list and shows the served "also skips"', async () => {
    const el = await mountWith();
    // The bound list is read back through the heading's count.
    q(el, 'skip-stage-embed_frame')!.click();
    flushSync();
    expect(el.textContent).toContain('Skip for this run (1)');
    expect(q(el, 'skip-also-embed_frame')!.textContent).toContain('Duplicate stacks');
  });

  it('draws nothing when the choice cannot be read', async () => {
    vi.mocked(getProcessing).mockRejectedValue(new Error('down'));
    const el = mountUi(SkipStages, {});
    await new Promise((r) => setTimeout(r, 10));
    flushSync();
    expect(q(el, 'skip-stages')).toBeNull();
  });

  it('says why when it cannot be changed', async () => {
    const el = await mountWith(stageRows(), { unavailable: 'Not for direct uploads.' });
    expect(q(el, 'skip-stages-unavailable')!.textContent).toContain('direct uploads');
    expect(q(el, 'skip-stage-faces')).toBeNull();
  });
});
