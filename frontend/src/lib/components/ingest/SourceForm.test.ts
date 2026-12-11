import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { processingView } from '$lib/test/fixtures/processing';

vi.mock('$lib/api_processing', () => ({ getProcessing: vi.fn() }));

import { getProcessing } from '$lib/api_processing';
import { IngestSources } from '$lib/ingest/sourcesController.svelte';
import SourceForm from './SourceForm.svelte';

describe('SourceForm skip stages', () => {
  it('binds the ticked stages to the form, for every scan', async () => {
    vi.mocked(getProcessing).mockResolvedValue(processingView());
    const controller = new IngestSources();
    controller.openCreate();
    const el = mountUi(SourceForm, { controller });
    await vi.waitFor(() => {
      flushSync();
      expect(el.querySelector('[data-testid="skip-stages"]')).not.toBeNull();
    });
    expect(el.textContent).toContain('Skip for every scan');
    el.querySelector<HTMLInputElement>('[data-testid="skip-stage-signals"]')!.click();
    flushSync();
    expect(controller.form.skipped).toEqual(['signals']);
  });
});
