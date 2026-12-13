import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import {
  ALL_STAGES,
  effect,
  processingView,
  servedView,
  stageRows,
} from '$lib/test/fixtures/processing';
import type { BackfillRunner } from '$lib/processing/backfillRunner.svelte';
import BackfillSteps from './BackfillSteps.svelte';
import PresetCard from './PresetCard.svelte';
import ProcessingEffects from './ProcessingEffects.svelte';
import StagesCard from './StagesCard.svelte';
import StageOffBanner from './StageOffBanner.svelte';
import StageRow from './StageRow.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$lib/api_processing', () => ({ getProcessing: vi.fn() }));
vi.mock('$lib/projectPaths', () => ({ projectHref: (p: string) => `/p/demo${p}` }));

import { getProcessing } from '$lib/api_processing';

const labels = Object.fromEntries(stageRows().map((r) => [r.stage, r.label]));
const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);

describe('PresetCard', () => {
  it('lists the stages of the served set in plain words and picks on press', () => {
    const onpick = vi.fn();
    const preset = processingView().presets.find((p) => p.name === 'photo_library')!;
    const el = mountUi(PresetCard, { preset, labels, selected: false, onpick });
    expect(q(el, 'preset-stages-photo_library')!.textContent).toContain('Faces');
    expect(q(el, 'preset-stages-photo_library')!.textContent).not.toContain(
      'Find objects',
    );
    q(el, 'preset-pick-photo_library')!.click();
    expect(onpick).toHaveBeenCalledOnce();
  });

  it('shows the served reason and cannot be picked when unavailable', () => {
    const onpick = vi.fn();
    const preset = servedView('workspace_detect_cluster_label').presets.find(
      (x) => x.name === 'photo_library',
    )!;
    const el = mountUi(PresetCard, { preset, labels, selected: false, onpick });
    expect(q(el, 'preset-unavailable-photo_library')!.textContent).toContain(
      'cannot use this preset',
    );
    q(el, 'preset-pick-photo_library')!.click();
    expect(onpick).not.toHaveBeenCalled();
  });
});

describe('StageRow', () => {
  it('shows the served needs and needed-by and reports a toggle', () => {
    const onchange = vi.fn();
    const row = stageRows().find((r) => r.stage === 'near_duplicates')!;
    const el = mountUi(StageRow, { row, labels, checked: true, onchange });
    expect(q(el, 'stage-needs-near_duplicates')!.textContent).toContain(
      'Whole-photo vectors',
    );
    q(el, 'stage-switch-near_duplicates')!.click();
    expect(onchange).toHaveBeenCalledWith(false);
  });

  it('shows a served any-of need as one line naming every alternative', () => {
    const row = stageRows().find((r) => r.stage === 'embed_crops')!;
    const el = mountUi(StageRow, { row, labels, checked: true, onchange: vi.fn() });
    const text = q(el, 'stage-needs-any-embed_crops')!.textContent!;
    expect(text).toContain('Needs one of');
    expect(text).toContain(labels.detect);
    expect(text).toContain(labels.pose);
    expect(q(el, 'stage-needs-embed_crops')).toBeNull();
  });

  it('keeps an unavailable stage off and says why', () => {
    const row = {
      ...stageRows()[0]!,
      available: false,
      unavailable_reason: 'This server has no detector.',
    };
    const el = mountUi(StageRow, { row, labels, checked: false, onchange: vi.fn() });
    expect((q(el, 'stage-switch-detect') as HTMLInputElement).disabled).toBe(true);
    expect(q(el, 'stage-unavailable-detect')!.textContent).toContain('no detector');
  });
});

describe('ProcessingEffects', () => {
  it('draws one warning per lost feature, from the served sentence', () => {
    const el = mountUi(ProcessingEffects, {
      effects: [
        effect({ available: false, sentence: 'Text is not read.' }),
        effect({ feature: 'people', label: 'People' }),
      ],
    });
    expect(q(el, 'processing-effect-text_search')!.textContent).toContain(
      'Text is not read.',
    );
    expect(q(el, 'processing-effect-people')).toBeNull();
  });

  it('draws nothing when every feature works', () => {
    expect(
      q(mountUi(ProcessingEffects, { effects: [effect()] }), 'processing-effects'),
    ).toBeNull();
  });
});

describe('StageOffBanner', () => {
  it('shows the served sentence of a lost feature it is about, and a link', async () => {
    vi.mocked(getProcessing).mockResolvedValue(
      processingView({
        stages: ALL_STAGES,
        effects: [
          effect({ available: false, sentence: 'Served: text is not read.' }),
          effect({ feature: 'people', available: false, sentence: 'Other screen.' }),
        ],
      }),
    );
    const el = mountUi(StageOffBanner, {
      features: ['search_by_meaning', 'text_search'],
    });
    await vi.waitFor(() => {
      flushSync();
      expect(q(el, 'stage-off-banner')).not.toBeNull();
    });
    expect(q(el, 'stage-off-banner')!.textContent).toContain('Served: text is not read.');
    expect(q(el, 'stage-off-banner')!.textContent).not.toContain('Other screen.');
    expect(q(el, 'stage-off-banner-link')!.getAttribute('href')).toBe(
      '/p/demo/settings/processing',
    );
  });

  it('draws nothing when the feature works or the choice cannot be read', async () => {
    vi.mocked(getProcessing).mockRejectedValue(new Error('down'));
    const el = mountUi(StageOffBanner, { features: ['text_search'] });
    await new Promise((r) => setTimeout(r, 10));
    flushSync();
    expect(q(el, 'stage-off-banner')).toBeNull();
  });
});

describe('BackfillSteps', () => {
  it('draws the served sentence with one button that runs the step', async () => {
    const steps = servedView('library_saved_with_backfill').backfill;
    const run = vi.fn(async () => {});
    const runner = { states: {}, busy: () => false, run } as unknown as BackfillRunner;
    const el = mountUi(BackfillSteps, { steps, runner });
    expect(q(el, 'backfill-step-detect')!.textContent).toContain(steps[0]!.sentence);
    q(el, 'backfill-run-near_duplicates')!.click();
    expect(run).toHaveBeenCalledWith(steps.find((s) => s.stage === 'near_duplicates'));
  });

  it('shows the job status beside a started step and disables its button', () => {
    const steps = servedView('library_saved_with_backfill').backfill;
    const runner = {
      states: { detect: { phase: 'running', status: 'running' } },
      busy: (s: string) => s === 'detect',
      run: vi.fn(),
    } as unknown as BackfillRunner;
    const el = mountUi(BackfillSteps, { steps, runner });
    expect(q(el, 'backfill-status-detect')!.textContent).toContain('running');
    expect((q(el, 'backfill-run-detect') as HTMLButtonElement).disabled).toBe(true);
    expect((q(el, 'backfill-run-faces') as HTMLButtonElement).disabled).toBe(false);
  });

  it('draws nothing without steps', () => {
    const runner = {
      states: {},
      busy: () => false,
      run: vi.fn(),
    } as unknown as BackfillRunner;
    expect(
      q(mountUi(BackfillSteps, { steps: [], runner }), 'processing-backfill'),
    ).toBeNull();
  });
});

describe('StagesCard', () => {
  it('lists the stages the choice has on and crosses out the skipped ones and what needs them', async () => {
    vi.mocked(getProcessing).mockResolvedValue(
      processingView({ stages: { ...ALL_STAGES, ocr: false } }),
    );
    const el = mountUi(StagesCard, { skipped: ['detect'] });
    await new Promise((r) => setTimeout(r, 10));
    flushSync();
    expect(q(el, 'rail-stage-ocr')).toBeNull();
    expect(q(el, 'rail-stage-faces')!.dataset.skipped).toBe('false');
    // Served `needed_by` of detect: region and object vectors; of those, clusters.
    for (const stage of ['detect', 'region', 'embed_crops', 'clustering'])
      expect(q(el, `rail-stage-${stage}`)!.dataset.skipped).toBe('true');
    expect(q(el, 'rail-stages-skipped')).not.toBeNull();
  });

  it('draws nothing when the choice cannot be read', async () => {
    vi.mocked(getProcessing).mockRejectedValue(new Error('down'));
    const el = mountUi(StagesCard, {});
    await new Promise((r) => setTimeout(r, 10));
    flushSync();
    expect(q(el, 'ingest-rail-stages')).toBeNull();
  });
});
