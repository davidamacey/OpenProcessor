import { flushSync } from 'svelte';
import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { catalogModel, servedCatalog, UPLOADED } from '$lib/test/fixtures/modelCatalog';
import ModelCatalogTable from './ModelCatalogTable.svelte';
import CardMemoryBar from './CardMemoryBar.svelte';

const q = (id: string) =>
  document.body.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const sw = (name: string) => q(`model-switch-${name}`) as HTMLInputElement;

function mount(over: Record<string, unknown> = {}) {
  const served = servedCatalog();
  const props = {
    groups: served.groups,
    models: served.models,
    isOn: (m: { on: boolean }) => m.on,
    saving: false,
    busy: null,
    answer: null,
    projects: [
      { slug: 'demo', display_name: 'Demo' },
      { slug: 'lib', display_name: 'My library' },
    ],
    defaultSlug: 'lib',
    ontoggle: vi.fn(),
    onload: vi.fn(),
    onunload: vi.fn(),
    ondelete: vi.fn(),
    onuse: vi.fn(),
    ...over,
  };
  mountUi(ModelCatalogTable, props);
  return props;
}

describe('ModelCatalogTable', () => {
  it('draws the groups in the served order and leaves out an empty one', () => {
    mount();
    const titles = [...document.body.querySelectorAll('h2')].map((h) =>
      h.textContent?.trim(),
    );
    expect(titles).toEqual([
      'Loaded together for the library',
      'Add-ons',
      'Your detectors',
    ]);
  });

  it('a row shows its purpose, stages, state and served memory words', () => {
    mount();
    const row = q('model-row-plate_detector')!;
    for (const text of [
      'Plate finder',
      'Add-on',
      'Finds number plates.',
      'Faces',
      'Not loaded',
      'not measured yet',
    ])
      expect(row.textContent).toContain(text);
  });

  it('every switch has the model as its name and reports the new value', () => {
    const props = mount();
    const plate = sw('plate_detector');
    expect(plate.getAttribute('role')).toBe('switch');
    expect(plate.getAttribute('aria-label')).toBe('Plate finder');
    expect(plate.checked).toBe(false);
    plate.click();
    flushSync();
    expect(props.ontoggle).toHaveBeenCalledWith('plate_detector', true);
  });

  it('a locked row cannot be switched and says why', () => {
    const props = mount();
    const locked = sw('yolo26_small_trt');
    expect(locked.disabled).toBe(true);
    const why = document.getElementById(locked.getAttribute('aria-describedby')!)!;
    expect(why.textContent).toContain('It is the item detector of this deployment.');
    locked.click();
    expect(props.ontoggle).not.toHaveBeenCalled();
  });

  it('a refusal is on the row it is about, with its figures and the loaded models', () => {
    mount({
      answer: {
        name: 'plate_detector',
        words: 'No room on the card.',
        refused: true,
        neededMib: 1600,
        freeMib: 300,
        resident: [
          { name: 'scrfd', mib: 1200, heldBy: 'in_use' },
          { name: 'gone_model', mib: null, heldBy: 'in_callers_list' },
          { name: 'idle_model', mib: 300, heldBy: null },
        ],
      },
    });
    const box = q('model-answer-plate_detector')!;
    expect(box.getAttribute('role')).toBe('alert');
    expect(box.textContent).toContain('No room on the card.');
    expect(box.textContent).toContain('Needs 1.6 GB; 300 MiB free.');
    expect(box.textContent).toContain(
      'Loaded now: Face finder (1.2 GB, in use), gone_model (needed by this call), idle_model (300 MiB)',
    );
    expect(q('model-answer-scrfd')).toBeNull();
  });

  it('no switch moves while a change is saved', () => {
    mount({ saving: true });
    expect(sw('scrfd').disabled).toBe(true);
  });

  it('an uploaded detector shows its task, classes and users, and can be used and deleted', () => {
    const props = mount();
    const row = q('model-row-widgets_v1')!;
    for (const text of [
      'Uploaded',
      'Finds widgets on a belt.',
      'Task: detect',
      'widget',
      'gadget',
      'Ingest profile belt of the project demo',
      'and 2 more',
    ])
      expect(row.textContent).toContain(text);
    const chooser = q('model-use-project-widgets_v1') as HTMLSelectElement;
    expect(chooser.value).toBe('lib');
    chooser.value = 'demo';
    chooser.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
    q('model-use-widgets_v1')!.click();
    expect(props.onuse).toHaveBeenCalledWith('widgets_v1', 'demo');
    q('model-delete-widgets_v1')!.click();
    expect(props.ondelete).toHaveBeenCalledWith('widgets_v1');
  });

  it('a built-in model is neither deleted nor added to a profile here', () => {
    mount();
    expect(q('model-delete-scrfd')).toBeNull();
    expect(q('model-use-scrfd')).toBeNull();
  });

  it('a loaded model is unloaded, an unloaded one is loaded', () => {
    const props = mount();
    q('model-unload-scrfd')!.click();
    q('model-load-plate_detector')!.click();
    expect(props.onunload).toHaveBeenCalledWith('scrfd');
    expect(props.onload).toHaveBeenCalledWith('plate_detector');
  });

  it('a model being converted shows its progress and cannot be loaded or used', () => {
    const converting = catalogModel({
      ...UPLOADED,
      built: false,
      state: null,
      conversion: {
        state: 'exporting',
        step: 'engine',
        progress: 40,
        code: null,
        words: 'Building the engine',
      },
    });
    mount({ models: [converting] });
    const row = q('model-row-widgets_v1')!;
    expect(row.textContent).toContain('Building the engine');
    expect(row.querySelector('progress')!.value).toBe(40);
    expect(q('model-load-widgets_v1')).toBeNull();
    expect(q('model-use-widgets_v1')).toBeNull();
  });
});

describe('CardMemoryBar', () => {
  it('shows the served figures, words and other services', () => {
    mountUi(CardMemoryBar, { card: servedCatalog().card });
    const text = q('card-memory')!.textContent!;
    for (const part of [
      'Example GPU',
      '12.0 GB',
      '4.0 GB',
      '1.0 GB',
      '7.0 GB',
      'Free for models before what other services',
      'The local VLM also holds memory here.',
    ])
      expect(text).toContain(part);
    expect(q('card-memory-engine')!.style.width).toBe('33.3333%');
  });

  it('says what is not known and draws no bar without a total', () => {
    mountUi(CardMemoryBar, {
      card: {
        ...servedCatalog().card,
        total_mib: null,
        engine_mib: null,
        free_for_models_mib: null,
        words: 'The card is not known yet.',
      },
    });
    expect(q('card-memory')!.textContent).toContain('The card is not known yet.');
    expect(q('card-memory')!.textContent).toContain('not known');
    expect(q('card-memory-engine')).toBeNull();
  });
});
