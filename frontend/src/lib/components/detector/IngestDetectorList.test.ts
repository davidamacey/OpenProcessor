import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import IngestDetectorList from './IngestDetectorList.svelte';
import type { IngestDetectorSpec, IngestProfileFieldSchema } from '$lib/types_detector';

let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | undefined;

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target?.remove();
});

function spec(model: string, output: 'fused' | 'raw' = 'fused'): IngestDetectorSpec {
  return {
    model,
    version: '1',
    input_size: null,
    labels_path: '',
    confidence_floor: null,
    batch_limit: null,
    output,
  };
}

function outputRow(scope: 'main' | 'later', help: string): IngestProfileFieldSchema {
  return {
    scope,
    field: 'output',
    label: 'Output',
    type: 'string',
    default: 'fused',
    min: null,
    max: null,
    help,
    choices: ['fused', 'raw'],
  };
}

function render(over: Record<string, unknown> = {}) {
  const calls = {
    onadd: vi.fn(),
    onremove: vi.fn(),
    onmove: vi.fn(),
    onoutput: vi.fn(),
    onretry: vi.fn(),
  };
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(IngestDetectorList, {
    target,
    props: {
      view: 'ready',
      detectors: [spec('yolo_main'), spec('face_det', 'raw')],
      mainOutputRow: outputRow('main', 'The main detector serves fused boxes only.'),
      laterOutputRow: outputRow('later', 'Fused: ready to use. Raw: needs suppression.'),
      maxDetectors: 3,
      modelChoices: [
        { id: 'yolo_main', label: 'yolo_main' },
        { id: 'face_det', label: 'face_det' },
        { id: 'text_det', label: 'text_det (promoted)' },
      ],
      cost: {
        model_calls_per_photo: 2,
        cost_sentence: 'Two detectors, two model calls per photo.',
        main_change_sentence: null,
      },
      issues: [],
      editable: true,
      saveState: 'idle',
      ...calls,
      ...over,
    },
  });
  flushSync();
  return calls;
}

const q = (sel: string) => target.querySelector<HTMLElement>(sel);
const qa = (sel: string) => [...target.querySelectorAll<HTMLElement>(sel)];
const rows = () => qa('[data-testid="detector-row"]');

describe('IngestDetectorList', () => {
  it('shows the first entry as the main detector with a fixed output, and no switch anywhere', () => {
    render();
    expect(rows()).toHaveLength(2);
    expect(rows()[0]!.textContent).toContain('Main detector');
    expect(rows()[1]!.textContent).not.toContain('Main detector');
    expect(rows()[0]!.querySelector('select')).toBeNull();
    expect(
      rows()[0]!.querySelector('[data-testid="detector-output-fixed"]')!.textContent,
    ).toBe('Fused');
    expect(target.querySelector('input[type="checkbox"], [role="switch"]')).toBeNull();
  });

  it('a later entry chooses fused or raw from the served choices', () => {
    const c = render();
    const sel = rows()[1]!.querySelector('select')!;
    expect([...sel.options].map((o) => o.value)).toEqual(['fused', 'raw']);
    expect(sel.value).toBe('raw');
    sel.value = 'fused';
    sel.dispatchEvent(new Event('change', { bubbles: true }));
    expect(c.onoutput).toHaveBeenCalledWith(1, 'fused');
  });

  it('shows the served cost sentence and the served output help', () => {
    render();
    expect(q('[data-testid="cost-sentence"]')!.textContent).toBe(
      'Two detectors, two model calls per photo.',
    );
    expect(q('[data-testid="detector-output-help"]')!.textContent).toContain(
      'Fused: ready',
    );
    expect(q('[data-testid="main-change-sentence"]')).toBeNull();
  });

  it('shows the main change sentence only when it is served', () => {
    render({
      cost: {
        model_calls_per_photo: 2,
        cost_sentence: 'Two.',
        main_change_sentence: 'Photos already here were found by another detector.',
      },
    });
    expect(q('[data-testid="main-change-sentence"]')!.textContent).toContain(
      'found by another detector',
    );
  });

  it('adds the chosen detector and offers only those not yet listed', () => {
    const c = render();
    const choice = q('[data-testid="detector-choice"]') as HTMLSelectElement;
    expect([...choice.options].map((o) => o.value)).toEqual(['', 'text_det']);
    const add = q('[data-testid="detector-add-button"]') as HTMLButtonElement;
    expect(add.disabled).toBe(true);
    choice.value = 'text_det';
    choice.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
    expect(add.disabled).toBe(false);
    add.click();
    expect(c.onadd).toHaveBeenCalledWith('text_det');
  });

  it('removes an entry', () => {
    const c = render();
    (rows()[1]!.querySelector('[data-testid="detector-remove"]') as HTMLElement).click();
    expect(c.onremove).toHaveBeenCalledWith(1);
  });

  it('reorders with the move buttons, which are real buttons a key press reaches', () => {
    const c = render();
    const up = rows()[1]!.querySelector<HTMLButtonElement>('[data-move="up"]')!;
    const down = rows()[0]!.querySelector<HTMLButtonElement>('[data-move="down"]')!;
    expect(up.tagName).toBe('BUTTON');
    expect(up.getAttribute('aria-label')).toBe('Move face_det up');
    expect(
      rows()[0]!.querySelector<HTMLButtonElement>('[data-move="up"]')!.disabled,
    ).toBe(true);
    expect(
      rows()[1]!.querySelector<HTMLButtonElement>('[data-move="down"]')!.disabled,
    ).toBe(true);
    up.click();
    down.click();
    expect(c.onmove).toHaveBeenNthCalledWith(1, 1, 0);
    expect(c.onmove).toHaveBeenNthCalledWith(2, 0, 1);
  });

  it('at the served cap add is disabled and the text says why, with the served number', () => {
    render({ detectors: [spec('a'), spec('b'), spec('c')], maxDetectors: 3 });
    const add = q('[data-testid="detector-add-button"]') as HTMLButtonElement;
    expect(add.disabled).toBe(true);
    expect(q('[data-testid="detector-cap-help"]')!.textContent).toContain(
      'at most 3 detectors',
    );
    expect(add.parentElement!.getAttribute('title')).toContain('at most 3');
  });

  it('read-only: no add control and every row control disabled', () => {
    render({ editable: false });
    expect(q('[data-testid="detector-add"]')).toBeNull();
    for (const b of qa('[data-testid="detector-remove"], [data-move]')) {
      expect((b as HTMLButtonElement).disabled).toBe(true);
    }
    expect(rows()[1]!.querySelector('select')!.disabled).toBe(true);
  });

  it('puts a served issue under its own entry and others under the list', () => {
    render({
      issues: [
        {
          code: 'ingest_profile_field_invalid',
          id: 'a',
          severity: 'error',
          field: 'detectors[1].model',
          message: "'face_det' is not loaded",
          detail: {},
          bypassable: false,
        },
        {
          code: 'ingest_profile_field_invalid',
          id: 'b',
          severity: 'error',
          field: 'detectors',
          message: 'too many detectors',
          detail: {},
          bypassable: false,
        },
      ],
    });
    expect(rows()[1]!.textContent).toContain("'face_det' is not loaded");
    expect(rows()[0]!.textContent).not.toContain('not loaded');
    expect(q('[data-testid="detector-list"]')!.textContent).toContain(
      'too many detectors',
    );
  });

  it('empty: says why and what to do next', () => {
    render({ detectors: [] });
    expect(q('[data-testid="empty-state"]')!.textContent).toContain('no detectors');
    expect(rows()).toHaveLength(0);
    expect(q('[data-testid="detector-add"]')).not.toBeNull();
  });

  it('loading shows a skeleton of the list, error shows the served sentence and a retry', () => {
    render({ view: 'loading' });
    expect(q('[role="status"][aria-label="Loading"]')).not.toBeNull();
    unmount(instance!);
    target.remove();
    const c = render({ view: 'error', error: 'The profile service is down.' });
    expect(q('[data-testid="error-state-message"]')!.textContent).toBe(
      'The profile service is down.',
    );
    [...target.querySelectorAll('button')]
      .find((b) => b.textContent!.includes('Retry'))!
      .click();
    expect(c.onretry).toHaveBeenCalled();
  });

  it('says whether the draft is unsaved, saving or saved', () => {
    for (const [state, text] of [
      ['unsaved', 'Unsaved changes'],
      ['saving', 'Saving the profile'],
      ['saved', 'Saved'],
    ] as const) {
      render({ saveState: state });
      expect(q('[data-testid="detector-save-state"]')!.textContent!.trim()).toBe(text);
      unmount(instance!);
      instance = undefined;
      target.remove();
    }
  });

  it('a failed model list is said, not hidden', () => {
    render({ modelChoices: [], modelError: 'Triton is down.' });
    expect(q('[data-testid="detector-model-error"]')!.textContent).toContain(
      'Triton is down.',
    );
  });
});
