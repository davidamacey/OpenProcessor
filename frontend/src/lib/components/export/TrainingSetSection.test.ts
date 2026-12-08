import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';

vi.mock('$lib/api_export', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_export')>('$lib/api_export');
  return { ...actual, getTrainingSet: vi.fn(), saveTrainingDetectors: vi.fn() };
});
vi.mock('$lib/api_cropRead', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_cropRead')>('$lib/api_cropRead');
  return { ...actual, getCrops: vi.fn() };
});
vi.mock('$lib/api_cropWrites', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_cropWrites')>('$lib/api_cropWrites');
  return { ...actual, getExcludeReasons: vi.fn() };
});
vi.mock('$lib/api_select', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_select')>('$lib/api_select');
  return { ...actual, batchExcludeSelection: vi.fn(), batchUnexcludeSelection: vi.fn() };
});
vi.mock('$lib/labelOps/runLabelOp', () => ({ undoLabelOpToEnd: vi.fn() }));
vi.stubGlobal('IntersectionObserver', ObserverStub);

import { getTrainingSet, saveTrainingDetectors } from '$lib/api_export';
import { getCrops } from '$lib/api_cropRead';
import { getExcludeReasons } from '$lib/api_cropWrites';
import { batchExcludeSelection } from '$lib/api_select';
import { undoLabelOpToEnd } from '$lib/labelOps/runLabelOp';
import { ApiError } from '$lib/api_errors';
import TrainingSetSection from './TrainingSetSection.svelte';
import { crops, ObserverStub, page, REASONS, tick } from './trainingSetTestKit';
import { excludeReasonsStore } from '$stores/excludeReasons.svelte';
import { undoStore } from '$stores/undo.svelte';
import type { ExportStatus, TrainingSet } from '$lib/types_export';

const SET: TrainingSet = {
  revision: 2,
  detectors: [
    {
      id: 'yolo@1',
      name: 'yolo',
      version: '1',
      label: 'yolo 1',
      in_training_set: true,
      n_objects: 20,
      n_labelled: 5,
      counts_capped: false,
    },
    {
      id: 'yolo@2',
      name: 'yolo',
      version: '2',
      label: 'yolo 2',
      in_training_set: true,
      n_objects: 10,
      n_labelled: 0,
      counts_capped: false,
    },
    {
      id: 'old',
      name: 'old',
      version: '',
      label: 'old',
      in_training_set: false,
      n_objects: 7,
      n_labelled: 1,
      counts_capped: false,
    },
  ],
};

let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | null = null;
const q = (s: string) => target.querySelector<HTMLElement>(s);
const status = (over: Partial<ExportStatus> = {}): ExportStatus => ({
  status: 'success',
  last_run: null,
  n_objects: 30,
  n_objects_capped: false,
  ...over,
});

async function render(exportState: ExportStatus | null = status()) {
  const onchanged = vi.fn(async () => {});
  instance = mount(TrainingSetSection, { target, props: { exportState, onchanged } });
  await tick();
  await tick();
  flushSync();
  return { onchanged };
}

beforeEach(() => {
  excludeReasonsStore.reset();
  undoStore.clear();
  target = document.createElement('div');
  document.body.appendChild(target);
  vi.mocked(getTrainingSet).mockResolvedValue(structuredClone(SET));
  vi.mocked(getExcludeReasons).mockResolvedValue(REASONS);
  vi.mocked(getCrops).mockResolvedValue(page(crops('a', 'b')));
  vi.mocked(undoLabelOpToEnd).mockResolvedValue({
    op_id: 'op-1',
    dry_run: false,
    status: 'undone',
    matched: 2,
    restored: 2,
    already_undone: 0,
    kept_changed: 0,
    kept_holdout: 0,
    kept_stale_class: 0,
  });
});
afterEach(() => {
  if (instance) unmount(instance);
  instance = null;
  target.remove();
  vi.clearAllMocks();
});

describe('TrainingSetSection', () => {
  it('the count line is the served n_objects, "at least" when capped, absent when null', async () => {
    await render(status({ n_objects: 12000, n_objects_capped: true }));
    expect(q('[data-testid="training-set-count"]')!.textContent).toBe(
      'At least 12,000 objects would be written by an export',
    );
    unmount(instance!);
    instance = null;
    await render(status({ n_objects: null }));
    expect(q('[data-testid="training-set-count"]')).toBeNull();
  });

  it('mounts no list when the read fails or no detector holds objects', async () => {
    vi.mocked(getTrainingSet).mockRejectedValue(
      new ApiError(404, '/x', { detail: 'Not Found' }),
    );
    await render();
    expect(q('[data-testid="error-state"]')).not.toBeNull();
    expect(getCrops).not.toHaveBeenCalled();
    unmount(instance!);
    instance = null;

    vi.mocked(getTrainingSet).mockResolvedValue({ revision: 0, detectors: [] });
    await render();
    expect(q('[data-testid="empty-state"]')).not.toBeNull();
    expect(getCrops).not.toHaveBeenCalled();
  });

  it('fails closed when the server does not offer the left-out reason', async () => {
    vi.mocked(getExcludeReasons).mockResolvedValue([REASONS[0]!]);
    await render();
    expect(target.textContent).toContain('Leaving objects out is not available');
    expect(getCrops).not.toHaveBeenCalled();
  });

  it('the Detector control offers the served switched-on detectors and narrows both lists', async () => {
    await render();
    const select = q('[data-testid="training-set-detector"]') as HTMLSelectElement;
    expect([...select.options].map((o) => [o.value, o.textContent])).toEqual([
      ['', 'Every detector in the training set'],
      ['yolo@1', 'yolo 1'],
      ['yolo@2', 'yolo 2'],
    ]);
    vi.mocked(getCrops).mockClear();
    select.value = 'yolo@2';
    select.dispatchEvent(new Event('change', { bubbles: true }));
    await tick();
    flushSync();
    const filters = vi.mocked(getCrops).mock.calls.map((c) => c[0]);
    expect(filters).toHaveLength(2);
    expect(
      filters.every(
        (f) => (f as { detector_id?: string[] }).detector_id?.[0] === 'yolo@2',
      ),
    ).toBe(true);
    expect(
      filters.map((f) => (f as { in_training_set?: boolean }).in_training_set),
    ).toContain(true);
    expect(
      filters.map((f) => (f as { include_excluded?: boolean }).include_excluded),
    ).toContain(true);
  });

  it('a save reloads the lists and calls onchanged', async () => {
    vi.mocked(saveTrainingDetectors).mockResolvedValue({
      revision: 3,
      excluded_detectors: ['yolo@1', 'old'],
    });
    const { onchanged } = await render();
    vi.mocked(getCrops).mockClear();
    (q('[data-testid="training-set-switch"]') as HTMLInputElement).click();
    await tick();
    await tick();
    flushSync();
    expect(saveTrainingDetectors).toHaveBeenCalledWith({
      excluded_detectors: ['yolo@1', 'old'],
      expected_revision: 2,
    });
    expect(onchanged).toHaveBeenCalled();
    expect(vi.mocked(getCrops).mock.calls.length).toBeGreaterThanOrEqual(2);
  });

  it('Undo is off until this section acts, then undoes its own entry, not a newer one', async () => {
    vi.mocked(batchExcludeSelection)
      .mockResolvedValueOnce({ dry_run: true, selected: 2 })
      .mockResolvedValueOnce({
        excluded: 2,
        updated_ids: ['a', 'b'],
        errors: 0,
        op_id: 'op-1',
      });
    const { onchanged } = await render();
    const undo = q('[data-testid="training-set-undo"]') as HTMLButtonElement;
    expect(undo.getAttribute('aria-disabled')).toBe('true');

    q('[data-testid="training-set-act-in"]')!.click();
    await tick();
    flushSync();
    [...document.querySelectorAll<HTMLButtonElement>('[role="dialog"] button')]
      .at(-1)!
      .click();
    await tick();
    await tick();
    flushSync();
    expect(onchanged).toHaveBeenCalled();
    expect(undo.getAttribute('aria-disabled')).toBeNull();

    undoStore.recordLabelOp('other-screen-op', []);
    onchanged.mockClear();
    undo.click();
    await tick();
    await tick();
    flushSync();

    expect(undoLabelOpToEnd).toHaveBeenCalledTimes(1);
    expect(undoLabelOpToEnd).toHaveBeenCalledWith('op-1', false);
    expect(undoStore.stack.map((e) => e.op_id)).toEqual(['other-screen-op']);
    expect(onchanged).toHaveBeenCalled();
    expect(undo.getAttribute('aria-disabled')).toBe('true');
  });

  it('Undo goes off when another screen already undid the entry', async () => {
    vi.mocked(batchExcludeSelection)
      .mockResolvedValueOnce({ dry_run: true, selected: 2 })
      .mockResolvedValueOnce({
        excluded: 2,
        updated_ids: ['a'],
        errors: 0,
        op_id: 'op-1',
      });
    await render();
    q('[data-testid="training-set-act-in"]')!.click();
    await tick();
    flushSync();
    [...document.querySelectorAll<HTMLButtonElement>('[role="dialog"] button')]
      .at(-1)!
      .click();
    await tick();
    await tick();
    flushSync();
    const undo = q('[data-testid="training-set-undo"]') as HTMLButtonElement;
    expect(undo.getAttribute('aria-disabled')).toBeNull();
    undoStore.clear();
    flushSync();
    expect(undo.getAttribute('aria-disabled')).toBe('true');
  });
});
