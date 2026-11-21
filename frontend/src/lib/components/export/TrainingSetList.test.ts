import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';

vi.mock('$lib/api_cropRead', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_cropRead')>('$lib/api_cropRead');
  return { ...actual, getCrops: vi.fn() };
});
vi.mock('$lib/api_select', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_select')>('$lib/api_select');
  return { ...actual, batchExcludeSelection: vi.fn(), batchUnexcludeSelection: vi.fn() };
});

import { getCrops } from '$lib/api_cropRead';
import { batchExcludeSelection, batchUnexcludeSelection } from '$lib/api_select';
import TrainingSetList from './TrainingSetList.svelte';
import { crops, ObserverStub, page, REASONS, tick } from './trainingSetTestKit';
import { excludeReasonsStore } from '$stores/excludeReasons.svelte';
import { keyboardStore } from '$stores/keyboard.svelte';
import { undoStore } from '$stores/undo.svelte';

vi.stubGlobal('IntersectionObserver', ObserverStub);

let target: HTMLDivElement;
const mounted: ReturnType<typeof mount>[] = [];
const q = (s: string) => target.querySelector<HTMLElement>(s);

function mountList(mode: 'in' | 'out', ids: string[] = []) {
  const onchanged = vi.fn();
  mounted.push(
    mount(TrainingSetList, {
      target,
      props: { mode, detectorIds: () => ids, onchanged },
    }),
  );
  return { onchanged };
}

beforeEach(() => {
  excludeReasonsStore.reasons = REASONS;
  undoStore.clear();
  target = document.createElement('div');
  document.body.appendChild(target);
  vi.mocked(getCrops).mockResolvedValue(page(crops('a', 'b')));
});
afterEach(() => {
  while (mounted.length) unmount(mounted.pop()!);
  target.remove();
  excludeReasonsStore.reasons = [];
  vi.clearAllMocks();
});

const apply = () =>
  [...document.querySelectorAll<HTMLButtonElement>('[role="dialog"] button')].at(-1)!;

describe('TrainingSetList', () => {
  it('"in" reads in_training_set=true and acts exclude with the left-out reason', async () => {
    vi.mocked(batchExcludeSelection)
      .mockResolvedValueOnce({ dry_run: true, selected: 2 })
      .mockResolvedValueOnce({
        excluded: 2,
        updated_ids: ['a', 'b'],
        errors: 0,
        op_id: 'op-1',
      });
    const { onchanged } = mountList('in', ['yolo@2']);
    await tick();
    flushSync();
    expect(vi.mocked(getCrops).mock.calls[0]![0]).toMatchObject({
      in_training_set: true,
      detector_id: ['yolo@2'],
    });
    expect(q('h3')!.textContent).toBe('In the training set');

    q('[data-testid="training-set-act-in"]')!.click();
    await tick();
    flushSync();
    expect(batchExcludeSelection).toHaveBeenLastCalledWith(
      { filter: { in_training_set: true, detectors: ['yolo@2'] } },
      'left_out_of_training',
      true,
      expect.anything(),
    );
    expect(
      document.querySelector('[data-testid="selection-confirm"]')!.textContent,
    ).toContain('It leaves the training set.');
    apply().click();
    await tick();
    flushSync();
    expect(onchanged).toHaveBeenCalledTimes(1);
    expect(onchanged.mock.calls[0]![0]).toBe(undoStore.stack[0]);
    expect(undoStore.stack[0]).toMatchObject({ kind: 'label_op', op_id: 'op-1' });
  });

  it('"out" reads excluded_reason with include_excluded and acts unexclude', async () => {
    vi.mocked(batchUnexcludeSelection)
      .mockResolvedValueOnce({ dry_run: true, selected: 2 })
      .mockResolvedValueOnce({
        unexcluded: 2,
        updated_ids: ['a', 'b'],
        errors: 0,
        op_id: 'op-2',
      });
    const { onchanged } = mountList('out');
    await tick();
    flushSync();
    expect(vi.mocked(getCrops).mock.calls[0]![0]).toEqual({
      excluded_reason: ['left_out_of_training'],
      include_excluded: true,
      limit: 200,
    });
    expect(q('h3')!.textContent).toBe('Left out by you');

    q('[data-testid="training-set-act-out"]')!.click();
    await tick();
    flushSync();
    expect(batchUnexcludeSelection).toHaveBeenLastCalledWith(
      { filter: { excluded_reason: ['left_out_of_training'] }, include_excluded: true },
      true,
      expect.anything(),
    );
    apply().click();
    await tick();
    expect(onchanged).toHaveBeenCalledTimes(1);
  });

  it('registers no key action, however many lists are mounted', async () => {
    const spy = vi.spyOn(keyboardStore, 'registerAction');
    mountList('in');
    mountList('out');
    await tick();
    flushSync();
    expect(spy).not.toHaveBeenCalled();
  });

  it('shows the empty state and disables the act when the list is empty', async () => {
    vi.mocked(getCrops).mockResolvedValue(page([]));
    mountList('out');
    await tick();
    flushSync();
    expect(q('[data-testid="empty-state"]')!.textContent).toContain(
      'You have not left anything out',
    );
    expect(
      (q('[data-testid="training-set-act-out"]') as HTMLButtonElement).disabled,
    ).toBe(true);
  });

  it('shows the served failure with Retry', async () => {
    vi.mocked(getCrops).mockRejectedValueOnce(new Error('index down'));
    mountList('in');
    await tick();
    flushSync();
    expect(q('[data-testid="error-state-message"]')!.textContent).toContain('index down');
  });
});
