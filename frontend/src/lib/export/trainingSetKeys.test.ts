/** The lists of the training-set section take no key of the global keymap: Z belongs to the screen that owns it. */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';

vi.mock('$lib/api_cropRead', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_cropRead')>('$lib/api_cropRead');
  return { ...actual, getCrops: vi.fn() };
});

import { getCrops } from '$lib/api_cropRead';
import TrainingSetList from '$components/export/TrainingSetList.svelte';
import { crops, ObserverStub, page, tick } from '$components/export/trainingSetTestKit';
import { keyboardStore } from '$stores/keyboard.svelte';

vi.stubGlobal('IntersectionObserver', ObserverStub);

const mounted: ReturnType<typeof mount>[] = [];
afterEach(() => {
  while (mounted.length) unmount(mounted.pop()!);
  vi.restoreAllMocks();
});

describe('training-set lists and the keymap', () => {
  it('register no key action, however many are mounted', async () => {
    vi.mocked(getCrops).mockResolvedValue(page(crops('a')));
    const spy = vi.spyOn(keyboardStore, 'registerAction');
    const target = document.createElement('div');
    document.body.appendChild(target);
    for (const mode of ['in', 'out'] as const) {
      mounted.push(
        mount(TrainingSetList, {
          target,
          props: { mode, detectorIds: () => [], onchanged: () => {} },
        }),
      );
    }
    await tick();
    flushSync();
    expect(spy).not.toHaveBeenCalled();
    target.remove();
  });
});
