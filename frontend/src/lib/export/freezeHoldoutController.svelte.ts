/**
 * /export's test-holdout freeze: the confirm modal's state and
 * `POST {API_PREFIX}/test_holdout/freeze`. The modal is the one confirmation; a refreeze
 * (a holdout already exists) sends `?force=true`. A photo with one held-out object goes to the test
 * set whole, so the modal shows the served preview's photo count and waits for it before it freezes.
 */
import { apiErrorText } from '$lib/api_errors';
import { freezeTestHoldout, previewTestHoldoutFreeze } from '$lib/api_export';
import { nearDupStaleLevels } from '$lib/nearDup/staleRefusal';
import { createNearDupRefreshController } from '$lib/nearDup/nearDupRefreshController.svelte';
import { toastStore } from '$stores/toast.svelte';
import type { TestHoldoutFreezePreview } from '$lib/types_export';

export const PREVIEW_DEBOUNCE_MS = 300;

/** `loadAll` re-reads the page's data after a successful freeze. */
export function createFreezeHoldoutController(loadAll: () => Promise<void>) {
  let freezeOpen = $state<boolean>(false);
  let freezePercent = $state<number>(10);
  let freezeBusy = $state<boolean>(false);
  let freezeForce = $state<boolean>(false);
  let preview = $state<TestHoldoutFreezePreview | null>(null);
  let previewError = $state<string | null>(null);
  let previewTimer: ReturnType<typeof setTimeout> | null = null;
  let previewAbort: AbortController | null = null;
  const nearDup = createNearDupRefreshController(() => void loadPreview());

  function stopPreview(): void {
    if (previewTimer) clearTimeout(previewTimer);
    previewTimer = null;
    previewAbort?.abort();
    preview = null;
    previewError = null;
  }

  async function loadPreview(): Promise<void> {
    stopPreview();
    const mine = new AbortController();
    previewAbort = mine;
    try {
      const served = await previewTestHoldoutFreeze(
        { percent: freezePercent, force: freezeForce || undefined },
        mine.signal,
      );
      if (!mine.signal.aborted) preview = served;
    } catch (e) {
      if (mine.signal.aborted) return;
      const levels = nearDupStaleLevels(e);
      if (levels) nearDup.show(levels);
      else previewError = apiErrorText(e);
    }
  }

  function openFreeze(opts: { refreeze?: boolean } = {}): void {
    freezePercent = 10;
    freezeForce = opts.refreeze === true;
    nearDup.clear();
    freezeOpen = true;
    void loadPreview();
  }

  function closeFreeze(): void {
    if (freezeBusy) return;
    nearDup.dispose();
    stopPreview();
    freezeOpen = false;
  }

  async function submitFreeze(): Promise<void> {
    if (!preview || freezeBusy) return;
    freezeBusy = true;
    try {
      const res = await freezeTestHoldout({
        percent: freezePercent,
        force: freezeForce || undefined,
      });
      toastStore.success(
        `Frozen: ${res.n_frozen} objects across ${res.n_classes_covered} classes via ` +
          `${res.selection} (min ${res.min_per_class}/class)` +
          (res.moved_by_near_dup
            ? `, ${res.moved_by_near_dup} pulled in as near-duplicates.`
            : '.'),
      );
      freezeOpen = false;
      await loadAll();
    } catch (e) {
      const levels = nearDupStaleLevels(e);
      if (levels) nearDup.show(levels);
      else toastStore.error(`Freeze failed: ${apiErrorText(e)}`);
    } finally {
      freezeBusy = false;
    }
  }

  return {
    get freezeOpen() {
      return freezeOpen;
    },
    get freezePercent() {
      return freezePercent;
    },
    set freezePercent(v: number) {
      freezePercent = v;
      stopPreview();
      previewTimer = setTimeout(() => void loadPreview(), PREVIEW_DEBOUNCE_MS);
    },
    /** What the freeze would move at this percent; null until the server has said. */
    get preview() {
      return preview;
    },
    get previewError() {
      return previewError;
    },
    get freezeForce() {
      return freezeForce;
    },
    get freezeBusy() {
      return freezeBusy;
    },
    nearDup,
    openFreeze,
    closeFreeze,
    submitFreeze,
  };
}

export type FreezeHoldoutController = ReturnType<typeof createFreezeHoldoutController>;
