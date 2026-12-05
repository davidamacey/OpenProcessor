/**
 * Choosing which photo of a duplicate group to keep. The group is also a library stack (same
 * lineage id), so the served best photo, the reasons for it and the keep write all come from the
 * stack routes: nothing is ranked here. The choice starts on the served best; "keep" asks the
 * served dry run for how many photos would go to the trash, and only a confirm writes.
 */
import type { Stack } from '$contracts/ts/libraryWire';
import { apiErrorText } from '$lib/api_errors';
import { getStack, keepStackTop } from '$lib/api_libraryStacks';
import { runAct } from '$lib/library/libraryActs';

export function createDuplicateKeepController(groupId: string, onkept: () => void) {
  let stack = $state.raw<Stack | null>(null);
  let loadError = $state<string | null>(null);
  let choice = $state<string | null>(null);
  let asking = $state<{ count: number } | null>(null);
  let askError = $state<string | null>(null);
  let busy = $state(false);
  const abort = new AbortController();

  async function load(): Promise<void> {
    loadError = null;
    try {
      stack = await getStack(groupId, abort.signal);
      choice = stack.top_image_id;
    } catch (e) {
      if (!abort.signal.aborted) loadError = apiErrorText(e);
    }
  }

  function reasonsOf(imageId: string): string[] {
    return stack?.members.find((m) => m.image_id === imageId)?.reasons ?? [];
  }

  function choose(imageId: string): void {
    choice = imageId;
  }

  /** The served count of photos that would go to the trash; nothing is written yet. */
  async function ask(): Promise<void> {
    if (busy || choice === null) return;
    busy = true;
    askError = null;
    try {
      const res = await keepStackTop(groupId, { dry_run: true, image_id: choice });
      asking = { count: res.n_photos };
    } catch (e) {
      askError = apiErrorText(e);
    } finally {
      busy = false;
    }
  }

  function cancel(): void {
    asking = null;
  }

  async function confirm(): Promise<void> {
    if (busy || choice === null || !stack) return;
    busy = true;
    const keep = choice;
    const members = stack.members.map((m) => m.image_id);
    try {
      await runAct(
        {
          write: () => keepStackTop(groupId, { dry_run: false, image_id: keep }),
          done: (photos) => `${photos} moved to trash, the chosen photo kept`,
        },
        [{ image_ids: members, filter: null, buckets: null }],
        onkept,
      );
    } finally {
      asking = null;
      busy = false;
    }
  }

  function dispose(): void {
    abort.abort();
  }

  return {
    get suggestedId() {
      return stack?.top_image_id ?? null;
    },
    get choice() {
      return choice;
    },
    get loadError() {
      return loadError;
    },
    get asking() {
      return asking;
    },
    get askError() {
      return askError;
    },
    get busy() {
      return busy;
    },
    load,
    reasonsOf,
    choose,
    ask,
    cancel,
    confirm,
    dispose,
  };
}

export type DuplicateKeepController = ReturnType<typeof createDuplicateKeepController>;
