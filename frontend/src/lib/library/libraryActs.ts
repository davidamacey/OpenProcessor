/**
 * Running an act on the library selection: one write per part of the selection (the single
 * photos, then the chosen months), a message with the served count of what changed and an Undo
 * that undoes each recorded operation. A routine act applies at once; nothing here asks first.
 */
import type {
  LibraryOpResponse,
  LibrarySelection as WireSelection,
} from '$contracts/ts/libraryWire';
import { undoLibraryOperation } from '$lib/api_library';
import { apiErrorText } from '$lib/api_errors';
import { plural } from '$lib/format/plural';
import { toastStore } from '$stores/toast.svelte';

export interface Act {
  /** Writes one part of the selection. */
  write: (selection: WireSelection) => Promise<LibraryOpResponse>;
  /** What happened, for the served number of photos: "3 photos added to favourites". */
  done: (photos: string) => string;
}

export const UNDO_TTL_MS = 8000;

/** Runs `act` on every part, tells what changed and offers Undo; `onchanged` re-reads the
 *  screen after the write and after an undo. False when a write failed (its served reason is
 *  shown). */
export async function runAct(
  act: Act,
  parts: readonly WireSelection[],
  onchanged: () => void,
): Promise<boolean> {
  let photos = 0;
  const ops: string[] = [];
  try {
    for (const part of parts) {
      const res = await act.write(part);
      photos += res.n_photos;
      if (res.op_id) ops.push(res.op_id);
    }
  } catch (e) {
    toastStore.error(apiErrorText(e));
    if (ops.length > 0) onchanged();
    return false;
  }
  toastStore.push({
    kind: 'success',
    text: act.done(plural(photos, 'photo')),
    ttl_ms: UNDO_TTL_MS,
    ...(ops.length > 0
      ? { action: { label: 'Undo', run: () => void undoAll(ops, onchanged) } }
      : {}),
  });
  onchanged();
  return true;
}

async function undoAll(ops: readonly string[], onchanged: () => void): Promise<void> {
  try {
    for (const op of ops) await undoLibraryOperation(op);
    toastStore.success('Undone');
  } catch (e) {
    toastStore.error(apiErrorText(e));
  }
  onchanged();
}
