/**
 * The two acts on the locked folder, as the library's `Act` so the bulk bar, the viewer and the
 * locked list run them the way they run every act: one write per part of the selection, the
 * served count, Undo where the server recorded the move, and a refresh.
 */
import type { LibraryOpResponse } from '$contracts/ts/libraryWire';
import {
  moveIntoLocked,
  moveOutOfLocked,
  type LockedMoveAnswer,
} from '$lib/api_libraryLocked';
import type { Act } from '$lib/library/libraryActs';

function asOp(answer: LockedMoveAnswer): LibraryOpResponse {
  return {
    dry_run: answer.dry_run,
    n_photos: answer.count,
    changes: {},
    op_id: answer.op_id,
    job_id: null,
  };
}

export const LOCK_ACT: Act = {
  write: async (selection) => asOp(await moveIntoLocked(selection)),
  done: (photos) => `${photos} moved to the locked folder`,
};

export const UNLOCK_ACT: Act = {
  write: async (selection) => asOp(await moveOutOfLocked(selection)),
  done: (photos) => `${photos} moved out of the locked folder`,
};
