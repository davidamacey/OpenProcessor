/**
 * The acts of the collection screens that belong to one list alone: they run through
 * `runAct` like the bulk bar's, so each one tells the served count and offers Undo.
 */
import { postAnnotations } from '$lib/api_library';
import { removeFromAlbum } from '$lib/api_libraryCollections';
import type { Act } from '$lib/library/libraryActs';

/** Hidden photos go back to Photos. */
export const UNHIDE: Act = {
  write: (selection) =>
    postAnnotations({
      selection,
      set: { favourite: null, pick: null, archived: null, hidden: false },
      dry_run: false,
    }),
  done: (n) => `${n} unhidden`,
};

/** Archived photos go back to Photos. */
export const UNARCHIVE: Act = {
  write: (selection) =>
    postAnnotations({
      selection,
      set: { favourite: null, pick: null, archived: false, hidden: null },
      dry_run: false,
    }),
  done: (n) => `${n} unarchived`,
};

/** Takes the photos out of one album; they stay in the library. */
export function removeFromAlbumAct(albumId: string): Act {
  return {
    write: (selection) => removeFromAlbum(albumId, { selection, dry_run: false }),
    done: (n) => `${n} removed from the album`,
  };
}
