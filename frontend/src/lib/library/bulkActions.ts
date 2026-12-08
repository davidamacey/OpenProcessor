/**
 * The one list of the bulk bar's More menu: the acts on a library selection that have no button
 * of their own. Each lane that owns an act appends its entry here (one entry each, nothing
 * else); the bar renders the list in order.
 */
import type { IconName } from '$components/ui/iconRegistry';
import { openAddToAlbum } from '$components/library/albums/openAddToAlbum';
import { openSendToProject } from '$components/library/send/openSend';
import type { AnnotationSet, LibrarySelection } from '$contracts/ts/libraryWire';
import { postAnnotations, postTrash } from '$lib/api_library';
import type { Act } from '$lib/library/libraryActs';
import { LOCK_ACT } from '$lib/library/lockedActs';

export interface BulkAction {
  id: string;
  label: string;
  icon?: IconName;
  /** The act on the selection, or `open` for an act that first asks in a dialog. */
  act?: Act;
  /** Opens that dialog on the selection, as the parts the server takes (`parts()` of it). */
  open?: (parts: LibrarySelection[]) => void;
}

const NO_CHANGE: AnnotationSet = {
  favourite: null,
  pick: null,
  archived: null,
  hidden: null,
};

/** An annotation act: set `change` on the selection, then say `done`. */
function annotate(change: Partial<AnnotationSet>, done: Act['done']): Act {
  return {
    write: (selection) =>
      postAnnotations({ selection, set: { ...NO_CHANGE, ...change }, dry_run: false }),
    done,
  };
}

/** The words of the acts every screen shares (the bar, the viewer, the people menu, the toasts). */
export const ACT_LABELS = {
  favourite: 'Add to favorites',
  unfavourite: 'Remove from favorites',
  trash: 'Move to trash',
  lock: 'Move to locked folder',
  hidePerson: 'Hide from people',
  showPerson: 'Show in people',
} as const;

/** The acts the bar and the keys run directly; the More menu lists the rest. */
export const ACTS = {
  favourite: annotate({ favourite: true }, (n) => `${n} added to favorites`),
  unfavourite: annotate({ favourite: false }, (n) => `${n} removed from favorites`),
  pick: annotate({ pick: 'pick' }, (n) => `${n} marked as picks`),
  reject: annotate({ pick: 'reject' }, (n) => `${n} marked as rejects`),
  unflag: annotate({ pick: 'none' }, (n) => `${n} no longer marked`),
  trash: {
    write: (selection) => postTrash({ selection, dry_run: false }),
    done: (n) => `${n} moved to trash`,
  },
  lock: LOCK_ACT,
} satisfies Record<string, Act>;

export const BULK_ACTIONS: BulkAction[] = [
  { id: 'album', label: 'Add to album', icon: 'album', open: openAddToAlbum },
  { id: 'unfavourite', label: ACT_LABELS.unfavourite, act: ACTS.unfavourite },
  { id: 'pick', label: 'Mark as pick', act: ACTS.pick },
  { id: 'reject', label: 'Mark as reject', act: ACTS.reject },
  { id: 'unflag', label: 'Clear pick or reject', act: ACTS.unflag },
  {
    id: 'archive',
    label: 'Archive',
    icon: 'archived',
    act: annotate({ archived: true }, (n) => `${n} archived`),
  },
  {
    id: 'hide',
    label: 'Hide',
    icon: 'eye-off',
    act: annotate({ hidden: true }, (n) => `${n} hidden`),
  },
  { id: 'send', label: 'Send to project', icon: 'send', open: openSendToProject },
  { id: 'lock', label: ACT_LABELS.lock, icon: 'lock', act: ACTS.lock },
];
