/**
 * The acts on people. Confirming or rejecting faces applies at once, says what happened with the
 * served count and offers Undo through the recorded operation (`POST {L}/operations/{op_id}/undo`).
 * Hiding applies at once and Undo shows the people again. Merge, split and forget cannot be
 * undone, so their dialogs ask first. A write edits against the revision of the person it read.
 */
import { apiErrorText } from '$lib/api_errors';
import { undoLibraryOperation } from '$lib/api_library';
import { actOnFaces, getPerson, mergePeople, patchPerson } from '$lib/api_libraryPeople';
import { plural } from '$lib/format/plural';
import { toastStore } from '$stores/toast.svelte';

export type FaceVerdict = 'confirm' | 'reject';

const UNDO_TTL_MS = 8000;

/** What a person is called in a message: their name, or "this person" while unnamed. */
export function personLabel(name: string | null): string {
  return name ?? 'this person';
}

/** Applies `verdict` to `faceIds` of the person; `onchanged` re-reads the screen after the write
 *  and after an undo. False when the write failed (its served reason is shown). */
export async function judgeFaces(
  verdict: FaceVerdict,
  personId: string,
  name: string | null,
  faceIds: string[],
  onchanged: () => void,
): Promise<boolean> {
  try {
    const res = await actOnFaces(verdict, personId, { face_ids: faceIds });
    const faces = plural(res.n_faces, 'face');
    toastStore.push({
      kind: 'success',
      text:
        verdict === 'confirm'
          ? `${faces} confirmed as ${personLabel(name)}`
          : `${faces} marked as not ${personLabel(name)}`,
      ttl_ms: UNDO_TTL_MS,
      action:
        res.op_id === null
          ? undefined
          : { label: 'Undo', run: () => void undoOperation(res.op_id!).then(onchanged) },
    });
    onchanged();
    return true;
  } catch (e) {
    toastStore.error(apiErrorText(e));
    return false;
  }
}

/** Takes a recorded operation back (`POST {L}/operations/{op_id}/undo`); false, with the served
 *  reason shown, when it could not. */
export async function undoOperation(opId: string): Promise<boolean> {
  try {
    await undoLibraryOperation(opId);
    toastStore.success('Undone');
    return true;
  } catch (e) {
    toastStore.error(apiErrorText(e));
    return false;
  }
}

/** Merges `personIds` into `into` (one of them), editing against each person's current revision.
 *  The merged person on success; null when a read or the write failed (its reason is shown). */
export async function mergeInto(personIds: string[], into: string) {
  try {
    const people = await Promise.all(personIds.map((id) => getPerson(id)));
    const merged = await mergePeople({
      person_ids: personIds.filter((id) => id !== into),
      into_person_id: into,
      expected_revisions: Object.fromEntries(
        people.map((p) => [p.person_id, p.revision]),
      ),
    });
    toastStore.success(
      `${plural(personIds.length, 'person', 'people')} merged into ${personLabel(merged.name)}`,
    );
    return merged;
  } catch (e) {
    toastStore.error(apiErrorText(e));
    return null;
  }
}

/** Writes `change` to each person at the revision just read; false (reason shown, list read
 *  again) when a read or a write failed. */
async function patchEach(
  personIds: string[],
  change: { hidden: boolean } | { pinned: boolean },
  onchanged: () => void,
): Promise<boolean> {
  try {
    for (const id of personIds) {
      const person = await getPerson(id);
      await patchPerson(id, {
        name: null,
        hidden: null,
        cover_face_id: null,
        ...change,
        expected_revision: person.revision,
      });
    }
    return true;
  } catch (e) {
    toastStore.error(apiErrorText(e));
    onchanged();
    return false;
  }
}

/** Hides or shows people in the People list, with Undo; `onchanged` re-reads the list. */
export async function setPeopleHidden(
  personIds: string[],
  hidden: boolean,
  onchanged: () => void,
): Promise<boolean> {
  if (!(await patchEach(personIds, { hidden }, onchanged))) return false;
  const people = plural(personIds.length, 'person', 'people');
  toastStore.push({
    kind: 'success',
    text: hidden ? `${people} hidden from People` : `${people} shown in People`,
    ttl_ms: UNDO_TTL_MS,
    action: {
      label: 'Undo',
      run: () => void setPeopleHidden(personIds, !hidden, onchanged),
    },
  });
  onchanged();
  return true;
}

/** Pins people to the top of the People list, or unpins them, with Undo; `onchanged` re-reads
 *  the list. The server's own refusal (a limit on pinned people) is shown as it is served. */
export async function setPeoplePinned(
  personIds: string[],
  pinned: boolean,
  onchanged: () => void,
): Promise<boolean> {
  if (!(await patchEach(personIds, { pinned }, onchanged))) return false;
  const people = plural(personIds.length, 'person', 'people');
  toastStore.push({
    kind: 'success',
    text: pinned ? `${people} pinned to the top` : `${people} unpinned`,
    ttl_ms: UNDO_TTL_MS,
    action: {
      label: 'Undo',
      run: () => void setPeoplePinned(personIds, !pinned, onchanged),
    },
  });
  onchanged();
  return true;
}
