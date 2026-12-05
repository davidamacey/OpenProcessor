/**
 * A bulk act on faces: Yes, Not this person, or Move to another person. The selection is counted
 * first by the server (a dry run: how many faces, how many photos, how many it leaves as they
 * are) and the person confirms that count; the write is then ONE request. The grid changes before
 * the answer (the faces leave the list, or turn confirmed), and comes back as it was when the
 * server refuses; an Undo takes the recorded operation back and puts the faces where they were.
 * Nothing is counted, ranked or decided here: the numbers and refusals are the server's.
 */
import type { FaceCard, PeopleWriteResponse, Person } from '$contracts/ts/libraryWire';
import { apiErrorText } from '$lib/api_errors';
import { actOnFaces, moveFaces, type FaceBatch } from '$lib/api_libraryPeople';
import type { CursorList } from '$lib/components/library/people/cursorList.svelte';
import type { FaceSelection } from '$lib/components/library/people/faceSelection.svelte';
import { personLabel, undoOperation } from '$lib/components/library/people/peopleActs';
import { plural } from '$lib/format/plural';
import { toastStore } from '$stores/toast.svelte';

export type BulkAct = 'confirm' | 'reject' | 'move';

const UNDO_TTL_MS = 8000;

export interface FaceBulkDeps {
  personId: () => string;
  name: () => string | null;
  list: CursorList<FaceCard>;
  selection: FaceSelection;
  /** A yes takes a face off this list (the review band, the faces not yet confirmed); on a list
   *  that keeps it, the face turns confirmed in place. */
  yesLeaves: () => boolean;
  /** The person's own counts changed: read them again. */
  onchanged: () => void;
}

export class FaceBulk {
  /** The act whose dialog is open; null when none. */
  act = $state<BulkAct | null>(null);
  /** The person a move goes to. */
  into = $state<Pick<Person, 'person_id' | 'name'> | null>(null);
  /** What the server counted for the act (a dry run). */
  preview = $state<PeopleWriteResponse | null>(null);
  /** The count or the write is on its way. */
  working = $state(false);
  /** The act whose count or write is on its way; null when none. */
  running = $state<BulkAct | null>(null);
  /** Why the count or the write was refused, in the server's words. */
  error = $state<string | null>(null);
  readonly #deps: FaceBulkDeps;

  constructor(deps: FaceBulkDeps) {
    this.#deps = deps;
  }

  /** Opens the act: a yes or a no is counted at once; a move waits for the person (`choose`). */
  async open(act: BulkAct): Promise<void> {
    this.act = act;
    this.into = null;
    this.preview = null;
    this.error = null;
    if (act !== 'move') await this.#count();
  }

  async choose(person: Pick<Person, 'person_id' | 'name'>): Promise<void> {
    this.into = person;
    await this.#count();
  }

  close(): void {
    this.act = null;
    this.into = null;
    this.preview = null;
    this.error = null;
  }

  #send(
    act: BulkAct,
    into: Pick<Person, 'person_id'> | null,
    batch: FaceBatch,
  ): Promise<PeopleWriteResponse> {
    const id = this.#deps.personId();
    return act === 'move'
      ? moveFaces(id, into!.person_id, batch)
      : actOnFaces(act, id, batch);
  }

  async #count(): Promise<void> {
    this.working = true;
    this.running = this.act;
    this.error = null;
    try {
      this.preview = await this.#send(
        this.act!,
        this.into,
        this.#deps.selection.batch({ dry_run: true }),
      );
    } catch (e) {
      this.preview = null;
      this.error = apiErrorText(e);
    } finally {
      this.working = false;
      this.running = null;
    }
  }

  /** Writes the counted act. The faces leave (or turn confirmed) before the answer. */
  async apply(): Promise<void> {
    const { list, selection, yesLeaves, onchanged } = this.#deps;
    const act = this.act;
    const seen = this.preview;
    if (act === null || seen === null || this.working) return;
    // a whole list is written against the count it was shown (the faces the act leaves are in it)
    const batch = selection.batch({
      dry_run: false,
      ...(selection.whole ? { expected_count: seen.n_faces + seen.n_skipped } : {}),
    });
    const target = this.into;
    const chosen = (f: FaceCard): boolean => selection.has(f.face_id);
    const leaves = act !== 'confirm' || yesLeaves();
    const back = leaves
      ? list.withdraw(chosen, seen.n_faces + seen.n_skipped)
      : list.patch(chosen, (f) => ({ ...f, state: 'confirmed' }));
    this.working = true;
    this.running = act;
    const wording = this.#wording(act, target);
    this.close();
    try {
      const res = await this.#send(act, target, batch);
      selection.clear();
      toastStore.push({
        kind: 'success',
        text: wording(res),
        ttl_ms: UNDO_TTL_MS,
        action:
          res.op_id === null
            ? undefined
            : {
                label: 'Undo',
                run: () =>
                  void undoOperation(res.op_id!).then((undone) => {
                    if (!undone) return;
                    back();
                    onchanged();
                  }),
              },
      });
      onchanged();
    } catch (e) {
      back();
      toastStore.error(apiErrorText(e));
    } finally {
      this.working = false;
      this.running = null;
    }
  }

  #wording(
    act: BulkAct,
    target: Pick<Person, 'person_id' | 'name'> | null,
  ): (res: PeopleWriteResponse) => string {
    const who = personLabel(this.#deps.name());
    return (res) => {
      const faces = plural(res.n_faces, 'face');
      if (act === 'confirm') return `${faces} confirmed as ${who}`;
      if (act === 'reject') return `${faces} marked as not ${who}`;
      return `${faces} moved to ${personLabel(target?.name ?? null)}`;
    };
  }
}
