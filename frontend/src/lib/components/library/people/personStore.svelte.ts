/**
 * One person as the person's page and the review screen show them: the served card with the
 * counts and the revision. A write sends the revision it edited against; when the server refuses
 * it (someone changed the person since) the served reason is shown and the person is read again.
 */
import type { BirthDate, Person, PersonPatch } from '$contracts/ts/libraryWire';
import { apiErrorText } from '$lib/api_errors';
import { getPerson, patchPerson } from '$lib/api_libraryPeople';
import { toastStore } from '$stores/toast.svelte';

/** What a write may change: a name, hidden or not, the cover face, pinned or not. */
export type PersonChange = Partial<
  Pick<PersonPatch, 'name' | 'hidden' | 'cover_face_id' | 'pinned'>
>;

export class PersonStore {
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  error = $state<unknown>(null);
  person = $state.raw<Person | null>(null);

  readonly #id: string;
  #ctrl = new AbortController();

  constructor(personId: string) {
    this.#id = personId;
  }

  /** Reads the person. `quiet` keeps the card on screen until the fresh one arrives. */
  async load(quiet = false): Promise<void> {
    this.#ctrl.abort();
    this.#ctrl = new AbortController();
    const signal = this.#ctrl.signal;
    if (!quiet) this.status = 'loading';
    this.error = null;
    try {
      this.person = await getPerson(this.#id, signal);
      this.status = 'ready';
    } catch (e) {
      if (signal.aborted) return;
      this.error = e;
      this.status = 'failed';
    }
  }

  /** Writes `change` against the revision on screen; the new card replaces the old one. False
   *  when the server refused it (its reason is shown). */
  async change(change: PersonChange): Promise<boolean> {
    const current = this.person;
    if (!current) return false;
    try {
      this.person = await patchPerson(this.#id, {
        name: null,
        hidden: null,
        cover_face_id: null,
        ...change,
        expected_revision: current.revision,
      });
      return true;
    } catch (e) {
      toastStore.error(apiErrorText(e));
      void this.load(true);
      return false;
    }
  }

  /** Sets the birth date, or clears it with null. The server's own sentence when it refuses a date (a day the
   *  month lacks, a date in the future) comes back as `error`; the card stays as it was. */
  async setBirthDate(
    birth: BirthDate | null,
  ): Promise<{ ok: true } | { ok: false; error: string }> {
    const current = this.person;
    if (!current) return { ok: false, error: 'The person is not loaded.' };
    try {
      this.person = await patchPerson(this.#id, {
        name: null,
        hidden: null,
        cover_face_id: null,
        birth_date: birth,
        expected_revision: current.revision,
      });
      return { ok: true };
    } catch (e) {
      void this.load(true);
      return { ok: false, error: apiErrorText(e) };
    }
  }

  dispose(): void {
    this.#ctrl.abort();
  }
}
