<script lang="ts">
  /**
   * "Split off": the chosen faces leave this person for a new person, optionally named. A
   * split has no Undo, so this is the one question; a later merge joins them again.
   */
  import Modal from '$components/Modal.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { splitPerson } from '$lib/api_libraryPeople';
  import { plural } from '$lib/format/plural';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    personId: string;
    faceIds: string[];
    onclose: () => void;
    /** The split went through: the screen reads its faces again. */
    onsplit: () => void;
  }
  let { personId, faceIds, onclose, onsplit }: Props = $props();

  let name = $state('');
  let busy = $state(false);

  async function submit(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    busy = true;
    try {
      const res = await splitPerson(personId, {
        face_ids: faceIds,
        new_name: name.trim() || null,
      });
      toastStore.success(
        `${plural(res.new_person.face_count, 'face')} split off into ${res.new_person.name ?? 'a new person'}`,
      );
      onsplit();
      onclose();
    } catch (err) {
      toastStore.error(apiErrorText(err));
    } finally {
      busy = false;
    }
  }
</script>

<Modal label="Split off a new person" onclose={busy ? undefined : onclose}>
  <h3 class="mb-3 text-title font-semibold text-fg-1">Split off a new person</h3>
  <form onsubmit={submit}>
    <p class="mb-3 text-body text-fg-2">
      {plural(faceIds.length, 'face')} will leave this person and become a new person.
    </p>
    <label class="mb-4 block text-body">
      <span class="mb-1 block text-meta text-fg-2">
        Name of the new person (optional)
      </span>
      <input
        type="text"
        class="input w-full"
        bind:value={name}
        maxlength="200"
        autocomplete="off"
        data-testid="split-name-input"
      />
      <span class="mt-1 block text-caption text-fg-3">
        Split cannot be undone with Undo; merge the two people to join them again.
      </span>
    </label>
    <div class="flex justify-end gap-2">
      <button type="button" class="btn" disabled={busy} onclick={onclose}>Cancel</button>
      <button
        type="submit"
        class="btn btn-primary"
        disabled={busy}
        aria-busy={busy}
        data-testid="split-confirm"
      >
        {busy ? 'Splitting…' : 'Split off'}
      </button>
    </div>
  </form>
</Modal>
