<script lang="ts">
  /**
   * "Merge people": the chosen people become one. The person to keep is picked here (the first
   * named person to start with); the others' faces move to them. A merge has no Undo, so this
   * is the one question, and it says so; faces can be split off the merged person afterwards.
   */
  import Modal from '$components/Modal.svelte';
  import type { PersonCard } from '$contracts/ts/libraryWire';
  import FaceImage from '$lib/components/library/people/FaceImage.svelte';
  import { mergeInto } from '$lib/components/library/people/peopleActs';
  import { plural } from '$lib/format/plural';

  interface Props {
    people: PersonCard[];
    onclose: () => void;
    /** The merge went through: the screen reads its list again. */
    onmerged: () => void;
  }
  let { people, onclose, onmerged }: Props = $props();

  // the dialog opens on a fixed choice of people

  // svelte-ignore state_referenced_locally
  let keep = $state((people.find((p) => p.name) ?? people[0]!).person_id);
  let busy = $state(false);

  const kept = $derived(people.find((p) => p.person_id === keep));
  const label = (p: PersonCard): string => p.name ?? 'Unnamed person';

  async function merge(): Promise<void> {
    busy = true;
    const merged = await mergeInto(
      people.map((p) => p.person_id),
      keep,
    );
    busy = false;
    if (merged) {
      onmerged();
      onclose();
    }
  }
</script>

<Modal label="Merge people" onclose={busy ? undefined : onclose}>
  <h3 class="mb-3 text-title font-semibold text-fg-1">Merge people</h3>
  <fieldset class="mb-4">
    <legend class="mb-1 text-body text-fg-2">
      {plural(people.length, 'person', 'people')} become one. Which one do you keep?
    </legend>
    <div class="flex flex-col gap-1" role="radiogroup" aria-label="The person to keep">
      {#each people as p (p.person_id)}
        <label
          class="flex min-h-11 cursor-pointer items-center gap-3 rounded-control border px-2 py-1 {keep ===
          p.person_id
            ? 'border-accent-line bg-accent-soft'
            : 'border-line hover:bg-surface-2'}"
        >
          <input
            type="radio"
            class="size-6 shrink-0"
            name="keep"
            value={p.person_id}
            checked={keep === p.person_id}
            onchange={() => (keep = p.person_id)}
          />
          <FaceImage url={p.cover_url} size={96} class="size-10 shrink-0 rounded-full" />
          <span class="min-w-0 flex-1 truncate text-body text-fg-1" title={label(p)}>
            {label(p)}
          </span>
          <span class="text-meta text-fg-2 tabular-nums">
            {plural(p.photo_count, 'photo')}
          </span>
        </label>
      {/each}
    </div>
    <p class="mt-2 text-meta text-fg-3">
      Merging cannot be undone with Undo, but you can split faces off the merged person
      again.
    </p>
  </fieldset>
  <div class="flex justify-end gap-2">
    <button type="button" class="btn" disabled={busy} onclick={onclose}>Cancel</button>
    <button
      type="button"
      class="btn btn-primary"
      disabled={busy}
      aria-busy={busy}
      data-testid="merge-confirm"
      onclick={() => void merge()}
    >
      {busy ? 'Merging…' : `Merge into ${kept ? label(kept) : 'one person'}`}
    </button>
  </div>
</Modal>
