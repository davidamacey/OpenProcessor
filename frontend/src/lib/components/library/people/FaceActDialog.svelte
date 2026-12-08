<script lang="ts">
  /**
   * The question before a bulk act on faces: what the server counted (faces, photos, faces it
   * leaves as they are) and one button that writes it. A move asks for the person first. Nothing
   * here is counted by the page.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { FaceBulk } from '$lib/components/library/people/faceBulk.svelte';
  import PersonPicker from '$lib/components/library/people/PersonPicker.svelte';
  import { personLabel } from '$lib/components/library/people/peopleActs';
  import { plural } from '$lib/format/plural';

  interface Props {
    bulk: FaceBulk;
    personId: string;
    name: string | null;
  }
  let { bulk, personId, name }: Props = $props();

  const who = $derived(personLabel(name));
  const target = $derived(personLabel(bulk.into?.name ?? null));
  const preview = $derived(bulk.preview);
  const title = $derived(
    bulk.act === 'confirm'
      ? `Confirm as ${who}`
      : bulk.act === 'reject'
        ? `Not ${who}`
        : 'Move to another person',
  );
  const choosing = $derived(bulk.act === 'move' && bulk.into === null);
  const verb = $derived(
    bulk.act === 'confirm'
      ? `confirmed as ${who}`
      : bulk.act === 'reject'
        ? `marked as not ${who}; no grouping run puts them back`
        : `moved to ${target} and confirmed there`,
  );
  const nothing = $derived(preview !== null && preview.n_faces === 0);
</script>

<Modal
  label={title}
  onclose={bulk.working ? undefined : () => bulk.close()}
  data-testid="face-act-dialog"
>
  <h2 class="mb-3 text-title font-semibold text-fg-1">{title}</h2>
  {#if choosing}
    <p class="mb-3 text-body text-fg-2">Which person do the faces belong to?</p>
    <PersonPicker exceptId={personId} onpick={(p) => void bulk.choose(p)} />
  {:else if preview}
    <p class="mb-2 text-body text-fg-1" data-testid="face-act-count">
      {#if nothing}
        Nothing to change.
      {:else}
        {plural(preview.n_faces, 'face')} in {plural(preview.n_photos, 'photo')} will be
        {verb}.
      {/if}
    </p>
    {#if preview.n_skipped > 0}
      <p class="mb-2 text-body text-fg-2" data-testid="face-act-skipped">
        {plural(preview.n_skipped, 'face')} already confirmed as {who} stay as they are.
      </p>
    {/if}
    {#if !nothing}
      <p class="mb-2 text-meta text-fg-3">You can undo this right after.</p>
    {/if}
  {:else if bulk.working}
    <p class="mb-2 text-body text-fg-2" aria-live="polite">Counting the faces…</p>
  {/if}
  {#if bulk.error}
    <p class="mb-2 text-body text-danger-text" role="alert" data-testid="face-act-error">
      {bulk.error}
    </p>
  {/if}
  <div class="mt-4 flex justify-end gap-2">
    <Button disabled={bulk.working} onclick={() => bulk.close()}>Cancel</Button>
    {#if !choosing}
      <Button
        variant="primary"
        loading={bulk.working}
        disabled={preview === null || nothing}
        data-testid="face-act-confirm"
        onclick={() => void bulk.apply()}
      >
        {title}
      </Button>
    {/if}
  </div>
</Modal>
