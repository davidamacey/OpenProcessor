<script lang="ts">
  /**
   * The frame of every metadata edit: a title, one line of help, the edit's own fields, then
   * what the edit would do to the photos (the server's dry run: how many photos change and
   * a few before and after), and Cancel and the verb that applies it. Apply stays off until a
   * dry run has shown a change, so nothing is written unseen. Esc and Cancel close it and focus
   * returns to what opened it.
   */
  import type { Snippet } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { plural } from '$lib/format/plural';
  import type { EditSession } from '$lib/library/metadataEdit.svelte';
  import { describeChange } from '$lib/library/metadataFormat';

  interface Props {
    title: string;
    help: string;
    session: EditSession;
    /** The button that writes the edit, as a verb: "Change capture time". */
    applyLabel: string;
    /** The fields describe a valid edit. */
    valid: boolean;
    onapply: () => void;
    onclose: () => void;
    /** What the preview says while no valid edit is entered. */
    idleText?: string;
    /** Why Apply is off while the fields are not a valid edit, in this dialog's words. */
    disabledReason?: string;
    children: Snippet;
  }
  let {
    title,
    help,
    session,
    applyLabel,
    valid,
    onapply,
    onclose,
    idleText = 'Fill in the fields to see what this will change.',
    disabledReason = 'Fill in the fields first',
    children,
  }: Props = $props();

  const preview = $derived(session.preview);
  const busy = $derived(session.status === 'applying');
  const canApply = $derived(
    valid && session.status === 'ready' && preview !== null && preview.n_media > 0,
  );
  const reason = $derived(
    !valid
      ? disabledReason
      : session.status === 'checking'
        ? 'Checking what this will change'
        : preview !== null && preview.n_media === 0
          ? 'This would not change any photo'
          : session.status === 'failed'
            ? 'Fix what the message above says'
            : undefined,
  );
</script>

<Modal
  label={title}
  onclose={busy ? undefined : onclose}
  panelClass="max-h-[90vh] w-full max-w-lg overflow-y-auto rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
  data-dialog="edit"
  data-testid="edit-dialog"
>
  <h2 class="text-title font-semibold text-fg-1">{title}</h2>
  <p class="mt-1 mb-4 text-meta text-fg-2">{help}</p>

  <div class="flex flex-col gap-3">
    {@render children()}
  </div>

  <div
    class="mt-4 rounded-card border border-line bg-surface-1 p-3"
    aria-live="polite"
    data-testid="edit-preview"
  >
    <h3 class="mb-1 text-body font-semibold text-fg-1">What will change</h3>
    {#if !valid}
      <p class="text-meta text-fg-3" data-testid="edit-preview-idle">{idleText}</p>
    {:else if session.status === 'failed'}
      <p class="text-meta text-danger-text" role="alert" data-testid="edit-error">
        {session.error}
      </p>
    {:else if session.status === 'checking' || session.status === 'idle'}
      <div class="flex flex-col gap-1.5" data-testid="edit-preview-loading">
        <Skeleton class="h-4 w-2/3" />
        <Skeleton class="h-4 w-1/2" />
      </div>
    {:else if preview}
      {#if preview.n_media === 0}
        <p class="text-meta text-warn-text" data-testid="edit-preview-count">
          This would not change any photo.
        </p>
      {:else}
        <p class="text-meta text-fg-2" data-testid="edit-preview-count">
          This changes {plural(preview.n_media, 'photo')}{preview.samples.length <
          preview.n_media
            ? `. Here are ${preview.samples.length}:`
            : ':'}
        </p>
        <ul class="mt-2 flex flex-col gap-2" data-testid="edit-samples">
          {#each preview.samples as sample, i (sample.media_id)}
            <li class="text-meta" data-testid="edit-sample">
              {#if preview.samples.length > 1}
                <span class="text-fg-3">Photo {i + 1}</span>
              {/if}
              {#each describeChange(sample) as row (row.label)}
                <p class="text-fg-2">
                  <span class="text-fg-3">{row.label}:</span>
                  {row.before}
                  <span class="text-fg-3">to</span>
                  <span class="text-fg-1">{row.after}</span>
                </p>
              {/each}
            </li>
          {/each}
        </ul>
      {/if}
    {/if}
  </div>

  <div class="mt-4 flex justify-end gap-2">
    <Button class="max-md:min-h-11" onclick={onclose} disabled={busy}>Cancel</Button>
    <Button
      class="max-md:min-h-11"
      variant="primary"
      loading={busy}
      disabled={!canApply}
      title={reason}
      data-testid="edit-apply"
      onclick={onapply}>{applyLabel}</Button
    >
  </div>
</Modal>
