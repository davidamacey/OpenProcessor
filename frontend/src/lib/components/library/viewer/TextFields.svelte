<script lang="ts">
  /**
   * The title and the caption of a photo, edited in place: Edit swaps the two lines for fields,
   * Save writes only what changed (an empty field clears it) and offers Undo. The server says
   * why a text is refused, and it is shown under the fields.
   */
  import { untrack } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import { postText } from '$lib/api_libraryMetadata';
  import { EditSession } from '$lib/library/metadataEdit.svelte';

  interface Props {
    mediaId: string;
    title: string | null;
    caption: string | null;
    onchanged: () => void;
  }
  let { mediaId, title, caption, onchanged }: Props = $props();

  let editing = $state(false);
  let titleDraft = $state('');
  let captionDraft = $state('');
  const session = new EditSession();

  function edit(): void {
    titleDraft = untrack(() => title ?? '');
    captionDraft = untrack(() => caption ?? '');
    session.reset();
    editing = true;
  }

  // Only what was changed is sent; null leaves a field alone.
  const request = $derived({
    selection: { media_ids: [mediaId], filter: null },
    title: titleDraft !== (title ?? '') ? titleDraft : null,
    caption: captionDraft !== (caption ?? '') ? captionDraft : null,
  });
  const changed = $derived(request.title !== null || request.caption !== null);

  async function save(): Promise<void> {
    const ok = await session.apply(
      (dry) => postText({ ...request, dry_run: dry }),
      (n) => `Title and caption changed for ${n}`,
      onchanged,
    );
    if (ok) editing = false;
  }
</script>

{#if editing}
  <form
    class="flex flex-col gap-2"
    data-testid="text-form"
    onsubmit={(e) => {
      e.preventDefault();
      void save();
    }}
  >
    <label class="text-meta text-fg-2">
      Title
      <input
        class="input mt-1 w-full"
        type="text"
        maxlength="500"
        data-testid="title-input"
        bind:value={titleDraft}
      />
    </label>
    <label class="text-meta text-fg-2">
      Caption
      <textarea
        class="input mt-1 w-full"
        rows="3"
        maxlength="5000"
        data-testid="caption-input"
        bind:value={captionDraft}></textarea>
    </label>
    <p class="text-meta text-fg-3">Leave a field empty to remove its text.</p>
    {#if session.status === 'failed'}
      <p class="text-meta text-danger-text" role="alert" data-testid="text-error">
        {session.error}
      </p>
    {/if}
    <div class="flex justify-end gap-2">
      <Button onclick={() => (editing = false)} disabled={session.status === 'applying'}>
        Cancel
      </Button>
      <Button
        variant="primary"
        type="submit"
        loading={session.status === 'applying'}
        disabled={!changed}
        title={changed ? undefined : 'Change the title or the caption first'}
        data-testid="text-save"
      >
        Save title and caption
      </Button>
    </div>
  </form>
{:else}
  <Button size="sm" variant="ghost" icon="pencil" data-testid="text-edit" onclick={edit}>
    Edit title and caption
  </Button>
{/if}
