<script lang="ts">
  /**
   * The sticky Save / Discard footer of an editing page: it sticks to the bottom of the
   * scrolling pane and is exactly as wide as the content column above it (a card with its own
   * padding, not a bar that bleeds into the gutter). It says whether there is anything to save
   * and keeps Save the page's one primary action. Discard is hidden until something is dirty.
   */
  import Button from './Button.svelte';

  interface Props {
    dirty: boolean;
    saving?: boolean;
    onsave: () => void;
    ondiscard: () => void;
    /** What is dirty, in words (`3 shortcuts changed`); the default says unsaved changes. */
    message?: string;
    /** Why Save is off while there are changes (a refused draft): the served sentence. */
    blockedReason?: string;
  }
  let {
    dirty,
    saving = false,
    onsave,
    ondiscard,
    message,
    blockedReason,
  }: Props = $props();
</script>

<div
  class="sticky bottom-0 z-10 mt-4 flex items-center gap-3 rounded-card border border-line bg-surface-1/95 px-4 py-3 backdrop-blur"
  data-testid="save-bar"
>
  <span class="grow text-meta text-fg-2" role="status">
    {dirty ? (message ?? 'You have unsaved changes.') : 'No changes.'}
  </span>
  {#if dirty}
    <Button onclick={ondiscard} disabled={saving}>Discard</Button>
  {/if}
  <Button
    variant="primary"
    disabled={!dirty || saving || !!blockedReason}
    disabledReason={blockedReason ?? 'There are no changes to save.'}
    loading={saving}
    onclick={onsave}
  >
    Save
  </Button>
</div>
