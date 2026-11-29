<script lang="ts">
  import Icon from '$components/ui/Icon.svelte';
  /**
   * One binding's keys as removable chips, the "Change" button that starts a
   * capture (and the capture prompt while it runs), and the row's own extras.
   */
  import type { Snippet } from 'svelte';
  import { focusOnMount } from '$lib/actions/focusOnMount';
  import { formatShortcutKeyName } from '$lib/keyboardDisplay';
  import type { KeymapCardController } from '$components/settings/keymap/keymapCardController.svelte';

  interface Props {
    ctl: KeymapCardController;
    keys: string[];
    /** What the keys do, in words: it names the row in every button's accessible name. */
    label: string;
    capturing: boolean;
    onremove: (key: string) => void;
    onstart: () => void;
    extra?: Snippet;
  }

  let { ctl, keys, label, capturing, onremove, onstart, extra }: Props = $props();
</script>

<div class="flex flex-wrap items-center gap-1">
  {#each keys as k (k)}
    <span
      class="flex items-center gap-1 rounded border border-line-strong bg-surface-1 py-0.5 pl-1.5 pr-0.5 text-accent-text"
    >
      {formatShortcutKeyName(k)}
      <button
        class="inline-flex size-6 items-center justify-center text-fg-3 hover:text-danger-text touch:size-11"
        aria-label={`Remove ${formatShortcutKeyName(k)} from ${label}`}
        title={`Remove ${formatShortcutKeyName(k)}`}
        onclick={() => onremove(k)}
      >
        <Icon name="x" size={14} />
      </button>
    </span>
  {/each}
  {#if capturing}
    <button
      data-capture
      use:focusOnMount
      class="rounded border border-accent bg-accent-soft px-1.5 py-0.5 text-accent-text"
      onkeydown={ctl.onCaptureKeydown}
      onblur={ctl.cancelCapture}
    >
      press a key…
    </button>
  {:else}
    <button
      class="min-h-6 rounded border border-line-strong px-1.5 py-0.5 text-fg-2 hover:text-white touch:min-h-11"
      aria-label="Change the shortcut for {label}"
      onclick={onstart}
    >
      Change
    </button>
  {/if}
  {@render extra?.()}
</div>
