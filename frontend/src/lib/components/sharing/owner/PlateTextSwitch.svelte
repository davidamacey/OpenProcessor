<script lang="ts">
  /**
   * The share's "include plate text" switch. Off by default: what is shared is the photos, and the
   * plates read in them stay with the library unless the person includes them for this share.
   */
  interface Props {
    checked: boolean;
    disabled?: boolean;
    testid: string;
    onchange: (checked: boolean) => void;
    /** A compact one-line row (a table of partners) instead of the label with its help. */
    compact?: boolean;
  }
  let { checked, disabled = false, testid, onchange, compact = false }: Props = $props();
</script>

<label
  class="flex gap-{compact ? '2' : '3'} text-body text-fg-1 touch:min-h-11 {compact
    ? 'items-center'
    : 'items-start'}"
>
  <input
    type="checkbox"
    class={compact ? '' : 'mt-1'}
    {checked}
    {disabled}
    data-testid={testid}
    onchange={(e) => onchange(e.currentTarget.checked)}
  />
  {#if compact}
    Include plate text
  {:else}
    <span>
      Include plate text
      <span class="block text-meta text-fg-2">
        The plates read in the photos are shown with them. Off, they stay private.
      </span>
    </span>
  {/if}
</label>
