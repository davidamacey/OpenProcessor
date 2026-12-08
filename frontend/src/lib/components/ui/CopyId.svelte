<script lang="ts">
  /**
   * Where an id lives (UX rule 3.2): never in the visible text, only behind a small info button
   * that opens a tooltip panel with the id and a Copy button. `what` names the id in words
   * ("Project address", "Metadata reader version"). The button's accessible name carries the id
   * itself ("Show Project address: street-cars"), so a column of them reads as different buttons
   * to a screen reader; the tooltip stays the short "Show the <what>". It is inline, so it stays
   * on the line of the label it follows instead of dropping onto its own.
   */
  import Button from './Button.svelte';
  import Popover from './Popover.svelte';
  import Icon from './Icon.svelte';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    /** What the id is, in words. */
    what: string;
    value: string;
  }
  let { what, value }: Props = $props();

  // "Show the project address": the noun is sentence case in the middle of a sentence, but an
  // acronym ("GPS track id") keeps its capitals.
  const tooltip = $derived(
    `Show the ${/^[A-Z][a-z]/.test(what) ? what[0]!.toLowerCase() + what.slice(1) : what}`,
  );

  async function copy(): Promise<void> {
    try {
      await navigator.clipboard.writeText(value);
      toastStore.success(`${what} copied`);
    } catch {
      toastStore.error(`${what} could not be copied`);
    }
  }
</script>

<Popover label={what} panelClass="w-72 p-3" rootClass="inline-block align-middle">
  {#snippet trigger({ attrs })}
    <button
      type="button"
      class="btn-ghost btn-sm btn-icon"
      aria-label="Show {what}: {value}"
      title={tooltip}
      data-testid="copy-id-open"
      {...attrs}
    >
      <Icon name="info" size={14} />
    </button>
  {/snippet}
  <p class="mb-1 text-meta text-fg-2">{what}</p>
  <div class="flex items-center gap-2">
    <code
      class="min-w-0 flex-1 text-meta break-all text-fg-1"
      data-testid="copy-id-value"
    >
      {value}
    </code>
    <Button
      size="sm"
      icon="copy"
      aria-label="Copy: {what}"
      data-testid="copy-id-copy"
      onclick={() => void copy()}
    />
  </div>
</Popover>
