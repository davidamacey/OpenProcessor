<script lang="ts">
  /**
   * The button that loads the next page of a list, with how much of the list is on screen
   * ("Showing 48 of 268 people") so a person knows how far the end is.
   */
  import Button from '$components/ui/Button.svelte';
  import { shownOfTotal } from '$lib/format/count';

  interface Props {
    /** How many items are on screen. */
    shown: number;
    /** The served total, with its two flags. */
    total: number;
    capped: boolean;
    unknown: boolean;
    /** What the list holds, plural: "people", "photos". */
    noun: string;
    loading?: boolean;
    /** One line (the count, then the button) for a small panel such as a menu or a table foot. */
    compact?: boolean;
    onmore: () => void;
    testid?: string;
  }
  let {
    shown,
    total,
    capped,
    unknown,
    noun,
    loading = false,
    compact = false,
    onmore,
    testid,
  }: Props = $props();
</script>

<div
  class={compact
    ? 'flex flex-wrap items-center gap-3 py-1'
    : 'flex flex-col items-center gap-2 py-4'}
>
  <p class="text-meta text-fg-2 tabular-nums" data-testid="show-more-count">
    {`Showing ${shownOfTotal(shown, total, capped, unknown)} ${noun}`}
  </p>
  <Button
    size={compact ? 'sm' : 'md'}
    class="touch:min-h-11"
    {loading}
    data-testid={testid}
    onclick={onmore}
  >
    Show more {noun}
  </Button>
</div>
