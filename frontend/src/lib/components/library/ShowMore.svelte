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
    onmore,
    testid,
  }: Props = $props();
</script>

<div class="flex flex-col items-center gap-2 py-4">
  <p class="text-meta text-fg-2 tabular-nums" data-testid="show-more-count">
    {`Showing ${shownOfTotal(shown, total, capped, unknown)} ${noun}`}
  </p>
  <Button {loading} data-testid={testid} onclick={onmore}>Show more {noun}</Button>
</div>
