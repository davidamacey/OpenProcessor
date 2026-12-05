<script lang="ts">
  /**
   * The foot of a list that has another served page: how much of the list is on screen ("Showing
   * 48 of 268 people"), and the sentinel that reads the next page by itself when it comes within
   * a screen of the visible area (`infiniteScroll`). There is nothing to press. Render it only
   * while the server has more.
   *
   * While a page is on its way it says so and is `aria-busy`; a failed page shows the served error
   * with a Retry and no further page is read behind it. This foot is the live status of the
   * WAI-ARIA feed pattern (https://www.w3.org/WAI/ARIA/apg/patterns/feed/); a list of articles
   * adds `role="feed"` to its container and `aria-posinset` / `aria-setsize` (the served total, or
   * -1 while it is not known) to each row. Rows appended after the focused one come next in the
   * tab order, so the keyboard carries on into the new page.
   */
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import { infiniteScroll } from '$lib/actions/infiniteScroll';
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
    /** A page is on its way. */
    loading?: boolean;
    /** The last page read failed; null or absent when it did not. */
    error?: unknown;
    /** One line (the count) for a small panel such as a menu or a table foot. */
    compact?: boolean;
    /** Where the rest comes from when the list scrolls in a box of its own ("Scroll the list for more"). */
    hint?: string;
    /** Reads the next page; also what Retry runs. */
    onmore: () => void | Promise<void>;
    testid?: string;
    /**
     * Render the sentinel here (the default). A list that scrolls inside its own box with this
     * foot outside it puts its own sentinel after its last row, inside the box: a foot outside
     * is always within a screen of the page's visible area and would read every page.
     */
    sentinel?: boolean;
  }
  let {
    shown,
    total,
    capped,
    unknown,
    noun,
    loading = false,
    error = null,
    compact = false,
    hint,
    onmore,
    testid,
    sentinel = true,
  }: Props = $props();
</script>

<div
  class={compact ? 'flex flex-col gap-1 py-1' : 'flex flex-col items-stretch gap-2 py-4'}
  aria-busy={loading}
  data-testid={testid}
>
  <p
    role="status"
    class="flex items-center justify-center gap-2 text-meta text-fg-2 tabular-nums"
  >
    <span data-testid="show-more-count">
      {`Showing ${shownOfTotal(shown, total, capped, unknown)} ${noun}`}
    </span>
    {#if loading}
      <Icon name="loader-circle" size={14} class="animate-spin" />
      <span>Loading more {noun}</span>
    {:else if hint}
      <span data-testid="show-more-hint">{hint}</span>
    {/if}
  </p>
  {#if error}
    <ErrorState
      title="More {noun} did not load"
      error={typeof error === 'string' ? undefined : error}
      message={typeof error === 'string' ? error : undefined}
      onretry={() => void onmore()}
    />
  {/if}
  {#if sentinel}
    <div
      use:infiniteScroll={{ onload: onmore, disabled: loading || !!error }}
      aria-hidden="true"
      class="h-px"
    ></div>
  {/if}
</div>
