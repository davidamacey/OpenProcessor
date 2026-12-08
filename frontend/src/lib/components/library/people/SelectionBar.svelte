<script lang="ts">
  /**
   * The bar of acts on what is selected (people, faces): Clear the selection, how many, then one
   * button per act, the same as the Photos bar. On a wide screen it stays at the top of the
   * pane while the list scrolls, so a choice made across a scroll is acted on from where it is. At
   * 430 px it sits at the bottom of the screen in up to two rows: 44 px buttons that show their icon, their words
   * in the accessible name and the tooltip (the main acts also carry a short visible word, `short`). Every act says in a tooltip
   * why it is disabled; an act that runs is busy and the others wait.
   */
  import Button from '$components/ui/Button.svelte';
  import type { IconName } from '$components/ui/iconRegistry';
  import { reserveBarSpace } from '$lib/library/barClearance.svelte';

  export interface BarAct {
    id: string;
    label: string;
    /** The few words an act shows beside its icon at 430 px, where no tooltip exists; absent for
     *  an act that is icon only there. */
    short?: string;
    icon: IconName;
    variant?: 'primary' | 'secondary' | 'danger';
    /** Why the act cannot run now; the act is disabled while this is set. */
    disabledReason?: string;
    /** What the act does, when the label alone is not enough. */
    title?: string;
  }
  interface Props {
    /** "3 faces selected". */
    summary: string;
    ariaLabel: string;
    acts: BarAct[];
    /** The act running now; null when none. */
    busy: string | null;
    onact: (id: string) => void;
    /** Clears the selection. */
    onclear: () => void;
    testid: string;
  }
  let { summary, ariaLabel, acts, busy, onact, onclear, testid }: Props = $props();
</script>

<div
  class="mb-4 flex flex-wrap items-center gap-2 rounded-card border border-line bg-surface-1 px-3 py-2 max-md:gap-1 max-md:px-2 md:sticky md:top-2 md:z-30 max-md:fixed max-md:inset-x-0 max-md:bottom-0 max-md:z-40 max-md:mb-0 max-md:rounded-none max-md:border-x-0 max-md:border-b-0 max-md:shadow-e3"
  role="toolbar"
  aria-label={ariaLabel}
  data-testid={testid}
  use:reserveBarSpace
>
  <Button
    variant="ghost"
    icon="x"
    aria-label="Clear the selection"
    class="touch:min-h-11"
    data-testid="{testid}-clear"
    onclick={onclear}
  />
  <span
    class="text-body text-fg-1 tabular-nums max-md:text-meta"
    aria-live="polite"
    data-testid="{testid}-count"
  >
    {summary}
  </span>
  <span class="grow"></span>
  {#each acts as act (act.id)}
    <Button
      variant={act.variant ?? 'secondary'}
      icon={act.icon}
      loading={busy === act.id}
      disabled={busy !== null || !!act.disabledReason}
      aria-label={act.label}
      title={act.disabledReason ?? act.title ?? act.label}
      class="touch:min-h-11"
      data-testid="{testid}-{act.id}"
      onclick={() => onact(act.id)}
    >
      <span class="max-md:hidden">{act.label}</span>
      {#if act.short}<span class="md:hidden">{act.short}</span>{/if}
    </Button>
  {/each}
</div>
