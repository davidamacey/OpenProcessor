<script lang="ts">
  /**
   * The bar of acts on what is selected (people, faces): Clear the selection, how many, then one
   * button per act, the same as the Photos bar. At
   * 430 px it sits at the bottom of the screen with 44 px buttons. Every act says in a tooltip
   * why it is disabled; an act that runs is busy and the others wait.
   */
  import Button from '$components/ui/Button.svelte';
  import type { IconName } from '$components/ui/iconRegistry';

  export interface BarAct {
    id: string;
    label: string;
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
  class="mb-4 flex flex-wrap items-center gap-2 rounded-card border border-line bg-surface-1 px-3 py-2 max-md:fixed max-md:inset-x-0 max-md:bottom-0 max-md:z-40 max-md:mb-0 max-md:rounded-none max-md:border-x-0 max-md:border-b-0 max-md:shadow-e3"
  role="toolbar"
  aria-label={ariaLabel}
  data-testid={testid}
>
  <Button
    variant="ghost"
    icon="x"
    aria-label="Clear the selection"
    class="max-md:min-h-11"
    data-testid="{testid}-clear"
    onclick={onclear}
  />
  <span
    class="text-body text-fg-1 tabular-nums"
    aria-live="polite"
    data-testid="{testid}-count">{summary}</span
  >
  <span class="grow"></span>
  {#each acts as act (act.id)}
    <Button
      variant={act.variant ?? 'secondary'}
      icon={act.icon}
      loading={busy === act.id}
      disabled={busy !== null || !!act.disabledReason}
      title={act.disabledReason ?? act.title}
      class="max-md:min-h-11"
      data-testid="{testid}-{act.id}"
      onclick={() => onact(act.id)}>{act.label}</Button
    >
  {/each}
</div>
