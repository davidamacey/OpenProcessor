<script lang="ts">
  /**
   * A box with a fixed maximum height that scrolls on its own and holds nothing to tab to (a
   * table, a list of sentences, a JSON dump). It is a named, focusable region so the keyboard can
   * scroll it (axe `scrollable-region-focusable`). A scroller that holds its own controls does not
   * need it.
   */
  import type { Snippet } from 'svelte';
  import type { HTMLAttributes } from 'svelte/elements';

  interface Props extends Omit<
    HTMLAttributes<HTMLDivElement>,
    'children' | 'class' | 'role'
  > {
    /** What the region lists, read out when it takes focus. */
    label: string;
    class?: string;
    children: Snippet;
  }
  let { label, class: className = '', children, ...rest }: Props = $props();
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
<div
  {...rest}
  class="relative overflow-auto {className}"
  role="region"
  tabindex="0"
  aria-label={label}
>
  {@render children()}
</div>
