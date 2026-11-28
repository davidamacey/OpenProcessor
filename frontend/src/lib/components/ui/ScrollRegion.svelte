<script lang="ts">
  /**
   * A box with a fixed maximum height that scrolls on its own and holds nothing to tab to (a
   * table, a list of sentences, a JSON dump). It is a named, focusable region so the keyboard can
   * scroll it (axe `scrollable-region-focusable`). A scroller that holds its own controls does not
   * need it. A fade at each edge with more beyond it (`.scroll-cue-y`) says the box scrolls.
   */
  import type { Snippet } from 'svelte';
  import type { HTMLAttributes } from 'svelte/elements';

  interface Props extends Omit<
    HTMLAttributes<HTMLDivElement>,
    'children' | 'class' | 'role'
  > {
    /** What the region lists, read out when it takes focus. */
    label: string;
    /** `div` by default; `pre` for a text or JSON dump. A list goes inside a `div` region. */
    tag?: 'div' | 'pre';
    class?: string;
    children: Snippet;
  }
  let { label, tag = 'div', class: className = '', children, ...rest }: Props = $props();
</script>

<svelte:element
  this={tag}
  {...rest}
  class="scroll-cue-y relative overflow-auto {className}"
  role="region"
  tabindex="0"
  aria-label={label}
>
  {@render children()}
</svelte:element>
