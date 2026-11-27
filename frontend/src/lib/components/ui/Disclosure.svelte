<script lang="ts">
  /**
   * A show/hide section: a native `<details>` (keyboard, find-in-page and the open state come
   * from the browser) whose heading carries a Lucide chevron instead of the browser's triangle
   * marker, turning a quarter when open. `summary` is the heading; `class` styles the whole
   * section, `summaryClass` the heading row. `open` can be bound.
   */
  import type { Snippet } from 'svelte';
  import type { HTMLDetailsAttributes } from 'svelte/elements';
  import Icon from './Icon.svelte';

  interface Props extends Omit<HTMLDetailsAttributes, 'children' | 'class' | 'open'> {
    summary: Snippet;
    open?: boolean;
    class?: string;
    summaryClass?: string;
    children: Snippet;
  }
  let {
    summary,
    open = $bindable(false),
    class: className = '',
    summaryClass = '',
    children,
    ...rest
  }: Props = $props();
</script>

<details {...rest} bind:open class="group {className}">
  <summary
    class="flex cursor-pointer list-none gap-1.5 [&::-webkit-details-marker]:hidden {summaryClass}"
  >
    <Icon
      name="chevron-right"
      size={14}
      class="self-center text-fg-3 transition-transform group-open:rotate-90"
    />
    {@render summary()}
  </summary>
  {@render children()}
</details>
