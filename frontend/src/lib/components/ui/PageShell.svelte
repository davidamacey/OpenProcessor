<script lang="ts">
  /**
   * The page body wrapper: one content column width (7xl) and one gutter for every page, so
   * a page neither picks its own `max-w-*` nor jumps width between screens or tabs, and the
   * `SaveBar` lines up with it. `full` fills the pane (editors and the Workspace).
   */
  import type { Snippet } from 'svelte';
  import type { HTMLAttributes } from 'svelte/elements';

  interface Props extends Omit<HTMLAttributes<HTMLDivElement>, 'children' | 'class'> {
    width?: 'default' | 'full';
    class?: string;
    children: Snippet;
  }
  let { width = 'default', class: className = '', children, ...rest }: Props = $props();

  const MAX = { default: 'max-w-7xl', full: '' } as const;
</script>

<div
  {...rest}
  class="mx-auto w-full px-4 py-6 md:px-gutter {MAX[width]} {className}"
  data-page-width={width}
>
  {@render children()}
</div>
