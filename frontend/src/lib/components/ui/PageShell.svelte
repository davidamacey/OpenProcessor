<script lang="ts">
  /**
   * The page body wrapper: one content column width (7xl) and one gutter for every page, so
   * a page neither picks its own `max-w-*` nor jumps width between screens or tabs, and the
   * `SaveBar` lines up with it. `full` fills the pane up to 1920px (editors, the Workspace and the
   * photo grids), so on a large screen the page has margins instead of lines and grids that
   * stretch edge to edge.
   */
  import type { Snippet } from 'svelte';
  import type { HTMLAttributes } from 'svelte/elements';

  interface Props extends Omit<HTMLAttributes<HTMLDivElement>, 'children' | 'class'> {
    width?: 'default' | 'full';
    class?: string;
    children: Snippet;
  }
  let { width = 'default', class: className = '', children, ...rest }: Props = $props();

  const MAX = { default: 'max-w-7xl', full: 'max-w-page-wide' } as const;
</script>

<div
  {...rest}
  class="mx-auto w-full px-4 py-6 md:px-gutter {MAX[width]} {className}"
  data-page-width={width}
>
  {@render children()}
</div>
