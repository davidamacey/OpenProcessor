<script lang="ts">
  /**
   * Every page as a small picture in a row to jump to, the page being edited marked. A page the
   * server warned about has a warning mark. The pages, their order and their warnings are the
   * server's.
   */
  import Icon from '$components/ui/Icon.svelte';
  import type { PrintPage } from '$contracts/ts/libraryWire';
  import PageView from './PageView.svelte';

  interface Props {
    pages: readonly PrintPage[];
    currentId: string | null;
    /** The ids of the pages that carry a served warning. */
    warned: ReadonlySet<string>;
    onselect?: (pageId: string) => void;
  }
  let { pages, currentId, warned, onselect }: Props = $props();

  const THUMB_WIDTH = 64;
</script>

<ol
  class="flex gap-2 overflow-x-auto pb-2"
  aria-label="Pages of this document"
  data-testid="page-strip"
>
  {#each pages as page, i (page.page_id)}
    <li class="shrink-0">
      <button
        type="button"
        class="relative flex min-h-11 flex-col items-center gap-1 rounded-control p-1 hover:bg-surface-2 {page.page_id ===
        currentId
          ? 'bg-accent-soft outline outline-1 outline-accent-line'
          : ''}"
        aria-label="Page {i + 1}{warned.has(page.page_id) ? ', has a warning' : ''}"
        aria-current={page.page_id === currentId ? 'true' : undefined}
        onclick={() => onselect?.(page.page_id)}
        data-testid="strip-page"
        data-page-id={page.page_id}
      >
        <PageView {page} width={THUMB_WIDTH} />
        <span class="text-caption text-fg-2 tabular-nums">{i + 1}</span>
        {#if warned.has(page.page_id)}
          <span class="absolute right-1 top-1 text-warn-text" data-testid="strip-warning">
            <Icon name="triangle-alert" size={14} />
          </span>
        {/if}
      </button>
    </li>
  {/each}
</ol>
