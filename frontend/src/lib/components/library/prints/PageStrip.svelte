<script lang="ts">
  /**
   * Every page as a small picture in a row to jump to, the page being edited marked. A page the
   * server warned about has a warning mark. A page can be dragged to another place in the row
   * (the library's pointer-based drag, which also works by touch); the new order is handed back
   * and the server decides whether it stands. The pages, their order and their warnings are the
   * server's.
   */
  import { dndzone } from 'svelte-dnd-action';
  import Icon from '$components/ui/Icon.svelte';
  import type { PrintPage } from '$contracts/ts/libraryWire';
  import PageView from './PageView.svelte';

  interface Props {
    pages: readonly PrintPage[];
    currentId: string | null;
    /** The ids of the pages that carry a served warning. */
    warned: ReadonlySet<string>;
    onselect?: (pageId: string) => void;
    /** A page was dropped in a new place: every page id, in the new order. */
    onreorder?: (order: string[]) => void;
  }
  let { pages, currentId, warned, onselect, onreorder }: Props = $props();

  const THUMB_WIDTH = 64;
  interface Slot {
    id: string;
  }
  let dragging = $state.raw<Slot[] | null>(null);
  const items = $derived<Slot[]>(dragging ?? pages.map((p) => ({ id: p.page_id })));
  const byId = $derived(
    new Map(pages.map((p, i) => [p.page_id, { page: p, number: i + 1 }])),
  );

  function finish(e: CustomEvent<{ items: Slot[] }>): void {
    dragging = null;
    const order = e.detail.items.map((i) => i.id);
    if (order.join() !== pages.map((p) => p.page_id).join()) onreorder?.(order);
  }
</script>

<ol
  class="flex gap-2 overflow-x-auto pb-2"
  aria-label="Pages of this document"
  use:dndzone={{
    items,
    type: 'print-page',
    flipDurationMs: 0,
    zoneItemTabIndex: -1,
    dragDisabled: !onreorder,
    dropFromOthersDisabled: true,
  }}
  onconsider={(e: CustomEvent<{ items: Slot[] }>) => (dragging = e.detail.items)}
  onfinalize={finish}
  data-testid="page-strip"
>
  {#each items as item (item.id)}
    {@const entry = byId.get(item.id)}
    {@const page = entry?.page}
    {@const i = (entry?.number ?? 1) - 1}
    <li class="shrink-0">
      {#if page}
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
          <PageView {page} width={THUMB_WIDTH} decorative />
          <span class="text-caption text-fg-2 tabular-nums">{i + 1}</span>
          {#if warned.has(page.page_id)}
            <span
              class="absolute right-1 top-1 text-warn-text"
              data-testid="strip-warning"
            >
              <Icon name="triangle-alert" size={14} />
            </span>
          {/if}
        </button>
      {/if}
    </li>
  {/each}
</ol>
