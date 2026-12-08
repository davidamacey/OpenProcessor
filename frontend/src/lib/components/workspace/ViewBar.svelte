<script lang="ts">
  /**
   * The Workspace's views: the loop's four (Clusters, Gallery, Detections, Review), a divider,
   * then the advanced three (Table, Map, Embedding), as tabs from the registry; a `<select>`
   * under `md`. Switching keeps the filter, the queue, the scope and the selection. Under `lg`
   * the queues and classes rail and the filters are icon buttons in the same row.
   */
  import Icon from '$components/ui/Icon.svelte';
  import TileSizeSlider from '$components/ui/TileSizeSlider.svelte';
  import VlmMenu from '$components/workspace/VlmMenu.svelte';
  import { availableViews, viewEntry } from '$lib/workspace/viewRegistry';
  import type { WorkspaceController } from '$lib/workspace/workspaceController.svelte';
  import type { ViewId } from '$lib/workspace/workspaceUrl';
  import { keymapStore } from '$stores/keymap.svelte';
  import { strategiesStore } from '$stores/strategies.svelte';

  let { ws }: { ws: WorkspaceController } = $props();
  /** The views that draw a grid of cards, which the tile-size slider resizes. */
  const GRID_VIEWS: readonly ViewId[] = ['clusters', 'gallery', 'detections'];
  const current = $derived(viewEntry(ws.view).id);
  const views = $derived(availableViews(ws));
  // The Embedding tab waits on `/methods`; if the first read failed, a view switch reads it again.
  $effect(() => {
    void current;
    void strategiesStore.init();
  });
</script>

<div
  class="flex flex-wrap items-center gap-2 border-b border-line px-4 py-1.5"
  data-testid="view-bar"
>
  <h1 class="sr-only">Workspace</h1>
  <span
    class="text-title font-semibold text-fg-1 max-md:basis-full"
    aria-hidden="true"
    data-testid="view-bar-title"
  >
    Workspace
  </span>
  <button
    type="button"
    class="btn btn-icon lg:hidden"
    aria-label="Queues and classes"
    title="Queues and classes"
    aria-expanded={ws.railOpen}
    data-testid="rail-toggle"
    onclick={() => ws.toggleRail()}
  >
    <Icon name="menu" size={16} />
  </button>
  <div role="tablist" aria-label="Views" class="hidden items-center gap-1 md:flex">
    {#each views as v, i (v.id)}
      {#if v.advanced && !views[i - 1]?.advanced}
        <span class="mx-1 h-5 w-px bg-line-strong" aria-hidden="true"></span>
      {/if}
      <button
        type="button"
        role="tab"
        aria-selected={current === v.id}
        class="rounded px-3 py-1 text-body touch:min-h-11 {current === v.id
          ? 'bg-surface-2 text-white'
          : 'text-fg-2 hover:text-white'}"
        data-testid="view-tab-{v.id}"
        onclick={() => ws.setView(v.id)}
      >
        {v.label}
      </button>
    {/each}
  </div>
  <select
    class="select md:hidden"
    aria-label="View"
    value={current}
    onchange={(e) => ws.setView(e.currentTarget.value as ViewId)}
    data-testid="view-select"
  >
    {#each views as v (v.id)}
      <option value={v.id}>{v.label}</option>
    {/each}
  </select>
  <button
    type="button"
    class="btn btn-icon md:hidden"
    aria-label="Filters"
    title="Filters"
    aria-expanded={ws.filtersOpen}
    aria-controls="workspace-filters"
    data-testid="filters-toggle"
    onclick={() => ws.toggleFilters()}
  >
    <Icon name="funnel" size={16} />
  </button>
  <div class="ml-auto flex items-center gap-2">
    {#if GRID_VIEWS.includes(current)}
      <!-- Below md the chrome is a title and one row of controls (the view select, filters, queues,
        AI and details); the slider would wrap it into a second row. -->
      <div class="max-md:hidden">
        <TileSizeSlider family="workspace" />
      </div>
    {/if}
    <VlmMenu {ws} />
    <button
      type="button"
      class="btn btn-ghost"
      aria-label="Details"
      aria-expanded={ws.detailsOpen}
      title="Details ({keymapStore.glyph('workspace.toggle_details')})"
      data-testid="details-toggle"
      onclick={() => ws.toggleDetails()}
    >
      <Icon name="info" size={16} class="md:hidden" />
      <span class="max-md:sr-only">Details</span>
    </button>
  </div>
</div>
