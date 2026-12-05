<script lang="ts">
  /**
   * The folders of one level, as rows: the folder's name (a link into it when it has folders
   * inside), the photos it holds and a link to those photos in the timeline. The count is the
   * server's: capped as "10,000+", and "—" when it timed out.
   */
  import { resolve } from '$app/paths';
  import Icon from '$components/ui/Icon.svelte';
  import VirtualRows from '$components/ui/VirtualRows.svelte';
  import type { FolderNode } from '$contracts/ts/libraryWire';
  import {
    folderCountText,
    folderPhotosHref,
    foldersHref,
  } from '$lib/library/folderTrail';
  import type { Pager } from '$lib/pager.svelte';

  interface Props {
    pager: Pager<FolderNode>;
  }
  let { pager }: Props = $props();
</script>

<VirtualRows
  items={pager.items}
  itemKey={(n) => n.path}
  label="Folders"
  total={pager.total}
  capped={pager.totalCapped}
  unknown={pager.totalUnknown}
  busy={pager.loadingMore}
  kept={pager}
  testid="folder-list"
>
  {#snippet row(node)}
    <div
      class="flex min-h-11 flex-wrap items-center gap-x-3 gap-y-1 py-2"
      data-testid="folder-row"
      data-path={node.path}
    >
      <Icon
        name={node.has_children ? 'folders' : 'folder-open'}
        size={18}
        class="shrink-0 text-fg-3"
      />
      {#if node.has_children}
        <a
          class="flex min-h-6 min-w-0 flex-1 items-center text-body font-medium text-fg-1 hover:underline touch:min-h-11"
          href={resolve(foldersHref(node.path) as '/')}
          title="Open {node.name}"
          data-testid="folder-open"
        >
          <span class="truncate">{node.name}</span>
        </a>
      {:else}
        <span
          class="min-w-0 flex-1 truncate text-body font-medium text-fg-1"
          title={node.name}
        >
          {node.name}
        </span>
      {/if}
      <span class="text-meta text-fg-2 tabular-nums" data-testid="folder-count">
        {folderCountText(node)}
      </span>
      {#if node.count === 0 && !node.count_unknown}
        <span
          class="btn-sm btn-ghost touch:min-h-11 pointer-events-none opacity-50"
          aria-disabled="true"
          title="This folder holds no photos"
          data-testid="folder-photos"
        >
          Show photos
        </span>
      {:else}
        <a
          class="btn-sm btn-ghost touch:min-h-11"
          href={resolve(folderPhotosHref(node.path) as '/')}
          aria-label="Show photos in {node.name}"
          data-testid="folder-photos"
        >
          Show photos
        </a>
      {/if}
    </div>
  {/snippet}
</VirtualRows>
