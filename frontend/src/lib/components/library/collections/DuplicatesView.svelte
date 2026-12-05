<script lang="ts">
  /**
   * Duplicates: the groups of photos that look alike, largest first, each opening
   * the near-duplicate group dialog: a gallery to compare the members, choose the one to keep and
   * trash the rest, and the "same" or "different" decisions. The open group is the `group` query
   * parameter, so Back from a photo opened large returns to the group. The pictures lie in
   * columns at least `--tile-size` wide, set on the page (the group dialog inside it reads it too)
   * from the person's tile-size slider (the `duplicates` family).
   */
  import { onMount, tick } from 'svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import Button from '$components/ui/Button.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import TileSizeBar from '$components/ui/TileSizeBar.svelte';
  import PhotoGridSkeleton from '$components/library/PhotoGridSkeleton.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import NearDupGroupModal from '$components/nearDup/NearDupGroupModal.svelte';
  import { focusNear } from '$lib/actions/focusNear';
  import { plural } from '$lib/format/plural';
  import { DEFAULT_RUNG } from '$lib/library/tileLadder';
  import { pictureSet } from '$lib/library/thumbnailSet';
  import { tileSizeStore } from '$lib/library/tileSize.svelte';
  import { createNearDupPageController } from '$lib/nearDup/nearDupPageController.svelte';
  import { libraryHref } from '$lib/library/libraryUrl';

  /** The narrowest a group's picture may be at the middle rung, before the slider moves it. */
  const GROUP_WIDTH = 220;
  const tile = $derived(tileSizeStore.px('duplicates', GROUP_WIDTH));
  // The pictures start two to a row on a phone: half of the page's width less its 1rem gutters and
  // gap (on a wide screen that is far above `tile`, so nothing changes there). A larger rung of the
  // slider lifts the cap.
  const TWO_UP = 'calc((100vw - 3.25rem) / 2)';
  const columnPx = $derived(
    tileSizeStore.rung('duplicates') <= DEFAULT_RUNG
      ? `min(${tile}px, ${TWO_UP})`
      : `${tile}px`,
  );

  const ctl = createNearDupPageController();
  const openId = $derived(page.url.searchParams.get('group'));
  const open = $derived(
    openId
      ? {
          group_id: openId,
          purpose: 'dedup' as const,
          size: ctl.groups.find((g) => g.group_id === openId)?.size ?? null,
        }
      : null,
  );

  /** Opens a group (or closes the dialog) in place: the page's own history entry is replaced. */
  function showGroup(groupId: string | null): void {
    const query = groupId ? `?group=${encodeURIComponent(groupId)}` : '';
    void goto(resolve(libraryHref(`/library/duplicates${query}`) as '/'), {
      replace: true,
      reset: false,
    });
  }

  onMount(() => {
    void ctl.showGroups('image', 'dedup');
    return () => ctl.dispose();
  });

  let grid = $state<HTMLElement>();

  /** The group that was kept is gone from the list, and so is the tile that opened its dialog:
   *  focus goes to the tile that took its place. */
  async function groupKept(groupId: string): Promise<void> {
    const at = ctl.groups.findIndex((g) => g.group_id === groupId);
    showGroup(null);
    await ctl.showGroups('image', 'dedup');
    await tick();
    if (grid) focusNear(grid, '[data-testid="duplicate-group"]', Math.max(at, 0));
  }

  async function findDuplicates(): Promise<void> {
    await ctl.startRun('image', 'full', 'status');
    await ctl.showGroups('image', 'dedup');
  }
</script>

<PageShell width="full" data-testid="duplicates-page" style="--tile-size:{columnPx}">
  <PageHeader
    title="Duplicates"
    describing={!ctl.groupsLoaded && !ctl.groupsError}
    description={ctl.groupsLoaded && ctl.groups.length > 0
      ? `${ctl.hasMore ? `${ctl.groups.length.toLocaleString()}+ groups` : plural(ctl.groups.length, 'group')} of similar photos. Open one to pick the keeper.`
      : undefined}
  >
    {#snippet actions()}
      {#if ctl.groupsLoaded && ctl.groups.length > 0}
        <Button
          icon="refresh-cw"
          loading={ctl.busyLevel !== null}
          onclick={() => void findDuplicates()}
          data-testid="find-duplicates"
        >
          Find duplicates again
        </Button>
      {:else if !ctl.groupsLoaded && !ctl.groupsError}
        <span
          class="h-8 w-44 animate-pulse rounded-control bg-surface-2 touch:h-11"
          aria-hidden="true"
          data-testid="action-skeleton"
        ></span>
      {/if}
    {/snippet}
  </PageHeader>

  {#if ctl.runMessage}
    <p class="mb-3 text-body text-fg-2" role="status" data-testid="duplicates-run">
      {ctl.runMessage}
    </p>
  {/if}
  {#if ctl.runError}
    <p class="mb-3 text-body text-danger-text" role="alert">{ctl.runError}</p>
  {/if}

  {#if ctl.groupsError}
    <ErrorState
      title="Your duplicates did not load"
      message={ctl.groupsError}
      onretry={() => void ctl.loadGroups()}
    />
  {:else if !ctl.groupsLoaded}
    <div data-testid="duplicates-loading">
      <TileSizeBar family="duplicates" reserve />
      <PhotoGridSkeleton sections={1} headings={false} layout="cards" />
    </div>
  {:else if ctl.groups.length === 0}
    <EmptyState
      icon="duplicates"
      title={ctl.emptyTitle ?? 'No duplicates found'}
      description={ctl.emptyReason ??
        'Photos that look alike are grouped here so you can keep one.'}
    >
      {#snippet action()}
        <Button
          variant="primary"
          icon="refresh-cw"
          loading={ctl.busyLevel !== null}
          onclick={() => void findDuplicates()}
        >
          Find duplicates
        </Button>
      {/snippet}
    </EmptyState>
  {:else}
    <TileSizeBar family="duplicates" />
    <div>
      <ul
        class="tile-grid gap-4"
        tabindex="-1"
        bind:this={grid}
        data-testid="duplicate-groups"
      >
        {#each ctl.groups as g (g.group_id)}
          {@const picture = pictureSet(g.representative_thumbnail_url, 1, tile)}
          <li>
            <button
              type="button"
              class="group flex w-full flex-col gap-2 text-left"
              aria-label="Open a group of {plural(g.size, 'photo')}"
              title="Open the group to choose which photo to keep"
              data-testid="duplicate-group"
              onclick={() => showGroup(g.group_id)}
            >
              <img
                src={picture.src}
                srcset={picture.srcset}
                sizes={picture.sizes}
                alt=""
                loading="lazy"
                decoding="async"
                class="aspect-square w-full rounded-card bg-surface-2 object-cover transition duration-200 group-hover:opacity-90"
              />
              <span class="text-body text-fg-1 tabular-nums">
                {plural(g.size, 'photo')}
              </span>
            </button>
          </li>
        {/each}
      </ul>
    </div>
    {#if ctl.hasMore}
      <InfiniteFooter
        shown={ctl.groups.length}
        total={0}
        capped={false}
        unknown
        noun="groups"
        loading={ctl.groupsLoading}
        testid="load-more"
        onmore={() => ctl.loadGroups(true)}
      />
    {/if}
  {/if}
  {#if open}
    {#key open.group_id}
      {@const groupId = open.group_id}
      <NearDupGroupModal
        level="image"
        group={open}
        onclose={() => showGroup(null)}
        ondecided={() => void ctl.showGroups('image', 'dedup')}
        keep={{
          onkept: () => void groupKept(groupId),
        }}
      />
    {/key}
  {/if}
</PageShell>
