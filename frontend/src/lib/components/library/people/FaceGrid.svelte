<script lang="ts">
  /**
   * A grid of faces in the served order with its states: a skeleton while loading, the served
   * reason when the read failed, the caller's empty state, and the next page, which
   * loads by itself as the foot comes near (`InfiniteFooter`). Selecting is the caller's
   * `FaceSelection`: a press toggles, a Shift press chooses the range, and the library's selection
   * keys (`library.toggle_select`, `library.extend_*`, `library.select_all`, `library.escape`) act
   * on the face that holds the focus. Only the rows near the screen are in the page (`VirtualList`).
   */
  import type { Snippet } from 'svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import TileSizeBar from '$components/ui/TileSizeBar.svelte';
  import VirtualList from '$components/ui/VirtualList.svelte';
  import { tileSizeStore } from '$lib/library/tileSize.svelte';
  import type { FaceCard } from '$contracts/ts/libraryWire';
  import type { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import type { FaceSelection } from '$lib/components/library/people/faceSelection.svelte';
  import FaceTile from '$lib/components/library/people/FaceTile.svelte';
  import { listenForFaceKeys } from '$lib/components/library/people/faceKeys';
  import { gridPack } from '$lib/virtual/pack';

  interface Props {
    list: CursorList<FaceCard>;
    selection: FaceSelection;
    /** The link to a face's photo is followed (a list that returns to the face it opened). */
    onopen?: (face: FaceCard) => void;
    /** Shown when the list is read and has no faces. */
    empty: Snippet;
    /** Where the grid is, for the failure's title ("Faces did not load"). */
    failedTitle: string;
    /** The feed's accessible name. */
    label: string;
  }
  let { list, selection, onopen, empty, failedTitle, label }: Props = $props();

  /** Square faces at least this wide, as many to a row as the pane holds. */
  const FACE_PACK = $derived(
    gridPack<FaceCard>({ min: tileSizeStore.px('people', 120), gap: 8 }),
  );
  /** The faces a first screen holds (a pane of 6 to 8 columns shows 3 to 4 rows): their pictures
   *  are fetched at once and first, the rest when they scroll near. */
  const FIRST_SCREEN_FACES = 24;
  let grid = $state<VirtualList<FaceCard>>();

  /** Scrolls so that the face of photo `imageId` is on screen, mounting its row. */
  export function reveal(imageId: string): void {
    const index = list.items.findIndex((f) => f.image_id === imageId);
    if (index >= 0) grid?.scrollToItem(index, 'center');
  }

  const shown = $derived(list.items.map((f) => f.face_id));

  $effect(() => listenForFaceKeys(selection, () => shown));
</script>

{#if list.status === 'loading'}
  <div
    class="grid grid-cols-3 gap-2 md:grid-cols-6 lg:grid-cols-8"
    data-testid="faces-loading"
  >
    {#each Array.from({ length: 16 }, (_, i) => i) as i (i)}
      <Skeleton block class="aspect-square" />
    {/each}
  </div>
{:else if list.status === 'failed'}
  <ErrorState title={failedTitle} error={list.error} onretry={() => void list.load()} />
{:else if list.items.length === 0}
  {@render empty()}
{:else}
  <TileSizeBar family="people" />
  <VirtualList
    bind:this={grid}
    items={list.items}
    itemKey={(f) => f.face_id}
    pack={FACE_PACK}
    columnGap={8}
    rowGap={8}
    {label}
    total={list.total}
    capped={list.totalCapped}
    unknown={list.totalUnknown}
    busy={list.moreBusy}
    kept={list}
    testid="faces-grid"
  >
    {#snippet item(face, index)}
      <FaceTile
        {face}
        eager={index < FIRST_SCREEN_FACES}
        selected={selection.has(face.face_id)}
        onpress={(e) => selection.press(face.face_id, e, shown)}
        onopen={onopen && (() => onopen(face))}
      />
    {/snippet}
  </VirtualList>
  {#if list.nextCursor !== null}
    <InfiniteFooter
      shown={list.items.length}
      total={list.total}
      capped={list.totalCapped}
      unknown={list.totalUnknown}
      noun="faces"
      loading={list.moreBusy}
      error={list.moreError}
      testid="faces-more"
      onmore={() => list.more()}
    />
  {/if}
{/if}
