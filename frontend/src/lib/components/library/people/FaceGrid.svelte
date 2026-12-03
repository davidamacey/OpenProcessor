<script lang="ts">
  /**
   * A grid of faces in the served order with its states: a skeleton while loading, the served
   * reason when the read failed, the caller's empty state, and "Show more faces" for the next
   * page. Selecting is the caller's set; the grid only draws and toggles.
   */
  import type { Snippet } from 'svelte';
  import type { SvelteSet } from 'svelte/reactivity';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { FaceCard } from '$contracts/ts/libraryWire';
  import type { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import FaceTile from '$lib/components/library/people/FaceTile.svelte';

  interface Props {
    list: CursorList<FaceCard>;
    selected: SvelteSet<string>;
    /** The link to a face's photo is followed (a list that returns to the face it opened). */
    onopen?: (face: FaceCard) => void;
    /** Shown when the list is read and has no faces. */
    empty: Snippet;
    /** Where the grid is, for the failure's title ("Faces did not load"). */
    failedTitle: string;
  }
  let { list, selected, onopen, empty, failedTitle }: Props = $props();

  function toggle(id: string): void {
    if (selected.has(id)) selected.delete(id);
    else selected.add(id);
  }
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
  <ul
    class="grid grid-cols-3 gap-2 md:grid-cols-6 lg:grid-cols-8"
    data-testid="faces-grid"
  >
    {#each list.items as face (face.face_id)}
      <li>
        <FaceTile
          {face}
          selected={selected.has(face.face_id)}
          ontoggle={() => toggle(face.face_id)}
          onopen={onopen && (() => onopen(face))}
        />
      </li>
    {/each}
  </ul>
  {#if list.moreError}
    <p class="mt-4 text-center text-body text-danger-text" role="alert">
      More faces could not be loaded.
    </p>
  {/if}
  {#if list.nextCursor !== null}
    <div class="mt-6 flex justify-center">
      <Button
        loading={list.moreBusy}
        data-testid="faces-more"
        onclick={() => void list.more()}
      >
        Show more faces
      </Button>
    </div>
  {/if}
{/if}
