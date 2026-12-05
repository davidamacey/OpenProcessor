<script lang="ts">
  /**
   * The faces of a person, as pictures: choose the ones that are wrong and mark them "not this
   * person", confirm the right ones, split a group off as a new person, or pick a face as the
   * cover. The faces, their order and their states are the server's.
   */
  import { untrack } from 'svelte';
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import type { FaceCard, FaceSelect, Person } from '$contracts/ts/libraryWire';
  import { FACES_PAGE_LIMIT, getPersonFaces } from '$lib/api_libraryPeople';
  import { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import FaceGrid from '$lib/components/library/people/FaceGrid.svelte';
  import FaceBulkBar from '$lib/components/library/people/FaceBulkBar.svelte';
  import { FaceBulk } from '$lib/components/library/people/faceBulk.svelte';
  import { FaceSelection } from '$lib/components/library/people/faceSelection.svelte';
  import type { BarAct } from '$lib/components/library/people/SelectionBar.svelte';
  import SplitFacesDialog from '$lib/components/library/people/SplitFacesDialog.svelte';
  import { plural } from '$lib/format/plural';
  import { clearPadding } from '$lib/library/barClearance.svelte';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { listKey } from '$lib/listCache';
  import type { SearchReturn } from '$lib/library/searchReturn.svelte';

  interface Props {
    person: Person;
    /** The person's counts changed (faces confirmed, rejected or split off): read them again. */
    onchanged: () => void;
    /** A face was chosen as the cover. */
    oncover: (faceId: string) => Promise<void>;
    /** The person's page records which face's photo the viewer opened and, back from it, brings
     *  that face into view. It is made by the page: this tab mounts after the person is read, too
     *  late to be told that the person came back from the viewer. */
    viewerReturn: SearchReturn;
    /** Set while this tab shows its empty state, so the header keeps the card's act as the only
     *  primary one. */
    empty?: boolean;
    /** Set while faces are chosen, so the header's link steps back and the bar's act is the one
     *  primary. */
    choosing?: boolean;
  }
  let {
    person,
    onchanged,
    oncover,
    viewerReturn,
    empty = $bindable(false),
    choosing = $bindable(false),
  }: Props = $props();

  let shown = $state('all');
  let grid = $state<FaceGrid>();
  const list = new CursorList<FaceCard>(
    (cursor, signal) =>
      getPersonFaces(
        person.person_id,
        { state: shown === 'all' ? null : shown, cursor, limit: FACES_PAGE_LIMIT },
        signal,
      ).then((res) => ({ ...res, items: res.faces })),
    () => listKey('/library/people/faces', { person: person.person_id, state: shown }),
  );
  $effect(() => {
    void shown;
    untrack(() => {
      selection.clear();
      void list.restore();
    });
  });
  $effect(() => () => list.dispose());
  $effect(() => {
    choosing = !selection.empty;
    return () => (choosing = false);
  });
  $effect(() => {
    empty = list.status === 'ready' && list.items.length === 0;
    return () => (empty = false);
  });

  // Back from the viewer: read on until the face whose photo was opened is in the list, then put
  // the focus on its link (the tile it came from is a new element after the screen is rebuilt).
  $effect(() => {
    if (list.status !== 'ready' || list.items.length === 0) return;
    untrack(
      () =>
        void viewerReturn.settle(
          (id) => list.items.some((f) => f.image_id === id),
          () => list.nextCursor !== null && list.moreError === null,
          () => list.more(),
          {
            onTile: (tile) => tile.querySelector<HTMLElement>('a')?.focus(),
            reveal: (id) => grid?.reveal(id),
          },
        ),
    );
  });

  const selection = new FaceSelection(
    () => list.total,
    () => ({
      source: 'faces',
      state: shown === 'all' ? null : (shown as FaceSelect['state']),
    }),
  );
  const bulk = new FaceBulk({
    personId: () => person.person_id,
    name: () => person.name,
    list,
    selection,
    // a yes keeps a face in "All" and "Confirmed" (it turns confirmed); "Not confirmed" loses it
    yesLeaves: () => shown === 'assigned',
    onchanged: () => onchanged(),
  });
  let busy = $state<string | null>(null);
  let splitting = $state(false);

  const single = $derived(selection.count === 1 && !selection.whole);
  const extra = $derived<BarAct[]>([
    {
      id: 'split',
      label: 'Split off',
      icon: 'split',
      title: 'Move these faces to a new person',
      disabledReason: selection.whole
        ? 'Choose the faces one by one to split them off'
        : (selection.tooMany ?? undefined),
    },
    {
      id: 'cover',
      label: 'Use as cover',
      icon: 'cover',
      disabledReason: single ? undefined : 'Select one face to use as the cover',
    },
  ]);

  function changed(): void {
    selection.clear();
    void list.load(true);
    onchanged();
  }

  async function act(id: string): Promise<void> {
    if (id === 'split') {
      splitting = true;
      return;
    }
    busy = id;
    try {
      await oncover([...selection.chosen][0]!);
      selection.clear();
    } finally {
      busy = null;
    }
  }
</script>

<div
  class="px-4 pb-6 md:px-gutter"
  style:padding-bottom={clearPadding()}
  data-testid="person-faces"
>
  <div class="mb-4 flex flex-wrap items-center gap-3">
    <Segmented
      label="Show"
      showLabel
      value={shown}
      options={[
        { value: 'all', label: 'All' },
        { value: 'confirmed', label: 'Confirmed' },
        { value: 'assigned', label: 'Not confirmed' },
      ]}
      onchange={(v) => (shown = v)}
    />
  </div>
  <FaceBulkBar
    {list}
    {selection}
    {bulk}
    personId={person.person_id}
    name={person.name}
    {extra}
    {busy}
    onextra={(id) => void act(id)}
    testid="faces-bar"
  />
  <FaceGrid
    bind:this={grid}
    {list}
    label="Faces of {person.name ?? 'this person'}"
    {selection}
    onopen={(face) => viewerReturn.opened(face.image_id)}
    failedTitle="The faces did not load"
  >
    {#snippet empty()}
      <EmptyState
        icon="faces"
        title={shown === 'all' ? 'No faces yet' : 'No faces in this view'}
        description={shown === 'all'
          ? 'Faces appear here once they are grouped into this person.'
          : 'Show all faces to see the rest.'}
      >
        {#snippet action()}
          {#if shown !== 'all'}
            <Button variant="primary" onclick={() => (shown = 'all')}>
              Show all faces
            </Button>
          {:else if person.suggested_count > 0}
            <a
              class="btn btn-primary"
              href={resolve(
                libraryHref(
                  `/library/people/${encodeURIComponent(person.person_id)}/review`,
                ) as '/',
              )}
              data-testid="faces-empty-review"
            >
              Review {plural(person.suggested_count, 'suggestion')}
            </a>
          {/if}
        {/snippet}
      </EmptyState>
    {/snippet}
  </FaceGrid>
</div>

{#if splitting}
  <SplitFacesDialog
    personId={person.person_id}
    faceIds={[...selection.chosen]}
    onclose={() => (splitting = false)}
    onsplit={changed}
  />
{/if}
