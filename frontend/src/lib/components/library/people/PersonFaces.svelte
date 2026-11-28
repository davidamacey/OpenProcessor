<script lang="ts">
  /**
   * The faces of a person, as pictures: choose the ones that are wrong and mark them "not this
   * person", confirm the right ones, split a group off as a new person, or pick a face as the
   * cover. The faces, their order and their states are the server's.
   */
  import { untrack } from 'svelte';
  import { SvelteSet } from 'svelte/reactivity';
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import type { FaceCard, Person } from '$contracts/ts/libraryWire';
  import { FACES_PAGE_LIMIT, getPersonFaces } from '$lib/api_libraryPeople';
  import { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import FaceGrid from '$lib/components/library/people/FaceGrid.svelte';
  import { judgeFaces } from '$lib/components/library/people/peopleActs';
  import SelectionBar, {
    type BarAct,
  } from '$lib/components/library/people/SelectionBar.svelte';
  import SplitFacesDialog from '$lib/components/library/people/SplitFacesDialog.svelte';
  import { plural } from '$lib/format/plural';
  import { clearPadding } from '$lib/library/barClearance.svelte';
  import { libraryHref } from '$lib/library/libraryUrl';

  interface Props {
    person: Person;
    /** The person's counts changed (faces confirmed, rejected or split off): read them again. */
    onchanged: () => void;
    /** A face was chosen as the cover. */
    oncover: (faceId: string) => Promise<void>;
    /** Set while this tab shows its empty state, so the header keeps the card's act as the only
     *  primary one. */
    empty?: boolean;
  }
  let { person, onchanged, oncover, empty = $bindable(false) }: Props = $props();

  let shown = $state('all');
  const list = new CursorList<FaceCard>((cursor, signal) =>
    getPersonFaces(
      person.person_id,
      { state: shown === 'all' ? null : shown, cursor, limit: FACES_PAGE_LIMIT },
      signal,
    ).then((res) => ({ ...res, items: res.faces })),
  );
  $effect(() => {
    void shown;
    untrack(() => {
      chosen.clear();
      void list.load();
    });
  });
  $effect(() => () => list.dispose());
  $effect(() => {
    empty = list.status === 'ready' && list.items.length === 0;
    return () => (empty = false);
  });

  const chosen = new SvelteSet<string>();
  let busy = $state<string | null>(null);
  let splitting = $state(false);

  const who = $derived(person.name ?? 'this person');
  const acts = $derived<BarAct[]>([
    {
      id: 'reject',
      label: `Not ${who}`,
      icon: 'circle-x',
      title: `These faces are not ${who}`,
    },
    {
      id: 'confirm',
      label: 'Confirm',
      icon: 'circle-check',
      title: `These faces are ${who}`,
    },
    {
      id: 'split',
      label: 'Split off',
      icon: 'split',
      title: 'Move these faces to a new person',
    },
    {
      id: 'cover',
      label: 'Use as cover',
      icon: 'cover',
      disabledReason:
        chosen.size === 1 ? undefined : 'Select one face to use as the cover',
    },
  ]);

  function changed(): void {
    chosen.clear();
    void list.load(true);
    onchanged();
  }

  async function act(id: string): Promise<void> {
    const ids = [...chosen];
    if (id === 'split') {
      splitting = true;
      return;
    }
    busy = id;
    try {
      if (id === 'cover') await oncover(ids[0]!);
      else if (
        await judgeFaces(
          id as 'confirm' | 'reject',
          person.person_id,
          person.name,
          ids,
          changed,
        )
      )
        chosen.clear();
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
    {#if list.status === 'ready' && list.total > 0}
      <span class="text-body text-fg-2 tabular-nums">{plural(list.total, 'face')}</span>
    {/if}
  </div>
  {#if chosen.size > 0}
    <SelectionBar
      summary="{plural(chosen.size, 'face')} selected"
      ariaLabel="Acts on the selected faces"
      testid="faces-bar"
      onclear={() => chosen.clear()}
      {acts}
      {busy}
      onact={(id) => void act(id)}
    />
  {/if}
  <FaceGrid {list} selected={chosen} failedTitle="The faces did not load">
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
    faceIds={[...chosen]}
    onclose={() => (splitting = false)}
    onsplit={changed}
  />
{/if}
