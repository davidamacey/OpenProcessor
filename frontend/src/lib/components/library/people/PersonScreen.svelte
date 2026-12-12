<script lang="ts">
  /**
   * One person: their name, how many photos and faces they have, and their photos or faces
   * (the tabs). The person is named, hidden or forgotten from here, and the suggestions
   * waiting for a yes or a no open the "same person?" review. Who they are often with and the
   * groups they belong to sit above the photos. A change is written against the revision on screen.
   */
  import { onMount, tick } from 'svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import PhotoGridSkeleton from '$components/library/PhotoGridSkeleton.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import Tabs from '$components/ui/Tabs.svelte';
  import FaceImage from '$lib/components/library/people/FaceImage.svelte';
  import PeopleErrorState from '$lib/components/library/people/PeopleErrorState.svelte';
  import BirthDateDialog from '$lib/components/library/people/BirthDateDialog.svelte';
  import ForgetPersonDialog from '$lib/components/library/people/ForgetPersonDialog.svelte';
  import PersonLinksPanel from '$lib/components/sharing/owner/PersonLinksPanel.svelte';
  import PersonFaces from '$lib/components/library/people/PersonFaces.svelte';
  import PersonMenu from '$lib/components/library/people/PersonMenu.svelte';
  import PersonPhotos from '$lib/components/library/people/PersonPhotos.svelte';
  import PersonRelations from '$lib/components/library/people/PersonRelations.svelte';
  import RenamePersonDialog from '$lib/components/library/people/RenamePersonDialog.svelte';
  import { PersonStore } from '$lib/components/library/people/personStore.svelte';
  import { plural } from '$lib/format/plural';
  import { birthButtonLabel } from '$lib/components/library/people/birthText';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { SearchReturn } from '$lib/library/searchReturn.svelte';
  import { backTo, projectHref } from '$lib/projectPaths';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    personId: string;
  }
  let { personId }: Props = $props();

  // the route keys this screen by the person

  // svelte-ignore state_referenced_locally
  const store = new PersonStore(personId);
  onMount(() => {
    void store.load();
    return () => store.dispose();
  });

  const person = $derived(store.person);
  const tab = $derived(page.url.searchParams.get('tab') === 'faces' ? 'faces' : 'photos');
  // Photos and Faces are tabs of this page, and a face opens the viewer: Back must not walk through them.
  const back = backTo('/library/people', { exact: true });
  const base = $derived<`/library/people/${string}`>(
    `/library/people/${encodeURIComponent(personId)}`,
  );
  let renaming = $state(false);
  let editingBirth = $state(false);
  let forgetting = $state(false);
  let facesEl = $state<HTMLElement | null>(null);
  const viewerReturn = new SearchReturn(() => facesEl);
  /** The shown tab is empty: its card carries the one primary act, the header acts are plain. */
  let tabEmpty = $state(false);
  let choosing = $state(false);

  const UNDO_TTL_MS = 8000;

  /** The control that opened the open dialog, by test id. A menu item is gone once the menu
   *  closes, so the menu's own button is where focus goes back to when the item opened it. */
  let openedFrom = $state('person-menu');

  function openDialog(open: () => void, from: string): void {
    openedFrom = from;
    open();
  }

  /** Closes the dialog and puts focus back on its opener; a button that left the page (the
   *  "Name this person" button once the person is named) leaves the menu button. */
  async function closeDialog(): Promise<void> {
    renaming = false;
    editingBirth = false;
    forgetting = false;
    await tick();
    const back =
      document.querySelector<HTMLElement>(`[data-testid="${openedFrom}"]`) ??
      document.querySelector<HTMLElement>('[data-testid="person-menu"]');
    back?.focus();
  }

  async function rename(name: string): Promise<boolean> {
    const ok = await store.change({ name });
    if (ok) toastStore.success(`Named ${name}`);
    return ok;
  }

  async function setHidden(hidden: boolean): Promise<void> {
    if (!(await store.change({ hidden }))) return;
    toastStore.push({
      kind: 'success',
      text: hidden ? 'Hidden from People' : 'Shown in People',
      ttl_ms: UNDO_TTL_MS,
      action: { label: 'Undo', run: () => void setHidden(!hidden) },
    });
  }

  async function setPinned(pinned: boolean): Promise<void> {
    if (!(await store.change({ pinned }))) return;
    toastStore.push({
      kind: 'success',
      text: pinned ? 'Pinned to the top of People' : 'Unpinned',
      ttl_ms: UNDO_TTL_MS,
      action: { label: 'Undo', run: () => void setPinned(!pinned) },
    });
  }

  async function setCover(faceId: string): Promise<void> {
    if (await store.change({ cover_face_id: faceId }))
      toastStore.success('Cover changed');
  }
</script>

<div
  class="flex h-full min-h-0 w-full max-w-page-wide flex-col"
  data-testid="person-screen"
>
  <PageShell width="full" class="pb-0">
    {#if store.status === 'loading'}
      <PageHeader title="Loading the person" titleLoading describing {back}>
        {#snippet meta()}
          <div class="size-10 shrink-0" data-testid="person-avatar-skeleton">
            <Skeleton block class="rounded-full" />
          </div>
        {/snippet}
        {#snippet actions()}
          <div class="h-8 w-28" data-testid="person-actions-skeleton">
            <Skeleton block />
          </div>
        {/snippet}
      </PageHeader>
    {:else if store.status === 'failed' || !person}
      <PageHeader title="Person" {back} />
      <PeopleErrorState
        title="This person did not load"
        error={store.error}
        onretry={() => void store.load()}
      />
    {:else}
      <PageHeader
        title={person.name ?? 'Unnamed person'}
        {back}
        description="{plural(person.photo_count, 'photo')}, {plural(
          person.face_count,
          'face',
        )}"
      >
        {#snippet meta()}
          <FaceImage url={person.cover_url} class="size-10 shrink-0 rounded-full" />
          {#if person.hidden}<Chip icon="eye-off">Hidden</Chip>{/if}
          {#if person.pinned}<Chip icon="pin">Pinned</Chip>{/if}
        {/snippet}
        {#snippet actions()}
          {#if !person.name}
            <Button
              variant={tabEmpty || choosing ? 'secondary' : 'primary'}
              icon="pencil"
              class="touch:min-h-11"
              data-testid="person-name"
              onclick={() => openDialog(() => (renaming = true), 'person-name')}
            >
              Name this person
            </Button>
          {/if}
          {#if person.name}
            <Button
              variant="secondary"
              icon="calendar"
              class="touch:min-h-11"
              data-testid="person-birth"
              title={person.birth_date ? 'Change birth date' : undefined}
              onclick={() => openDialog(() => (editingBirth = true), 'person-birth')}
            >
              {person.birth_date
                ? birthButtonLabel(person.birth_date, person.age_years)
                : 'Add birth date'}
            </Button>
          {/if}
          {#if person.suggested_count > 0}
            <a
              class="btn touch:min-h-11 {person.name && !tabEmpty && !choosing
                ? 'btn-primary'
                : ''}"
              href={resolve(libraryHref(`${base}/review`) as '/')}
              data-testid="person-review"
            >
              Review {plural(person.suggested_count, 'suggestion')}
            </a>
          {/if}
          <PersonMenu
            {person}
            onrename={() => openDialog(() => (renaming = true), 'person-menu')}
            onhide={() => void setHidden(!person.hidden)}
            onpin={() => void setPinned(!person.pinned)}
            onforget={() => openDialog(() => (forgetting = true), 'person-menu')}
          />
        {/snippet}
      </PageHeader>
    {/if}
  </PageShell>

  {#if store.status === 'loading'}
    <div class="px-4 md:px-gutter" data-testid="person-loading">
      <div class="mb-4 h-8 w-56" data-testid="person-tabs-skeleton">
        <Skeleton block />
      </div>
      <PhotoGridSkeleton />
    </div>
  {:else if person}
    <PersonLinksPanel {personId} />
    <PersonRelations
      {personId}
      name={person.name}
      oftenWith={person.often_with}
      groups={person.groups}
    />
    <div class="px-4 md:px-gutter">
      <Tabs
        label="Photos or faces"
        value={tab}
        replace
        items={[
          { id: 'photos', label: 'Photos', href: projectHref(base) },
          {
            id: 'faces',
            label: 'Faces',
            href: projectHref(`${base}?tab=faces`),
            count: person.face_count,
          },
        ]}
      />
    </div>
    {#if tab === 'photos'}
      <PersonPhotos
        {personId}
        name={person.name}
        suggested={person.suggested_count}
        faces={person.face_count}
        bind:empty={tabEmpty}
      />
    {:else}
      <div class="min-h-0 flex-1 overflow-y-auto pt-4" bind:this={facesEl}>
        <PersonFaces
          {person}
          {viewerReturn}
          bind:empty={tabEmpty}
          bind:choosing
          onchanged={() => void store.load(true)}
          oncover={setCover}
        />
      </div>
    {/if}
  {/if}
</div>

{#if renaming && person}
  <RenamePersonDialog
    name={person.name}
    onsave={rename}
    onclose={() => void closeDialog()}
  />
{/if}
{#if editingBirth && person}
  <BirthDateDialog
    birth={person.birth_date ?? null}
    onsave={(b) => store.setBirthDate(b)}
    onclose={() => void closeDialog()}
  />
{/if}
{#if forgetting && person}
  <ForgetPersonDialog
    {personId}
    name={person.name}
    onclose={() => void closeDialog()}
    onforgotten={() => void goto(resolve(libraryHref('/library/people') as '/'))}
  />
{/if}
