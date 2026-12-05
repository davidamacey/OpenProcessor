<script lang="ts">
  /**
   * "Same person?": the faces the library thinks may be one person, closest first, to be
   * confirmed or refused. One at a time shows the face beside the person's confirmed faces,
   * with the review keys (Enter yes, D no, N skip, the arrows to move); all at once is a grid
   * to choose from. A verdict applies at once with an Undo. The order and counts are served.
   */
  import { onMount, untrack } from 'svelte';
  import { SvelteSet } from 'svelte/reactivity';
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Kbd from '$components/ui/Kbd.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { FaceCard } from '$contracts/ts/libraryWire';
  import {
    FACES_PAGE_LIMIT,
    getPersonFaces,
    getPersonSuggestions,
  } from '$lib/api_libraryPeople';
  import { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import FaceGrid from '$lib/components/library/people/FaceGrid.svelte';
  import FaceImage from '$lib/components/library/people/FaceImage.svelte';
  import { judgeFaces, personLabel } from '$lib/components/library/people/peopleActs';
  import PeopleErrorState from '$lib/components/library/people/PeopleErrorState.svelte';
  import { PersonStore } from '$lib/components/library/people/personStore.svelte';
  import SelectionBar, {
    type BarAct,
  } from '$lib/components/library/people/SelectionBar.svelte';
  import { SuggestionQueue } from '$lib/components/library/people/suggestionQueue.svelte';
  import { formatTotal } from '$lib/format/count';
  import { clearPadding } from '$lib/library/barClearance.svelte';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { backClick } from '$lib/navigation/historyBack';
  import { keyboardStore } from '$stores/keyboard.svelte';
  import { keymapStore } from '$stores/keymap.svelte';

  interface Props {
    personId: string;
  }
  let { personId }: Props = $props();

  /** How many of the person's confirmed faces are shown to compare with. */
  const COMPARE = 6;

  // the route keys this screen by the person

  // svelte-ignore state_referenced_locally
  const person = new PersonStore(personId);
  const suggestions = new CursorList<FaceCard>((cursor, signal) =>
    getPersonSuggestions(personId, { cursor, limit: FACES_PAGE_LIMIT }, signal).then(
      (res) => ({ ...res, items: res.faces }),
    ),
  );
  // The faces to compare with: the confirmed ones, else the faces the grouping already holds for
  // this person (a person nobody has confirmed yet would otherwise show nothing).
  const known = new CursorList<FaceCard>(async (cursor, signal) => {
    const read = (state: 'confirmed' | null) =>
      getPersonFaces(personId, { state, cursor, limit: COMPARE }, signal);
    const confirmed = await read('confirmed');
    const res =
      confirmed.faces.length > 0 || cursor !== null ? confirmed : await read(null);
    return { ...res, items: res.faces };
  });
  // the route keys this screen by the person
  // svelte-ignore state_referenced_locally
  const queue = new SuggestionQueue(
    suggestions,
    personId,
    () => person.person?.name ?? null,
  );

  onMount(() => {
    void person.load();
    void suggestions.load();
    void known.load();
    return () => {
      person.dispose();
      suggestions.dispose();
      known.dispose();
    };
  });

  const name = $derived(person.person?.name ?? null);
  const who = $derived(personLabel(name));
  const backPath = $derived(`/library/people/${encodeURIComponent(personId)}` as const);
  let mode = $state('one');
  const chosen = new SvelteSet<string>();
  let busy = $state<string | null>(null);
  const current = $derived(queue.current);
  const hasReference = $derived(known.status === 'ready' && known.items.length > 0);
  const allConfirmed = $derived(known.items.every((f) => f.state === 'confirmed'));

  function reread(): void {
    chosen.clear();
    void suggestions.load(true);
    void person.load(true);
    void known.load(true);
  }

  async function judgeChosen(id: string): Promise<void> {
    busy = id;
    const ok = await judgeFaces(
      id as 'confirm' | 'reject',
      personId,
      name,
      [...chosen],
      reread,
    );
    busy = null;
    if (ok) chosen.clear();
  }

  const acts = $derived<BarAct[]>([
    { id: 'confirm', label: `Yes, ${who}`, icon: 'circle-check', variant: 'primary' },
    { id: 'reject', label: `Not ${who}`, icon: 'circle-x' },
  ]);

  $effect(() => {
    if (mode !== 'one') return;
    keyboardStore.setScope('review');
    // Enter on the focused "Open the photo" link follows the link; it is not the confirm key.
    const reg = (id: string, run: () => void) =>
      keyboardStore.registerAction(
        id,
        (e) => (e.target instanceof HTMLAnchorElement ? false : void run()),
        'review',
      );
    const offs = [
      reg(
        'review.queue.confirm',
        () =>
          void queue.judge('confirm').then(() => untrack(() => void person.load(true))),
      ),
      reg(
        'review.queue.discard',
        () =>
          void queue.judge('reject').then(() => untrack(() => void person.load(true))),
      ),
      reg('review.skip', () => queue.next()),
      reg('review.queue.next', () => queue.next()),
      reg('review.queue.prev', () => queue.prev()),
    ];
    return () => offs.forEach((off) => off());
  });

  async function judgeCurrent(verdict: 'confirm' | 'reject'): Promise<void> {
    await queue.judge(verdict);
    void person.load(true);
  }
</script>

<PageShell data-testid="suggestion-review">
  <PageHeader
    title="Same person?"
    description={person.person ? `Check each face against ${who}.` : undefined}
  >
    {#snippet actions()}
      <a
        class="btn touch:min-h-11"
        href={resolve(libraryHref(backPath) as '/')}
        onclick={backClick}
        data-testid="review-back"
      >
        <Icon name="arrow-left" size={16} />Back to {who}
      </a>
      {#if suggestions.status === 'loading'}
        <div class="h-8 w-56 touch:h-11" data-testid="review-toggle-skeleton">
          <Skeleton block />
        </div>
      {:else if suggestions.status === 'ready' && suggestions.items.length > 0}
        <Segmented
          label="How to review"
          value={mode}
          options={[
            { value: 'one', label: 'One at a time' },
            { value: 'all', label: 'All at once' },
          ]}
          onchange={(v) => {
            mode = v;
            chosen.clear();
          }}
        />
      {/if}
    {/snippet}
  </PageHeader>

  {#if suggestions.status === 'loading'}
    <div class="grid gap-6 md:grid-cols-2" data-testid="review-loading">
      <div>
        <Skeleton block class="aspect-square w-full max-w-md" />
        <div class="mt-4 flex flex-wrap gap-2" data-testid="review-acts-skeleton">
          {#each [0, 1, 2, 3] as i (i)}
            <div class="h-8 w-28 touch:h-11"><Skeleton block /></div>
          {/each}
        </div>
      </div>
      <Skeleton lines={4} />
    </div>
  {:else if suggestions.status === 'failed'}
    <PeopleErrorState
      title="The suggestions did not load"
      error={suggestions.error}
      onretry={() => void suggestions.load()}
    />
  {:else if suggestions.items.length === 0}
    <EmptyState
      icon="faces"
      title="No suggestions to review"
      description="Every face is sorted for now. New suggestions appear when new photos are grouped."
    >
      {#snippet action()}
        <a class="btn btn-primary" href={resolve(libraryHref(backPath) as '/')}>
          Back to {who}
        </a>
      {/snippet}
    </EmptyState>
  {:else if mode === 'one' && current}
    <p
      class="mb-3 text-body text-fg-2 tabular-nums"
      aria-live="polite"
      data-testid="review-position"
    >
      Face {queue.position.toLocaleString()} of {formatTotal(
        suggestions.total,
        suggestions.totalCapped,
        suggestions.totalUnknown,
      )}
    </p>
    <div class="grid gap-6 md:grid-cols-2">
      <section aria-labelledby="review-this-face">
        <h2 id="review-this-face" class="mb-2 text-title font-semibold text-fg-1">
          This face
        </h2>
        <FaceImage
          url={current.thumbnail_url}
          size={640}
          class="aspect-square w-full max-w-xs rounded-card"
        />
        <a
          class="mt-2 inline-flex min-h-6 items-center gap-1 text-body text-accent-text hover:underline touch:min-h-11"
          href={resolve(
            libraryHref(`/library/photo/${encodeURIComponent(current.image_id)}`) as '/',
          )}
          data-image-id={current.image_id}
          data-testid="review-open-photo"
        >
          Open the photo
        </a>
        <div class="mt-4 flex flex-wrap items-center gap-2" data-testid="review-acts">
          <Button
            variant={hasReference ? 'primary' : 'secondary'}
            icon="circle-check"
            loading={queue.busy}
            class="touch:min-h-11"
            data-testid="review-yes"
            onclick={() => void judgeCurrent('confirm')}
          >
            Yes, this is {who}
            <Kbd
              class="max-md:hidden"
              combo={keymapStore.combo('review.queue.confirm')}
            />
          </Button>
          <Button
            icon="circle-x"
            disabled={queue.busy}
            class="touch:min-h-11"
            data-testid="review-no"
            onclick={() => void judgeCurrent('reject')}
          >
            Not {who}
            <Kbd
              class="max-md:hidden"
              combo={keymapStore.combo('review.queue.discard')}
            />
          </Button>
          <Button
            variant="ghost"
            icon="arrow-right"
            disabled={!queue.canNext}
            title={queue.canNext ? undefined : 'This is the last face'}
            class="touch:min-h-11"
            data-testid="review-skip"
            onclick={() => queue.next()}
          >
            Skip
            <Kbd class="max-md:hidden" combo={keymapStore.combo('review.skip')} />
          </Button>
          <Button
            variant="ghost"
            icon="arrow-left"
            disabled={!queue.canPrev}
            title={queue.canPrev ? undefined : 'This is the first face'}
            class="touch:min-h-11"
            data-testid="review-prev"
            onclick={() => queue.prev()}
          >
            Previous face
          </Button>
        </div>
      </section>
      <section aria-labelledby="review-known">
        <h2 id="review-known" class="mb-2 text-title font-semibold text-fg-1">
          {#if allConfirmed}
            {name ? `${name}'s confirmed faces` : 'Confirmed faces'}
          {:else}
            Faces grouped as {who}
          {/if}
        </h2>
        {#if known.status === 'loading'}
          <Skeleton block class="h-32 w-full" />
        {:else if known.items.length === 0}
          <p class="text-body text-fg-2" data-testid="review-no-reference">
            No face is grouped as {who} yet, so there is nothing to compare this face with.
            Open the photo to see who is in it.
          </p>
        {:else}
          <ul class="grid max-w-md grid-cols-3 gap-2" data-testid="review-known">
            {#each known.items as face (face.face_id)}
              <li>
                <FaceImage
                  url={face.thumbnail_url}
                  size={240}
                  class="aspect-square w-full rounded-control"
                />
              </li>
            {/each}
          </ul>
        {/if}
      </section>
    </div>
  {:else}
    <div class="mb-3 flex flex-wrap items-center gap-3">
      <Button
        size="sm"
        icon="circle-check"
        data-testid="review-select-all"
        onclick={() => suggestions.items.forEach((f) => chosen.add(f.face_id))}
      >
        Select all {plural(suggestions.items.length, 'face')}
      </Button>
      <span class="text-body text-fg-2 tabular-nums">
        {plural(suggestions.total, 'face')} to review
      </span>
    </div>
    {#if chosen.size > 0}
      <SelectionBar
        summary="{plural(chosen.size, 'face')} selected"
        ariaLabel="Acts on the selected faces"
        testid="review-bar"
        onclear={() => chosen.clear()}
        {acts}
        {busy}
        onact={(id) => void judgeChosen(id)}
      />
    {/if}
    <div style:padding-bottom={clearPadding('0px')}>
      <FaceGrid
        list={suggestions}
        label="Suggested faces"
        selected={chosen}
        failedTitle="The suggestions did not load"
      >
        {#snippet empty()}<span></span>{/snippet}
      </FaceGrid>
    </div>
  {/if}
</PageShell>
