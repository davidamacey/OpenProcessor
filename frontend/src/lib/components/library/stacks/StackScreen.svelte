<script lang="ts">
  /**
   * One stack: every photo of it, best first, each with the server's reasons for its place and
   * its score. A person can make another photo the top (kept through every later run), keep
   * only the top and trash the rest, break the stack apart, or change what is in it with the
   * duplicate screen's own dialog (its decisions apply from the next run of near copies). Two to
   * four photos, the ones ticked or else the four best, open side by side in the compare view.
   */
  import RedactLayer from '$components/privacy/RedactLayer.svelte';
  import { onMount } from 'svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import CompareView from '$components/library/compare/CompareView.svelte';
  import NearDupGroupModal from '$components/nearDup/NearDupGroupModal.svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { resolveApiUrl } from '$lib/api';
  import FindNearCopies from '$lib/components/library/stacks/FindNearCopies.svelte';
  import { StackStore } from '$lib/components/library/stacks/stackStore.svelte';
  import { TOP_SOURCE_LABEL } from '$lib/components/library/stacks/stackLabels';
  import { plural } from '$lib/format/plural';
  import { runAct } from '$lib/library/libraryActs';
  import { libraryHref, libraryPathOf } from '$lib/library/libraryUrl';
  import { backTo } from '$lib/projectPaths';

  let { groupId }: { groupId: string } = $props();

  // svelte-ignore state_referenced_locally
  const store = new StackStore(groupId);
  let adjusting = $state(false);
  let decided = $state(false);
  let busy = $state<'keep' | 'break' | null>(null);
  // The photos ticked for the compare, and the compare while it is open.
  const MOST_COMPARED = 4;
  let ticked = $state<string[]>([]);
  let comparing = $state<string[] | null>(null);

  onMount(() => {
    void store.load();
    return () => store.dispose();
  });

  const members = $derived(store.stack?.members ?? []);
  // A compare is of pictures: a video is not offered. With none ticked, the best four are compared.
  const photos = $derived(members.filter((m) => m.media_kind === 'photo'));
  const compareIds = $derived(
    ticked.length >= 2
      ? ticked
      : ticked.length === 0
        ? photos.slice(0, MOST_COMPARED).map((m) => m.image_id)
        : [],
  );
  const reasonsOf = $derived(
    Object.fromEntries(members.map((m) => [m.image_id, m.reasons])),
  );
  function tick(id: string, on: boolean): void {
    ticked = on ? [...ticked, id] : ticked.filter((t) => t !== id);
  }
  const toStacks = () => void goto(resolve(libraryHref('/library/stacks') as '/'));

  /** The two acts name the stack's own photos as their selection; the route acts on the stack. */
  async function act(
    id: 'keep' | 'break',
    write: () => ReturnType<StackStore['keepTop']>,
    done: (photos: string) => string,
  ): Promise<void> {
    if (busy) return;
    busy = id;
    let changes = 0;
    const ok = await runAct(
      { write, done },
      [{ image_ids: members.map((m) => m.image_id), filter: null, buckets: null }],
      () => {
        // The first call is the write: the stack is gone, so the person goes to the list.
        // A later one is an Undo; if the person is still on the list, take them to the stack
        // they got back.
        if (changes++ === 0) return;
        if (libraryPathOf(page.url.pathname) === '/library/stacks') {
          void goto(
            resolve(libraryHref(`/library/stacks/${encodeURIComponent(groupId)}`) as '/'),
          );
        }
      },
    );
    busy = null;
    if (ok) toStacks();
  }
</script>

<PageShell width="full" data-testid="stack-screen">
  <PageHeader
    title={store.stack ? `Stack of ${plural(members.length, 'photo')}` : 'Stack'}
    description={store.stack
      ? `${store.stack.reason_label}. ${TOP_SOURCE_LABEL[store.stack.top_source] ?? store.stack.top_source}. Photos are listed best first.`
      : undefined}
    describing={store.status === 'loading'}
    back={backTo('/library/stacks')}
  >
    {#snippet actions()}
      {#if store.status === 'ready'}
        <Button
          variant="danger"
          icon="trash"
          loading={busy === 'keep'}
          disabled={busy !== null}
          title="Move every photo of this stack except the top one to the trash"
          data-testid="keep-top"
          onclick={() =>
            void act(
              'keep',
              store.keepTop,
              (photos) => `${photos} moved to trash, the top photo kept`,
            )}
        >
          Keep the top, trash {plural(members.length - 1, 'other photo')}
        </Button>
        <Button
          icon="compare"
          disabled={compareIds.length < 2}
          disabledReason="Tick at least two photos of the stack to compare, or none to compare the best four."
          title={ticked.length >= 2
            ? 'Compare the ticked photos side by side'
            : 'Compare the best four photos side by side'}
          data-testid="compare-stack"
          onclick={() => (comparing = compareIds)}
        >
          Compare
        </Button>
        <Button
          icon="pencil"
          title="Decide which photos belong together"
          data-testid="change-members"
          onclick={() => (adjusting = true)}
        >
          Change what is in this stack
        </Button>
        <Button
          icon="split"
          loading={busy === 'break'}
          disabled={busy !== null}
          title="Take the photos out of this stack; they stay in your library"
          data-testid="break-stack"
          onclick={() =>
            void act(
              'break',
              store.unstack,
              (photos) => `Stack broken apart, ${photos} are no longer stacked`,
            )}
        >
          Break this stack
        </Button>
      {/if}
    {/snippet}
  </PageHeader>

  {#if decided}
    <div
      class="mb-4 flex flex-wrap items-center gap-3 rounded-card border border-line bg-surface-1 p-3"
      role="status"
      data-testid="stack-decided"
    >
      <span class="text-body text-fg-2">
        Your decision is saved. It changes this stack the next time near copies are found.
      </span>
      <FindNearCopies onfound={() => void store.load(true)} />
    </div>
  {/if}

  {#if store.status === 'loading'}
    <ul
      class="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3"
      data-testid="stack-loading"
    >
      {#each [0, 1, 2] as i (i)}
        <li class="flex flex-col gap-2">
          <Skeleton block class="aspect-[4/3] w-full" />
          <Skeleton lines={3} />
        </li>
      {/each}
    </ul>
  {:else if store.status === 'failed'}
    <ErrorState
      title="This stack did not load"
      error={store.error}
      onretry={() => void store.load()}
    />
  {:else}
    <ul
      class="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3"
      data-testid="stack-members"
    >
      {#each members as m (m.image_id)}
        {@const top = m.image_id === store.stack?.top_image_id}
        <li
          class="flex flex-col gap-2 rounded-card border border-line bg-surface-1 p-3"
          data-testid="stack-member"
          data-top={top || undefined}
        >
          <a
            href={resolve(
              libraryHref(`/library/photo/${encodeURIComponent(m.image_id)}`) as '/',
            )}
            class="relative block overflow-hidden rounded-card bg-surface-2"
            aria-label="Open {m.alt}"
            data-testid="stack-member-photo"
            data-image-id={m.image_id}
            title="Open {m.alt}"
          >
            <img
              src={resolveApiUrl(m.thumbnail_url)}
              alt={m.alt}
              loading="lazy"
              class="aspect-[4/3] w-full object-cover"
            />
            <RedactLayer boxes={m.redact} pending={m.redact_pending} aspect={m.aspect} />
          </a>
          <div class="flex flex-wrap items-center gap-2">
            {#if top}<Chip tone="accent">Top</Chip>{/if}
            <span class="text-body font-medium text-fg-1 tabular-nums">
              No. {m.rank} of {members.length}
            </span>
          </div>
          {#if m.reasons.length > 0}
            <ul class="list-inside list-disc text-meta text-fg-2" data-testid="reasons">
              {#each m.reasons as reason (reason)}
                <li>{reason}</li>
              {/each}
            </ul>
          {/if}
          {#if m.media_kind === 'photo'}
            <label class="flex items-center gap-2 text-meta text-fg-2 touch:min-h-11">
              <input
                type="checkbox"
                checked={ticked.includes(m.image_id)}
                disabled={!ticked.includes(m.image_id) && ticked.length >= MOST_COMPARED}
                data-testid="compare-tick"
                onchange={(e) => tick(m.image_id, e.currentTarget.checked)}
              />
              Compare this photo
            </label>
          {/if}
          {#if !top}
            <div class="mt-auto">
              <Button
                size="sm"
                loading={store.busyTop === m.image_id}
                disabled={store.busyTop !== null}
                title="Make this the top photo of the stack. Every later run keeps your choice."
                aria-label="Make this the top, photo {m.rank} of {members.length}"
                data-testid="make-top"
                onclick={() => void store.setTop(m.image_id)}
              >
                Make this the top
              </Button>
            </div>
          {/if}
        </li>
      {/each}
    </ul>
  {/if}
</PageShell>

{#if comparing}
  <CompareView
    imageIds={comparing}
    notes={reasonsOf}
    onclose={() => (comparing = null)}
    onchanged={() => void store.load(true)}
  />
{/if}

{#if adjusting && store.stack}
  <NearDupGroupModal
    level="image"
    group={{ group_id: store.stack.group_id, purpose: 'dedup', size: members.length }}
    onclose={() => (adjusting = false)}
    ondecided={() => (decided = true)}
    compare
  />
{/if}
