<script lang="ts">
  /**
   * Culling: what the library suggests you pick and reject, with the measured value and the limit
   * behind each suggestion. Nothing is written until you mark them, which first counts the
   * photos it would mark; the write is one operation that Undo takes back. A photo you flagged
   * yourself is never overwritten. The limits and weights open in a drawer. Two to four ticked
   * photos open side by side in the compare view.
   */
  import RedactLayer from '$components/privacy/RedactLayer.svelte';
  import { onMount } from 'svelte';
  import { resolve } from '$app/paths';
  import CompareView from '$components/library/compare/CompareView.svelte';
  import LibraryHomeLink from '$components/library/LibraryHomeLink.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { resolveApiUrl } from '$lib/api';
  import CullingProfileDrawer from '$lib/components/library/stacks/CullingProfileDrawer.svelte';
  import { CullingStore } from '$lib/components/library/stacks/cullingStore.svelte';
  import HideLowQualitySwitch from '$lib/components/library/stacks/HideLowQualitySwitch.svelte';
  import StacksTabs from '$lib/components/library/stacks/StacksTabs.svelte';
  import {
    ACCEPT_OPTIONS,
    SUGGEST_LABEL,
    markCount,
  } from '$lib/components/library/stacks/stackLabels';
  import { formatCount, formatTotal, pluralTotal } from '$lib/format/count';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { libraryHistory } from '$stores/libraryHistory.svelte';

  const store = new CullingStore();
  let editing = $state(false);
  // The photos ticked for the compare, and the compare while it is open.
  const MOST_COMPARED = 4;
  let ticked = $state<string[]>([]);
  let comparing = $state<string[] | null>(null);
  const reasonsOf = $derived(
    Object.fromEntries(
      store.suggestions.map((s) => [s.image_id, s.reasons.map((r) => r.text)]),
    ),
  );
  function tick(id: string, on: boolean): void {
    ticked = on ? [...ticked, id] : ticked.filter((t) => t !== id);
  }

  onMount(() => {
    void store.load();
    return () => store.dispose();
  });

  const toMark = $derived(markCount(store.counts, store.accept));
  const nothingToApply = $derived(toMark.n === 0);
</script>

<PageShell width="full" data-testid="culling-screen">
  <PageHeader
    title="Culling"
    description={store.status === 'ready' && store.total > 0
      ? `${pluralTotal(store.total, store.totalCapped, 'photo')} with a suggestion. Nothing changes until you mark them.`
      : 'Photos the library suggests you keep or reject, from how sharp, bright and well framed they are. Nothing changes until you mark them.'}
    describing={store.status === 'loading'}
  >
    {#snippet actions()}
      {#if store.status === 'ready'}
        <Button
          icon="compare"
          disabled={ticked.length < 2}
          disabledReason="Tick two to four photos to compare them side by side."
          title="Compare the ticked photos side by side"
          data-testid="culling-compare"
          onclick={() => (comparing = ticked)}
        >
          Compare
        </Button>
        <Button
          icon="history"
          title="See what was marked and undo it"
          data-testid="culling-history"
          onclick={() => libraryHistory.show()}
        >
          History
        </Button>
        <Button
          icon="settings"
          title="Change the limits and weights culling uses"
          data-testid="culling-settings"
          onclick={() => (editing = true)}
        >
          Culling settings
        </Button>
      {/if}
    {/snippet}
  </PageHeader>
  <StacksTabs current="culling" />

  <div class="mb-4"><HideLowQualitySwitch /></div>

  {#if store.status === 'loading'}
    <div data-testid="culling-loading">
      <Skeleton lines={2} class="mb-4 w-80" />
      <div class="grid grid-cols-1 gap-4 md:grid-cols-3">
        {#each [0, 1, 2] as i (i)}
          <Skeleton block class="aspect-[4/3] w-full" />
        {/each}
      </div>
    </div>
  {:else if store.status === 'failed'}
    <ErrorState
      title="Your culling suggestions did not load"
      error={store.error}
      onretry={() => void store.load()}
    />
  {:else}
    <div
      class="mb-4 flex flex-wrap items-center gap-2"
      aria-label="Suggestions"
      data-testid="culling-counts"
    >
      <Chip tone="success">
        {formatTotal(store.counts.pick, store.counts.pick_capped, false)} suggested picks
      </Chip>
      <Chip tone="danger">
        {formatTotal(store.counts.reject, store.counts.reject_capped, false)} suggested rejects
      </Chip>
      <Chip>{formatCount(store.counts.none)} with no suggestion</Chip>
    </div>

    <div
      class="mb-4 flex flex-wrap items-end gap-3"
      role="group"
      aria-label="Mark the suggestions"
    >
      <Segmented
        label="Mark"
        showLabel
        value={store.accept}
        options={ACCEPT_OPTIONS.map((o) => ({ ...o }))}
        onchange={(v) => {
          store.accept = v;
          store.cancelPreview();
        }}
      />
      {#if store.preview === null}
        <Button
          variant="primary"
          loading={store.previewBusy}
          disabled={nothingToApply}
          title={nothingToApply
            ? 'There is nothing to mark'
            : 'Shows how many photos this would mark, and marks nothing until you confirm'}
          data-testid="culling-apply"
          onclick={() => void store.askPreview()}
        >
          {nothingToApply
            ? 'Mark the suggestions'
            : `Mark ${pluralTotal(toMark.n, toMark.capped, 'suggestion')}`}
        </Button>
      {:else}
        <span class="text-body text-fg-1" role="status" data-testid="culling-preview">
          This marks {plural(store.preview, 'photo')}. Undo is offered afterwards.
        </span>
        <Button
          variant="primary"
          loading={store.applying}
          disabled={store.preview === 0}
          title={store.preview === 0 ? 'No photo would change' : undefined}
          data-testid="culling-confirm"
          onclick={() => void store.apply()}
        >
          Mark {plural(store.preview, 'photo')}
        </Button>
        <Button disabled={store.applying} onclick={() => store.cancelPreview()}>
          Cancel
        </Button>
      {/if}
    </div>

    {#if store.suggestions.length === 0}
      <EmptyState
        icon="funnel"
        title="Nothing to cull"
        description="No photo is below the limits culling uses. Change the limits in Culling settings to see more suggestions."
      >
        {#snippet action()}
          <LibraryHomeLink />
        {/snippet}
      </EmptyState>
    {:else}
      <div class="@container">
        <ul
          class="grid grid-cols-2 gap-3 @2xl:grid-cols-3 @2xl:gap-4 @4xl:grid-cols-4"
          data-testid="culling-suggestions"
        >
          {#each store.suggestions as s (s.image_id)}
            <li
              class="flex flex-col gap-2 rounded-card border border-line bg-surface-1 p-3"
              data-testid="culling-suggestion"
              data-suggest={s.suggest}
            >
              <a
                href={resolve(
                  libraryHref(`/library/photo/${encodeURIComponent(s.image_id)}`) as '/',
                )}
                class="relative block overflow-hidden rounded-card bg-surface-2"
                aria-label="Open {s.alt}"
                data-testid="culling-photo"
                data-image-id={s.image_id}
                title="Open {s.alt}"
              >
                <img
                  src={resolveApiUrl(s.thumbnail_url)}
                  alt={s.alt}
                  loading="lazy"
                  class="aspect-[4/3] w-full object-cover"
                />
                <RedactLayer
                  boxes={s.redact}
                  pending={s.redact_pending}
                  aspect={s.aspect}
                />
              </a>
              <label class="flex items-center gap-2 text-meta text-fg-2 touch:min-h-11">
                <input
                  type="checkbox"
                  checked={ticked.includes(s.image_id)}
                  disabled={!ticked.includes(s.image_id) &&
                    ticked.length >= MOST_COMPARED}
                  data-testid="compare-tick"
                  onchange={(e) => tick(s.image_id, e.currentTarget.checked)}
                />
                Compare this photo
              </label>
              <div>
                <Chip tone={s.suggest === 'pick' ? 'success' : 'danger'}>
                  {SUGGEST_LABEL[s.suggest] ?? s.suggest}
                </Chip>
              </div>
              <ul
                class="flex flex-col gap-1.5 text-meta text-fg-2"
                data-testid="culling-reasons"
              >
                {#each s.reasons as r (r.label)}
                  <li class="border-l-2 border-line pl-2">{r.text}</li>
                {/each}
              </ul>
            </li>
          {/each}
        </ul>
      </div>
      {#if store.nextCursor}
        <InfiniteFooter
          shown={store.suggestions.length}
          total={store.total}
          capped={store.totalCapped}
          unknown={store.totalUnknown}
          noun="suggestions"
          loading={store.moreBusy}
          error={store.moreError}
          testid="load-more"
          onmore={() => store.more()}
        />
      {/if}
    {/if}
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

{#if editing && store.profile}
  <CullingProfileDrawer
    profile={store.profile}
    saving={store.saving}
    error={store.profileError}
    onsave={(draft) => store.saveProfile(draft)}
    onclose={() => (editing = false)}
  />
{/if}
