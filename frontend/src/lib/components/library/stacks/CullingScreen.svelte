<script lang="ts">
  /**
   * Culling: what the library suggests you pick and reject, with the measured value and the limit
   * behind each suggestion. Nothing is written until you press Apply, which first counts the
   * photos it would mark; the write is one operation that Undo takes back. A photo you flagged
   * yourself is never overwritten. The limits and weights open in a drawer.
   */
  import { onMount } from 'svelte';
  import { resolve } from '$app/paths';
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
  } from '$lib/components/library/stacks/stackLabels';
  import { formatCount, pluralTotal } from '$lib/format/count';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';

  const store = new CullingStore();
  let editing = $state(false);

  onMount(() => {
    void store.load();
    return () => store.dispose();
  });

  const nothingToApply = $derived(store.counts.pick + store.counts.reject === 0);
  const number = (n: number | null): string =>
    n === null
      ? 'not measured'
      : n.toLocaleString(undefined, { maximumFractionDigits: 2 });
</script>

<PageShell width="full" data-testid="culling-screen">
  <PageHeader
    title="Culling"
    description={store.status === 'ready' && store.total > 0
      ? `${pluralTotal(store.total, store.totalCapped, 'photo')} with a suggestion. Nothing changes until you apply.`
      : undefined}
    describing={store.status === 'loading'}
  >
    {#snippet actions()}
      {#if store.status === 'ready'}
        <Button
          icon="settings"
          title="Change the limits and weights culling uses"
          data-testid="culling-settings"
          onclick={() => (editing = true)}>Culling settings</Button
        >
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
      <Chip tone="success">{formatCount(store.counts.pick)} suggested picks</Chip>
      <Chip tone="danger">{formatCount(store.counts.reject)} suggested rejects</Chip>
      <Chip>{formatCount(store.counts.none)} with no suggestion</Chip>
    </div>

    <div
      class="mb-4 flex flex-wrap items-end gap-3"
      role="group"
      aria-label="Apply the suggestions"
    >
      <Segmented
        label="Apply"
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
            ? 'There is nothing to apply'
            : 'Count the photos this would mark'}
          data-testid="culling-apply"
          onclick={() => void store.askPreview()}>Apply suggestions</Button
        >
      {:else}
        <span class="text-body text-fg-1" role="status" data-testid="culling-preview"
          >This marks {plural(store.preview, 'photo')}. Undo is offered afterwards.</span
        >
        <Button
          variant="primary"
          loading={store.applying}
          disabled={store.preview === 0}
          title={store.preview === 0 ? 'No photo would change' : undefined}
          data-testid="culling-confirm"
          onclick={() => void store.apply()}>Mark {plural(store.preview, 'photo')}</Button
        >
        <Button disabled={store.applying} onclick={() => store.cancelPreview()}
          >Cancel</Button
        >
      {/if}
    </div>

    {#if store.suggestions.length === 0}
      <EmptyState
        icon="funnel"
        title="Nothing to cull"
        description="No photo is below the limits culling uses. Change the limits in Culling settings to see more suggestions."
      >
        {#snippet action()}
          <a class="btn btn-primary" href={resolve(libraryHref('/library') as '/')}
            >Go to Photos</a
          >
        {/snippet}
      </EmptyState>
    {:else}
      <ul
        class="grid grid-cols-1 gap-4 md:grid-cols-3 lg:grid-cols-4"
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
              class="block overflow-hidden rounded-card bg-surface-2"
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
            </a>
            <div>
              <Chip tone={s.suggest === 'pick' ? 'success' : 'danger'}
                >{SUGGEST_LABEL[s.suggest] ?? s.suggest}</Chip
              >
            </div>
            <ul class="text-meta text-fg-2" data-testid="culling-reasons">
              {#each s.reasons as r (r.label)}
                <li>
                  {r.label}{#if r.value !== null || r.threshold !== null}:
                    <span class="tabular-nums">{number(r.value)}</span
                    >{#if r.threshold !== null}, limit <span class="tabular-nums"
                        >{number(r.threshold)}</span
                      >{/if}{/if}
                </li>
              {/each}
            </ul>
          </li>
        {/each}
      </ul>
      {#if store.nextCursor}
        <div class="mt-4 flex justify-center">
          <Button
            loading={store.moreBusy}
            onclick={() => void store.more()}
            data-testid="load-more">Show more suggestions</Button
          >
        </div>
      {/if}
    {/if}
  {/if}
</PageShell>

{#if editing && store.profile}
  <CullingProfileDrawer
    profile={store.profile}
    saving={store.saving}
    error={store.profileError}
    onsave={(draft) => store.saveProfile(draft)}
    onclose={() => (editing = false)}
  />
{/if}
