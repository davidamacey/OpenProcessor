<script lang="ts">
  /**
   * One ingest source as the backend served it: location, triggers with their last
   * and next times, queue counts, the scan in progress, the last run, the objects
   * that failed, and the actions the backend allows now.
   */
  import Disclosure from '$components/ui/Disclosure.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import ScrollRegion from '$components/ui/ScrollRegion.svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import { formatWhen, scanText, STATUS_TONE } from '$lib/ingest/sourcesFormat';
  import type { IngestSources } from '$lib/ingest/sourcesController.svelte';
  import type { IngestSourceStatus, SourceObjectError } from '$lib/types_ingestSources';

  interface Props {
    source: IngestSourceStatus;
    controller: IngestSources;
  }
  let { source, controller }: Props = $props();

  let confirmingRemove = $state(false);

  async function removeNow(): Promise<void> {
    if (await controller.remove(source.source_id)) confirmingRemove = false;
  }

  // The first page of failures is the served one; the foot reads the next served pages by itself. The
  // cursor is the served one until the first page is loaded past.
  let extra = $state<SourceObjectError[]>([]);
  let advanced = $state<string | null | undefined>(undefined);
  let loadingMore = $state(false);
  let moreError = $state<string | null>(null);
  const served = $derived(source.errors ?? []);
  const shownErrors = $derived([
    ...served,
    ...extra.filter((e) => !served.some((s) => s.key === e.key && s.etag === e.etag)),
  ]);
  const nextCursor = $derived(
    advanced === undefined ? (source.errors_next_cursor ?? null) : advanced,
  );
  const errorTotal = $derived(source.counts.failed + source.counts.dead);

  async function loadMoreErrors(): Promise<void> {
    if (!nextCursor || loadingMore) return;
    loadingMore = true;
    moreError = null;
    const page = await controller.moreErrors(source.source_id, nextCursor);
    loadingMore = false;
    if (!page) {
      moreError = controller.actionError ?? 'The next page did not load.';
      return;
    }
    extra = [...extra, ...page.errors];
    advanced = page.next_cursor;
  }

  const triggers = $derived(source.triggers);
  const noTriggers = $derived(
    !triggers.watch?.enabled && !triggers.schedule?.enabled && !triggers.webhook_enabled,
  );
</script>

<article
  class="space-y-2 rounded border border-line p-3"
  data-testid="source-card"
  data-source-id={source.source_id}
>
  <header class="flex flex-wrap items-baseline justify-between gap-2">
    <div class="min-w-0">
      <h3 class="text-body font-semibold text-fg-1">{source.name}</h3>
      <p class="text-meta break-all text-fg-2"><code>{source.location}</code></p>
    </div>
    <span class="chip">{source.backend === 's3' ? 'S3' : 'folder'}</span>
  </header>

  <div class="flex flex-wrap gap-2 text-meta" data-testid="source-counts">
    <span class="chip">pending {source.counts.pending}</span>
    <span class="chip">ingested {source.counts.done}</span>
    <span
      class="chip {source.counts.failed > 0 ? 'border-warn-line text-warn-text' : ''}"
    >
      retrying {source.counts.failed}
    </span>
    <span
      class="chip {source.counts.dead > 0 ? 'border-danger-line text-danger-text' : ''}"
    >
      gave up {source.counts.dead}
    </span>
  </div>

  {#if source.scan.active}
    <p class="text-meta text-accent-text" data-testid="source-scan">
      {scanText(source.scan)}
    </p>
  {/if}

  <dl
    class="grid grid-cols-1 gap-x-4 gap-y-1 text-meta sm:grid-cols-2"
    data-testid="source-triggers"
  >
    {#if triggers.watch?.enabled}
      <div>
        <dt class="text-fg-3">Watch every {triggers.watch.interval_s}s</dt>
        <dd class="text-fg-1">
          last {formatWhen(source.watch.last_poll_at)} · next {formatWhen(
            source.watch.next_poll_at,
          )}
        </dd>
        {#if source.watch.error}
          <dd class="text-danger-text" data-testid="source-watch-error">
            {source.watch.error}
            {#if source.watch.backoff_until}(retry after {formatWhen(
                source.watch.backoff_until,
              )}){/if}
          </dd>
        {/if}
      </div>
    {/if}
    {#if triggers.schedule?.enabled}
      <div>
        <dt class="text-fg-3">
          Schedule <code>{triggers.schedule.cron}</code> UTC
        </dt>
        <dd class="text-fg-1">
          last {formatWhen(source.schedule.last_fire_at)} · next {formatWhen(
            source.schedule.next_fire_at,
          )}
        </dd>
      </div>
    {/if}
    {#if triggers.webhook_enabled}
      <div class="sm:col-span-2">
        <dt class="text-fg-3">Webhook</dt>
        <dd class="break-all text-fg-1" data-testid="source-webhook-path">
          <code>{source.webhook.path}</code>
        </dd>
        <dd class="text-fg-2">
          {source.webhook.received} received · {source.webhook.queued} queued · {source
            .webhook.duplicates} repeated · {source.webhook.ignored} ignored · last {formatWhen(
            source.webhook.last_event_at,
          )}
        </dd>
      </div>
    {/if}
    {#if noTriggers}
      <div class="text-fg-3">No triggers: runs only when you start it.</div>
    {/if}
  </dl>

  {#if source.last_run}
    <p class="text-meta text-fg-2" data-testid="source-last-run">
      Last run
      <span class={STATUS_TONE[source.last_run.status] ?? ''}>
        {source.last_run.status.replaceAll('_', ' ')}
      </span>
      · {formatWhen(source.last_run.started_at)} · ingested {source.last_run.ingested} · duplicates
      {source.last_run.duplicates} · failed {source.last_run.failed}
      {#if source.last_run.error}<span class="text-danger-text">
          — {source.last_run.error}
        </span>{/if}
    </p>
  {:else if source.scan.last}
    <p class="text-meta text-fg-2">
      Last scan {formatWhen(source.scan.last.finished_at)}: {source.scan.last.listed} listed,
      {source.scan.last.queued} new.
    </p>
  {/if}

  {#if shownErrors.length > 0}
    <Disclosure
      data-testid="source-errors"
      class="text-meta"
      summaryClass="text-danger-text"
    >
      {#snippet summary()}{errorTotal} object{errorTotal === 1 ? '' : 's'} with errors{/snippet}
      <ScrollRegion label="Objects with errors" class="max-h-40">
        <ul class="mt-1">
          {#each shownErrors as e (e.key + e.etag)}
            <li class="border-b border-line py-1 break-all">
              <code>{e.key}</code>
              <span class="text-fg-3"> [{e.state}, {e.attempts} tries]</span>
              <span class="text-danger-text"> — {e.error}</span>
            </li>
          {/each}
        </ul>
        {#if nextCursor}
          <InfiniteFooter
            compact
            shown={shownErrors.length}
            total={errorTotal}
            capped={false}
            unknown={false}
            noun="failed objects"
            loading={loadingMore}
            error={moreError}
            testid="source-errors-more"
            onmore={loadMoreErrors}
          />
        {/if}
      </ScrollRegion>
    </Disclosure>
  {/if}

  <div class="flex flex-wrap items-center gap-2">
    <button
      class="btn btn-primary btn-sm"
      type="button"
      data-testid="source-run"
      disabled={!source.can_run || controller.busy}
      onclick={() => void controller.run(source.source_id)}
    >
      Run now
    </button>
    {#if source.can_retry_dead}
      <button
        class="btn btn-sm"
        type="button"
        data-testid="source-retry"
        disabled={controller.busy}
        onclick={() => void controller.retryDead(source.source_id)}
      >
        Retry the {source.counts.dead} that gave up
      </button>
    {/if}
    <button class="btn btn-sm" type="button" onclick={() => controller.openEdit(source)}>
      Edit
    </button>
    <button
      class="btn btn-sm"
      type="button"
      data-testid="source-remove"
      disabled={controller.busy}
      onclick={() => (confirmingRemove = true)}
    >
      Remove
    </button>
    {#if !source.can_run && source.blocked_message}
      <span class="text-meta text-warn-text" data-testid="source-blocked">
        {source.blocked_message}
      </span>
    {/if}
  </div>
</article>

{#if confirmingRemove}
  <ConfirmDialog
    title="Remove the source"
    confirmLabel="Remove"
    busy={controller.busy}
    onconfirm={() => void removeNow()}
    oncancel={() => (confirmingRemove = false)}
  >
    <p>
      Remove {source.name}? Its triggers stop and its queue is forgotten. Images already
      ingested stay in the project.
    </p>
    {#if controller.actionError}<p
        class="text-danger-text"
        data-testid="source-remove-error"
      >
        {controller.actionError}
      </p>{/if}
  </ConfirmDialog>
{/if}
