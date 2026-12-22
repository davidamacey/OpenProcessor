<script lang="ts">
  /**
   * Statistics: the last snapshot of the library (counts, bytes, photos added per day, photos
   * per capture year) with the time it was computed. Every figure and sentence is served;
   * "Refresh" starts the job that computes the snapshot again and follows it to its end.
   */
  import { onMount } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import Card from '$components/ui/Card.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { JobRefWire, LibraryStatistics } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getStatistics, refreshStatistics } from '$lib/api_libraryRunning';
  import { formatBytes } from '$lib/format/bytes';
  import { formatCount } from '$lib/format/count';
  import { formatInstant } from '$lib/format/date';
  import { JOB_DONE_STATUSES, type JobView } from '$lib/types_jobs';
  import { toastStore } from '$stores/toast.svelte';
  import FollowedJob from './FollowedJob.svelte';
  import UploadHeatmap from './UploadHeatmap.svelte';

  let stats = $state<LibraryStatistics | null>(null);
  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let refreshing = $state(false);
  let count = $state<JobRefWire | null>(null);
  let counting = $state(false);
  const ctrl = new AbortController();

  async function load(): Promise<void> {
    try {
      stats = await getStatistics(ctrl.signal);
      status = 'ready';
    } catch (e) {
      if (ctrl.signal.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  async function refresh(): Promise<void> {
    if (refreshing) return;
    refreshing = true;
    try {
      count = await refreshStatistics();
      toastStore.success(`${count.label} started`);
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      refreshing = false;
    }
  }

  function countEnded(job: JobView): void {
    if (JOB_DONE_STATUSES.includes(job.status)) void load();
  }

  onMount(() => {
    void load();
    return () => ctrl.abort();
  });

  const counts = $derived(
    stats
      ? [
          ['Photos', stats.n_photos],
          ['Videos', stats.n_videos],
          ['Live photos', stats.n_live_photos],
          ['RAW pairs', stats.n_raw_pairs],
        ]
      : [],
  );
  const sizes = $derived(
    stats
      ? [
          ['Uploaded originals', stats.bytes_uploaded],
          ['Originals on your folders', stats.bytes_on_folders],
          ['Videos', stats.bytes_videos],
        ]
      : [],
  );
  const years = $derived(Object.entries(stats?.photos_by_year ?? {}));
  const yearPeak = $derived(Math.max(1, ...years.map(([, n]) => n)));
</script>

<PageShell width="full" data-testid="statistics-page">
  <PageHeader title="Statistics" describing={status === 'loading'}>
    {#snippet meta()}
      {#if stats?.computed_at}
        <span class="text-meta text-fg-3" data-testid="stats-as-of">
          As of {formatInstant(stats.computed_at)}
        </span>
      {/if}
    {/snippet}
    {#snippet actions()}
      {#if stats?.computed_at}
        <Button
          icon="refresh-cw"
          loading={refreshing || counting}
          data-testid="stats-refresh"
          onclick={() => void refresh()}
        >
          Refresh
        </Button>
      {/if}
    {/snippet}
  </PageHeader>

  {#if count}
    <div class="mb-4">
      {#key count}
        <FollowedJob
          jobId={count.id}
          label={count.label}
          bind:busy={counting}
          onended={countEnded}
        />
      {/key}
    </div>
  {/if}

  {#if status === 'loading'}
    <div data-testid="stats-loading"><Skeleton lines={6} /></div>
  {:else if status === 'failed'}
    <ErrorState
      title="The statistics did not load"
      {error}
      onretry={() => {
        status = 'loading';
        void load();
      }}
    />
  {:else if stats && !stats.computed_at}
    <EmptyState icon="statistics" title="Not computed yet" description={stats.sentence}>
      {#snippet action()}
        <Button
          variant="primary"
          icon="refresh-cw"
          loading={refreshing || counting}
          data-testid="stats-refresh"
          onclick={() => void refresh()}
        >
          Compute now
        </Button>
      {/snippet}
    </EmptyState>
  {:else if stats}
    <Section title="In your library">
      <div class="grid grid-cols-2 gap-3 md:grid-cols-4">
        {#each counts as [label, n] (label)}
          <Card>
            <p class="text-meta text-fg-3">{label}</p>
            <p class="text-kpi font-semibold text-fg-1 tabular-nums">
              {formatCount(n as number)}
            </p>
          </Card>
        {/each}
      </div>
    </Section>

    <Section title="Space used">
      <div class="grid grid-cols-2 gap-3 md:grid-cols-3">
        {#each sizes as [label, n] (label)}
          <Card>
            <p class="text-meta text-fg-3">{label}</p>
            <p class="text-kpi font-semibold text-fg-1 tabular-nums">
              {formatBytes(n as number)}
            </p>
          </Card>
        {/each}
      </div>
    </Section>

    <Section title="Photos added per day">
      <Card>
        <UploadHeatmap days={stats.days} endDay={stats.computed_at!.slice(0, 10)} />
      </Card>
    </Section>

    <Section title="Photos per year taken">
      <ul class="flex flex-col gap-2" data-testid="years">
        {#each years as [year, n] (year)}
          <li class="flex items-center gap-3 text-body" data-testid="year-row">
            <span class="w-12 shrink-0 text-fg-2 tabular-nums">{year}</span>
            <span class="h-3 flex-1 rounded-chip bg-surface-2" aria-hidden="true">
              <span
                class="block h-3 rounded-chip bg-accent"
                style="width: {(n / yearPeak) * 100}%"
              ></span>
            </span>
            <span class="w-20 shrink-0 text-right text-fg-1 tabular-nums">
              {formatCount(n)}
            </span>
          </li>
        {/each}
      </ul>
    </Section>
  {/if}
</PageShell>
