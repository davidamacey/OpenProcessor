<script lang="ts">
  /**
   * The Places of interest section of the library settings: whether the places-of-interest data
   * set (landmarks such as parks, museums and stations) is downloaded, the sizes it offers, the
   * install and its progress, and the licence and credit sentences. Every sentence, size and
   * state word is the server's; this draws them and the one act, the download. The status is read
   * again every few seconds while an install runs, and only then. A total the server does not know
   * yet shows a bar that only says it is working. It is mounted with the page's section props; it
   * writes no setting, so it uses only `busy`.
   */
  import { untrack } from 'svelte';
  import Badge from '$components/ui/Badge.svelte';
  import Button from '$components/ui/Button.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { formatCount } from '$lib/format/count';
  import { POINTS_POLL_MS, PointsController } from '$lib/library/pointsInstall.svelte';
  import type { SettingsSectionProps } from './sectionProps';

  let { busy }: SettingsSectionProps = $props();

  const points = new PointsController();

  $effect(() => {
    const ctrl = new AbortController();
    untrack(() => void points.load(ctrl.signal));
    return () => ctrl.abort();
  });

  // Polls only while the server says an install is under way; the cleanup stops it on leave or on end.
  $effect(() => {
    if (!points.running) return;
    const ctrl = new AbortController();
    const timer = setInterval(() => void points.refresh(ctrl.signal), POINTS_POLL_MS);
    return () => {
      clearInterval(timer);
      ctrl.abort();
    };
  });

  const install = $derived(points.points?.install ?? null);
  const percent = $derived(
    install?.total
      ? Math.min(100, Math.round((install.done / install.total) * 100))
      : null,
  );
  const tone = $derived(
    points.running
      ? 'info'
      : install?.state === 'completed'
        ? 'success'
        : install?.state === 'failed'
          ? 'danger'
          : 'neutral',
  );
</script>

<Section
  title="Places of interest"
  description="Name the landmark a photo was taken near, such as a park, a museum or a station."
>
  <div data-testid="points-section">
    {#if points.status === 'loading'}
      <Skeleton lines={3} />
    {:else if points.status === 'failed' || !points.points}
      <div class="flex flex-wrap items-center gap-3" data-testid="points-failed">
        <p class="text-body text-fg-2" role="status">
          The places of interest could not be read. The other settings still work.
        </p>
        <Button size="sm" class="touch:min-h-11" onclick={() => void points.load()}>
          Try again
        </Button>
      </div>
    {:else}
      <p class="text-body text-fg-1" data-testid="points-sentence">
        {points.points.sentence}
      </p>
      <p class="mt-1 text-meta text-fg-2" data-testid="points-offer">
        {points.points.offer.sentence}
      </p>
      {#if install}
        <div class="mt-3 max-w-md" data-testid="points-install">
          <p class="flex flex-wrap items-center gap-2 text-body text-fg-1">
            <Badge {tone}>{install.state_label}</Badge>
            {#if install.phase_label}
              <span data-testid="points-phase">{install.phase_label}</span>
            {/if}
          </p>
          {#if points.running}
            <div
              class="mt-2 h-2 w-full overflow-hidden rounded bg-surface-2"
              role="progressbar"
              aria-label="Download progress"
              aria-valuemin="0"
              aria-valuemax="100"
              aria-valuenow={percent ?? undefined}
              data-testid="points-progress"
            >
              <div
                class="h-full bg-accent-fill {percent === null
                  ? 'w-1/3 animate-pulse'
                  : 'transition-[width]'}"
                style={percent === null ? undefined : `width: ${percent}%`}
              ></div>
            </div>
            <p class="mt-1 text-meta text-fg-2 tabular-nums" data-testid="points-counts">
              {install.total === null
                ? formatCount(install.done)
                : `${formatCount(install.done)} / ${formatCount(install.total)}`}
            </p>
          {/if}
          {#if install.error}
            <p class="mt-2 text-body text-danger-text" data-testid="points-error">
              {install.error}
            </p>
          {/if}
        </div>
      {/if}
      {#if points.notice}
        <p
          class="mt-2 text-body text-danger-text"
          role="alert"
          data-testid="points-notice"
        >
          {points.notice}
        </p>
      {/if}
      <div class="mt-3">
        <Button
          icon="download"
          class="touch:min-h-11"
          loading={points.starting}
          disabled={busy || points.running}
          disabledReason={points.running
            ? 'A download is already running.'
            : 'Another change is being saved.'}
          data-testid="points-install-start"
          onclick={() => void points.start()}
        >
          {points.points.loaded ? 'Download again' : 'Download the places'}
        </Button>
      </div>
      <p class="mt-3 text-meta text-fg-3" data-testid="points-licence">
        {points.points.licence_sentence}
      </p>
      <p class="mt-1 text-meta text-fg-3" data-testid="points-credit">
        {points.points.attribution_sentence}
      </p>
    {/if}
  </div>
</Section>
