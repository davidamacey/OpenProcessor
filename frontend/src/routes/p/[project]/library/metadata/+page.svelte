<script lang="ts">
  /**
   * What the library's files say about themselves: cameras, where their times came from, files
   * with no date or no location, and the sidecar export. Counts and the parser version are the
   * served report; the page renders it with its loading, empty and failed states.
   */
  import LibraryHomeLink from '$components/library/LibraryHomeLink.svelte';
  import CameraClocksPanel from '$components/library/metadata/CameraClocksPanel.svelte';
  import CameraTable from '$components/library/report/CameraTable.svelte';
  import ReportStats from '$components/library/report/ReportStats.svelte';
  import { isEmptyReport } from '$components/library/report/reportRows';
  import Button from '$components/ui/Button.svelte';
  import CopyId from '$components/ui/CopyId.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { MetadataReport } from '$contracts/ts/libraryWire';
  import { getMetadataReport, postSidecarExport } from '$lib/api_libraryReport';
  import { apiErrorText } from '$lib/api_errors';
  import { followJob } from '$lib/jobs/followJob';
  import { toastStore } from '$stores/toast.svelte';

  type View =
    | { phase: 'loading' }
    | { phase: 'failed'; error: unknown }
    | { phase: 'ready'; report: MetadataReport };

  let view = $state<View>({ phase: 'loading' });
  let exporting = $state(false);
  let attempt = $state(0);

  $effect(() => {
    void attempt;
    const ctrl = new AbortController();
    view = { phase: 'loading' };
    getMetadataReport(ctrl.signal).then(
      (report) => (view = { phase: 'ready', report }),
      (error) => {
        if (!ctrl.signal.aborted) view = { phase: 'failed', error };
      },
    );
    return () => ctrl.abort();
  });

  const empty = $derived(view.phase === 'ready' && isEmptyReport(view.report));

  async function exportSidecars(): Promise<void> {
    exporting = true;
    try {
      const ref = await postSidecarExport({ selection: null, destination: 'mirror' });
      toastStore.info('Sidecar export started. You can keep using the library.');
      const job = await followJob(ref.id);
      if (job.status === 'completed' || job.status === 'completed_with_errors') {
        toastStore.success('Sidecar files are ready.');
      } else {
        toastStore.error(
          job.error_message ?? 'The sidecar export did not finish. Try again.',
        );
      }
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      exporting = false;
    }
  }
</script>

<PageShell>
  <PageHeader
    title="Metadata"
    description="What your files say about their cameras, dates and locations."
  >
    {#snippet actions()}
      <Button
        variant="primary"
        class="touch:min-h-11"
        icon="download"
        loading={exporting}
        disabled={view.phase !== 'ready' || empty}
        title={view.phase !== 'ready'
          ? 'Available when the report has loaded'
          : empty
            ? 'There are no photos to export yet'
            : 'Write sidecar files for your edited photos, so other apps see your edits'}
        data-testid="export-sidecars"
        onclick={exportSidecars}
      >
        Export sidecars
      </Button>
    {/snippet}
  </PageHeader>

  {#if view.phase === 'loading'}
    <div data-testid="report-loading">
      <ul
        class="mb-6 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4"
        data-testid="report-stats-skeleton"
      >
        {#each Array.from({ length: 4 }, (_, i) => i) as i (i)}
          <li data-testid="report-stat-skeleton"><Skeleton block class="h-24" /></li>
        {/each}
      </ul>
      <div data-testid="report-rows-skeleton"><Skeleton lines={6} /></div>
    </div>
  {:else if view.phase === 'failed'}
    <ErrorState
      title="The metadata report could not be loaded"
      error={view.error}
      onretry={() => attempt++}
    />
  {:else if empty}
    <EmptyState
      icon="metadata"
      title="No metadata yet"
      description="Camera details, dates and locations appear here once photos have been added to your library."
    >
      {#snippet action()}
        <LibraryHomeLink primary={false} />
      {/snippet}
    </EmptyState>
  {:else}
    <ReportStats report={view.report} />
    <Section
      title="Cameras"
      description="Check that each camera's clock was right: a wrong time zone shows as an unexpected offset."
    >
      {#if view.report.cameras.length === 0}
        <EmptyState
          icon="metadata"
          title="No camera details found"
          description="None of the files carry camera tags."
        />
      {:else}
        <CameraTable
          cameras={view.report.cameras}
          timeSourceLabels={view.report.time_source_labels}
          offsetLabels={view.report.offset_labels}
        />
      {/if}
    </Section>
    <CameraClocksPanel />
    <p class="flex items-center gap-1 text-meta text-fg-3" data-testid="report-parser">
      Read with the metadata reader
      <CopyId what="Metadata reader version" value={view.report.parser} />
    </p>
  {/if}
</PageShell>
