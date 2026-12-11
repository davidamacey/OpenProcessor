<script lang="ts">
  /**
   * The Ingest page's sticky Pipeline rail, visible on every tab: how many images are in, how much
   * detection is still pending (the served worklog, polled here so the clustering gate knows on
   * any tab), and the cluster run with its Activate button.
   */
  import ClusterRunPanel from '$components/clusters/ClusterRunPanel.svelte';
  import Card from '$components/ui/Card.svelte';
  import IngestStatusTable from '$lib/components/ingest/IngestStatusTable.svelte';
  import RegionDrainPanel from '$lib/components/ingest/RegionDrainPanel.svelte';
  import StagesCard from '$components/processing/StagesCard.svelte';
  import type { StageName } from '$lib/processing/skipStages';
  import { panelFor } from '$lib/projects/projectPanels';
  import type { IngestRegionDrainResponse } from '$contracts/ts/curationWire';
  import { projectsStore } from '$stores/projects.svelte';

  interface Props {
    refreshToken: number;
    regionConfigured: boolean;
    drainPollIntervalS: number;
    skipped: StageName[];
    onDrainUpdate: (next: IngestRegionDrainResponse | null, observedAt: number) => void;
  }
  let {
    refreshToken,
    regionConfigured,
    drainPollIntervalS,
    skipped,
    onDrainUpdate,
  }: Props = $props();
</script>

<aside
  class="flex flex-col gap-3 lg:sticky lg:top-4 lg:self-start"
  aria-label="Pipeline"
  data-testid="ingest-pipeline-rail"
>
  <h2 class="text-title font-semibold text-fg-1">Pipeline</h2>
  <Card>
    <IngestStatusTable {refreshToken} />
  </Card>
  <StagesCard {skipped} />
  {#if regionConfigured}
    <Card data-testid="ingest-rail-detection">
      <RegionDrainPanel
        compact
        pollIntervalS={drainPollIntervalS}
        onUpdate={onDrainUpdate}
      />
    </Card>
  {/if}
  {#if panelFor(projectsStore.kind, 'clustering')}
    <ClusterRunPanel primary={false} />
  {/if}
</aside>
