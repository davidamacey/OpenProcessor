<script lang="ts">
  /**
   * What this deployment has on and off (`GET {API_PREFIX}/system/capabilities`): the footprint and
   * the card, then one row per feature with its served name, On or Off and, for a feature that is
   * off, the served sentence that says why and what turns it on. The one place that lists every
   * feature the rest of the app hides.
   */
  import Card from '$components/ui/Card.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { capabilitiesStore } from '$stores/capabilities.svelte';

  $effect(() => {
    void capabilitiesStore.ensure();
  });

  const doc = $derived(capabilitiesStore.doc);
  const gpuText = $derived(
    doc?.gpu
      ? `${doc.gpu.name}, ${(doc.gpu.memory_mib / 1024).toFixed(0)} GB`
      : 'No card recorded',
  );
</script>

<section class="mt-6" data-testid="capabilities">
  <h2 class="mb-2 text-body font-medium text-fg-1">What is on and off</h2>
  {#if doc}
    <p class="mb-2 text-meta text-fg-2" data-testid="capabilities-summary">
      Footprint: {doc.footprint}. Card: {gpuText}.
    </p>
    <Card padded={false}>
      <ul class="divide-y divide-line">
        {#each doc.features as f (f.name)}
          <li
            class="flex items-center justify-between gap-3 px-4 py-3"
            data-capability={f.name}
            data-available={f.available}
          >
            <div class="min-w-0">
              <h3 class="text-body font-medium text-fg-1">{f.label}</h3>
              <p class="text-meta text-fg-2">{f.words}</p>
            </div>
            {#if f.available}
              <Chip tone="success" icon="check">On</Chip>
            {:else}
              <Chip tone="neutral" icon="minus">Off</Chip>
            {/if}
          </li>
        {/each}
      </ul>
    </Card>
  {:else if capabilitiesStore.error}
    <ErrorState
      title="What is on and off did not load"
      message={capabilitiesStore.error}
      onretry={() => void capabilitiesStore.ensure()}
    />
  {:else}
    <Skeleton block class="h-32 w-full" />
  {/if}
</section>
