<!--
  The served ingest detector and policy from `GET {API_PREFIX}/ingest/config`,
  on `/ingest`. Read-only: every value is the served one. The policy is edited
  on `/settings/ingest-policy`.
-->
<script lang="ts">
  import Disclosure from '$components/ui/Disclosure.svelte';
  import { resolve } from '$app/paths';
  import { RESOLUTION_SHORT } from '$lib/detector/classResolution';
  import { projectHref } from '$lib/projectPaths';
  import type { IngestConfig } from '$lib/types_ingest';

  let { config }: { config: IngestConfig } = $props();

  const detector = $derived(config.detector ?? null);
  const policy = $derived(config.policy ?? null);
  // The class a detection gets is the ingest policy's `detect.class_resolution`, not the
  // detector's own `assigns_class` (a classifier head).
  const classPolicy = $derived(
    RESOLUTION_SHORT[policy?.detect?.class_resolution ?? 'by_name'],
  );

  const detectFacts = $derived.by(() => {
    const d = policy?.detect;
    if (!d) return [] as string[];
    const out: string[] = [];
    if (d.min_confidence != null) out.push(`min confidence ${d.min_confidence}`);
    if (d.min_box_area_frac != null) out.push(`min box area ${d.min_box_area_frac}`);
    if (d.max_per_image != null) out.push(`max ${d.max_per_image} per image`);
    if (d.classes != null) out.push(`only ${d.classes.length} classes`);
    if (d.exclude_classes?.length) out.push(`excluding ${d.exclude_classes.length}`);
    return out;
  });
</script>

<section
  class="space-y-2 rounded border border-line bg-surface-1/40 p-3 text-body"
  data-testid="ingest-detector-card"
>
  <h2 class="font-medium text-fg-1">Detector</h2>
  {#if detector === null}
    <p class="text-fg-2">No detector reported.</p>
  {:else}
    <dl class="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-meta">
      <dt class="text-fg-3">Model</dt>
      <dd class="text-fg-1">
        {detector.display_name} (version {detector.version})
      </dd>
      <dt class="text-fg-3">Input size</dt>
      <dd class="text-fg-1">{detector.input_size}</dd>
      <dt class="text-fg-3">Class</dt>
      <dd class="text-fg-1" data-testid="detector-class-policy">
        {classPolicy}
      </dd>
      <dt class="text-fg-3">Classifier head</dt>
      <dd class="text-fg-1" data-testid="detector-assigns-class">
        {detector.assigns_class ? 'yes' : 'no'}
      </dd>
      <dt class="text-fg-3">Confidence floor applies</dt>
      <dd class="text-fg-1">{detector.confidence_floor_applies ? 'yes' : 'no'}</dd>
    </dl>
    <Disclosure class="text-meta" summaryClass="text-fg-2">
      {#snippet summary()}{detector.n_labels} labels{/snippet}
      <table class="mt-2 w-full text-left">
        <thead class="text-fg-3">
          <tr><th class="pr-3">id</th><th class="pr-3">name</th><th>slug</th></tr>
        </thead>
        <tbody>
          {#each detector.labels as l (l.class_id)}
            <tr class="border-t border-line">
              <td class="pr-3 text-fg-2"><code>{l.class_id}</code></td>
              <td class="pr-3 text-fg-1">{l.name}</td>
              <td class="text-fg-2"><code>{l.slug}</code></td>
            </tr>
          {/each}
        </tbody>
      </table>
    </Disclosure>
  {/if}
  {#if policy}
    <p class="text-meta text-fg-2" data-testid="detector-policy-summary">
      Embedding: {policy.embedding?.mode ?? 'all'}{#if detectFacts.length > 0}; detect
        filter: {detectFacts.join(', ')}{/if}.
      <a
        class="text-accent-text hover:underline"
        href={resolve(projectHref('/settings/ingest-policy'))}
      >
        Edit the ingest policy
      </a>
    </p>
  {/if}
</section>
