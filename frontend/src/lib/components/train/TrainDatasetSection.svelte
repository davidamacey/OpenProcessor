<script lang="ts">
  /** /train's dataset card (which frozen export the run trains on) and,
   *  when the backend serves it, the single-class dataset export panel. */
  import Disclosure from '$components/ui/Disclosure.svelte';
  import ClassSplitTable from '$components/export/ClassSplitTable.svelte';
  import { formatCount } from '$lib/format/count';
  import { classesStore } from '$stores/classes.svelte';
  import {
    datasetLabel,
    latestExportLabel,
    newerExportLeftImagesOut,
  } from '$lib/train/trainDisplay';
  import { refKey, refOfDataset } from '$lib/train/exportRef';
  import {
    MULTI_CLASS,
    type TrainDatasetController,
  } from '$lib/train/trainDatasetController.svelte';
  import type { TrainSingleClassExport } from '$lib/train/trainSingleClassExport.svelte';

  interface Props {
    dataset: TrainDatasetController;
    exporter: TrainSingleClassExport;
  }

  let { dataset, exporter }: Props = $props();
</script>

<!-- Dataset header -->
<section class="rounded-md border border-line bg-surface-1 p-4">
  <div class="flex items-center justify-between gap-3">
    <h2 class="text-meta text-fg-2 font-semibold">Dataset</h2>
    <div
      class="flex items-center gap-1 text-meta"
      role="radiogroup"
      aria-label="Dataset kind"
    >
      <span class="mr-1 text-fg-3" aria-hidden="true">Kind</span>
      <button
        type="button"
        role="radio"
        title="One model that tells all your classes apart"
        aria-checked={dataset.datasetKind === MULTI_CLASS}
        class="min-h-6 touch:min-h-11 rounded border px-2 py-0.5 {dataset.datasetKind ===
        MULTI_CLASS
          ? 'border-accent bg-accent-soft text-accent-text'
          : 'border-line-strong bg-surface-0 text-fg-2 hover:bg-surface-2'}"
        onclick={() => dataset.selectDatasetKind(MULTI_CLASS)}
      >
        Multi-class
      </button>
      {#if dataset.datasetExportAvailable}
        <button
          type="button"
          role="radio"
          aria-checked={dataset.datasetKind === dataset.datasetExportSpec?.datasetKind}
          class="min-h-6 touch:min-h-11 rounded border px-2 py-0.5 {dataset.datasetKind ===
          dataset.datasetExportSpec?.datasetKind
            ? 'border-accent bg-accent-soft text-accent-text'
            : 'border-line-strong bg-surface-0 text-fg-2 hover:bg-surface-2'}"
          onclick={() =>
            dataset.selectDatasetKind(dataset.datasetExportSpec!.datasetKind)}
        >
          {dataset.datasetExportSpec!.label}{dataset.datasetExportSpec!.singleClass
            ? ' (single-class)'
            : ''}
        </button>
      {/if}
    </div>
  </div>
  {#if dataset.kindDatasets.length > 0}
    <label class="mt-3 block">
      <span class="mb-1 block text-meta text-fg-2">
        dataset version ({dataset.kindDatasets.length} available — pick a sample, subset, or
        the full set)
      </span>
      <select
        bind:value={dataset.selectedExportKey}
        class="w-full rounded-md border border-line-strong bg-surface-0 px-2 py-1.5 text-meta text-fg-1 focus:border-accent focus:outline-none"
      >
        <option value="">
          {latestExportLabel(
            dataset.kindDatasets.find((d) => d.is_current)?.exported_at,
            newerExportLeftImagesOut(dataset.kindDatasets),
          )}
        </option>
        {#each dataset.kindDatasets as d (refKey(refOfDataset(d)))}
          <option value={refKey(refOfDataset(d))}>{datasetLabel(d)}</option>
        {/each}
      </select>
    </label>
  {/if}
  {#if dataset.datasetExport}
    <p class="mt-1 break-all text-body text-fg-1">
      <code>{refKey(dataset.datasetExport)}</code>
    </p>
    {#if dataset.datasetKind === dataset.datasetExportSpec?.datasetKind}
      <p class="mt-2 text-meta text-fg-2">
        {dataset.datasetExportSpec.blurb}
      </p>
    {:else if dataset.showsCurrentExport && dataset.multiClassExportState?.class_split_counts}
      <!-- Current export's own contents (OpenProcessor df01309's
           GET {API_PREFIX}/export/status) — only valid for the current
           export, so this branch renders for the `current` symlink or an
           explicit pick of that same directory, never a past version. m-train-card (2026-09-24): this used to show the
           classesStore-wide validated total (which counted
           test_holdout crops too), a different — and often much
           bigger — number than what this specific export actually
           contains. -->
      <div class="mt-2 flex flex-wrap gap-2 text-meta text-fg-2">
        {#if dataset.multiClassExportState.class_count != null}
          <span class="rounded border border-line-strong bg-surface-0 px-1.5 py-0.5">
            {#if dataset.multiClassExportState.classes_with_objects != null}
              {dataset.multiClassExportState.classes_with_objects} of {dataset
                .multiClassExportState.class_count}
              classes with objects
            {:else}
              {dataset.multiClassExportState.class_count} classes
            {/if}
          </span>
        {/if}
        {#if dataset.multiClassExportState.image_count != null || dataset.multiClassExportState.object_count != null}
          <span
            class="rounded border border-line-strong bg-surface-0 px-1.5 py-0.5 tabular-nums"
          >
            {formatCount(dataset.multiClassExportState.object_count)} objects in {formatCount(
              dataset.multiClassExportState.image_count,
            )} images
            {#if dataset.multiClassExportState.group_key}
              <span class="text-fg-3">
                (by {dataset.multiClassExportState.group_key})
              </span>
            {/if}
          </span>
        {/if}
        {#if dataset.multiClassExportState.split_counts}
          <span
            class="rounded border border-line-strong bg-surface-0 px-1.5 py-0.5 tabular-nums"
            title="Images per split"
          >
            images: train {dataset.multiClassExportState.split_counts.train.toLocaleString()}
            · val
            {dataset.multiClassExportState.split_counts.val.toLocaleString()}
            · test {dataset.multiClassExportState.split_counts.test.toLocaleString()}
          </span>
        {/if}
        {#if dataset.multiClassExportState.split_object_counts}
          <span
            class="rounded border border-line-strong bg-surface-0 px-1.5 py-0.5 tabular-nums"
            title="Objects (label lines) per split"
          >
            objects: train {dataset.multiClassExportState.split_object_counts.train.toLocaleString()}
            · val {dataset.multiClassExportState.split_object_counts.val.toLocaleString()}
            · test {dataset.multiClassExportState.split_object_counts.test.toLocaleString()}
          </span>
        {/if}
      </div>
      {@const classCount = dataset.multiClassExportState.class_split_counts.length}
      <Disclosure class="mt-2 text-meta text-fg-2" summaryClass="hover:text-fg-1">
        {#snippet summary()}per-class object counts ({classCount}){/snippet}
        <ClassSplitTable
          class="mt-1 max-h-48"
          rows={dataset.multiClassExportState.class_split_counts}
        />
      </Disclosure>
    {:else}
      <!-- No per-export split data: the operator picked a past export
           version /export/status can't describe (or no export has run
           yet) — clearly labelled as the dataset-wide global pool, not
           this export's own contents. -->
      <p class="mt-2 flex flex-wrap gap-2 text-meta text-fg-2">
        <span class="rounded border border-line-strong bg-surface-0 px-1.5 py-0.5">
          {classesStore.classes.filter((c) => !c.deprecated).length} classes (global pool)
        </span>
        <span
          class="rounded border border-line-strong bg-surface-0 px-1.5 py-0.5 tabular-nums"
        >
          {classesStore.classes
            .reduce((acc, c) => acc + (c.validated_count ?? 0), 0)
            .toLocaleString()} validated crops (global pool, not this export)
        </span>
      </p>
    {/if}
  {:else if dataset.datasetKind === dataset.datasetExportSpec?.datasetKind}
    <p class="mt-1 text-body text-fg-2">
      {`No ${dataset.datasetExportSpec?.label} yet. Build one below.`}
    </p>
  {:else if dataset.datasetMessage}
    <p class="mt-1 text-body text-fg-2">{dataset.datasetMessage}</p>
  {/if}
</section>

{#if dataset.datasetExportAvailable && dataset.datasetExportSpec}
  <!-- Single-class dataset export, gated on the /methods `export` axis -->
  <section class="rounded-md border border-line bg-surface-1 p-4">
    <div class="flex items-center justify-between gap-3">
      <h2 class="text-meta text-fg-2 font-semibold">
        {dataset.datasetExportSpec.label}
      </h2>
      <button
        type="button"
        class="rounded border border-line-strong bg-surface-0 px-2.5 py-1 text-meta text-fg-1 hover:bg-surface-2 disabled:opacity-50"
        onclick={exporter.runSingleClassExport}
        disabled={exporter.singleClassExporting}
      >
        {exporter.singleClassExporting
          ? 'Exporting…'
          : `Build ${dataset.datasetExportSpec.label}`}
      </button>
    </div>
    <div class="mt-3 flex flex-wrap items-end gap-4">
      <label class="block">
        <span class="mb-1 block text-meta text-fg-2">image mode</span>
        <select
          bind:value={exporter.singleClassImageMode}
          disabled={exporter.singleClassExporting}
          class="rounded-md border border-line-strong bg-surface-0 px-2 py-1.5 text-body text-fg-1 focus:border-accent focus:outline-none"
        >
          <option value="whole_frame">whole frame</option>
          <option value="item_crop">parent crop</option>
        </select>
      </label>
      <label class="block">
        <span class="mb-1 block text-meta text-fg-2">image size</span>
        <select
          bind:value={exporter.singleClassImgSize}
          disabled={exporter.singleClassExporting}
          class="rounded-md border border-line-strong bg-surface-0 px-2 py-1.5 text-body text-fg-1 focus:border-accent focus:outline-none"
        >
          <option value={640}>640 (fast)</option>
          <option value={1280}>1280 (full)</option>
        </select>
      </label>
      <label class="block">
        <span class="mb-1 block text-meta text-fg-2">
          sample N positives (blank = all)
        </span>
        <input
          type="number"
          min="0"
          step="500"
          placeholder="all"
          bind:value={exporter.singleClassMaxPositives}
          disabled={exporter.singleClassExporting}
          class="w-32 rounded-md border border-line-strong bg-surface-0 px-2 py-1.5 text-body text-fg-1 focus:border-accent focus:outline-none"
        />
      </label>
      <label class="flex items-center gap-2 pb-1.5">
        <input
          type="checkbox"
          data-testid="single-class-collapse"
          bind:checked={exporter.singleClassCollapse}
          disabled={exporter.singleClassExporting}
        />
        <span class="text-meta text-fg-2">collapse near-duplicate frames</span>
      </label>
    </div>
    <p class="mt-2 text-caption text-fg-3">
      N samples positives spread <em>evenly across clusters</em> — build a small set first,
      then a larger one from the same labeled pool for progressive training.
    </p>
    {#if dataset.singleClassExport}
      <p class="mt-1 break-all text-body text-fg-1">
        <code>{refKey(dataset.singleClassExport)}</code>
      </p>
    {/if}
    {#if exporter.singleClassExportMessage}
      <p class="mt-2 text-meta text-fg-2">{exporter.singleClassExportMessage}</p>
    {:else}
      <p class="mt-2 text-meta text-fg-3">{dataset.datasetExportSpec.blurb}</p>
    {/if}
  </section>
{/if}
