<script lang="ts">
  /** /export's YOLO export progress and result modal. */
  import { getManifestUrl } from '$lib/api_export';
  import { formatCount } from '$lib/format/count';
  import Modal from '$components/Modal.svelte';
  import {
    downloadUrl,
    type ExportRunController,
  } from '$lib/export/exportRunController.svelte';

  interface Props {
    run: ExportRunController;
  }

  let { run }: Props = $props();
</script>

<!-- Export progress modal -->
{#if run.exportModalOpen}
  <Modal label="Export progress" onclose={run.closeExportModal}>
    <h3 class="mb-3 text-title font-semibold">YOLO export</h3>
    {#if run.noAnswer}
      <p class="text-body text-warn-text" data-testid="export-no-answer">
        {run.noAnswer}
      </p>
    {:else if run.incomplete}
      <p class="mb-2 text-body text-warn-text" data-testid="export-incomplete">
        {run.incomplete.warning}
      </p>
      {#if run.incomplete.exportName}
        <p class="break-all text-meta text-fg-2">
          <code>{run.incomplete.exportName}</code>
        </p>
      {/if}
    {:else if run.exportState?.status === 'running' || run.exportRunning}
      <p class="mb-3 text-meta text-fg-2">
        Running… polling every 5s. Safe to leave the page open.
      </p>
      {#if run.exportState?.progress != null}
        <div class="mb-2 h-2 w-full overflow-hidden rounded bg-surface-1">
          <div
            class="h-full bg-accent"
            style:width="{Math.round((run.exportState.progress ?? 0) * 100)}%"
          ></div>
        </div>
      {/if}
      <p class="text-meta text-fg-2">{run.exportState?.message ?? '…'}</p>
    {:else if run.exportState?.status === 'success'}
      <p class="mb-2 text-body text-success-text">Export complete.</p>
      {#if run.exportState.export_name}
        <p class="mb-3 break-all text-meta text-fg-2">
          <code>{run.exportState.export_name}</code>
        </p>
      {/if}
      {#if run.exportState.split_counts || run.exportState.image_count != null || run.exportState.object_count != null}
        <p class="mb-3 text-meta text-fg-2 tabular-nums">
          {formatCount(run.exportState.object_count)} objects in {formatCount(
            run.exportState.image_count,
          )} images
          {run.exportState.class_count != null
            ? `· ${run.exportState.class_count} classes`
            : ''}
          {#if run.exportState.split_counts}
            · images train {run.exportState.split_counts.train.toLocaleString()} · val {run.exportState.split_counts.val.toLocaleString()}
            · test {run.exportState.split_counts.test.toLocaleString()}
          {/if}
        </p>
      {/if}
      {#if run.exportState.images_dropped_not_fully_labeled}
        <p class="mb-3 text-meta text-warn-text">
          {formatCount(run.exportState.images_dropped_not_fully_labeled)} image(s) dropped —
          not fully labeled.
        </p>
      {/if}
      <div class="flex flex-wrap gap-2">
        <button
          type="button"
          class="btn"
          onclick={() => downloadUrl(getManifestUrl(), 'manifest.json')}
        >
          Download manifest.json
        </button>
      </div>
    {:else if run.exportState?.status === 'failed'}
      <p class="mb-2 text-body text-danger-text">Export failed.</p>
      <p class="text-meta text-danger-text">
        {run.exportState.error ?? 'unknown error'}
      </p>
    {:else}
      <p class="text-meta text-fg-2">No active export.</p>
    {/if}
    <div class="mt-4 flex justify-end">
      <button
        type="button"
        class="btn"
        onclick={run.closeExportModal}
        disabled={run.exportRunning}
      >
        Close
      </button>
    </div>
  </Modal>
{/if}
