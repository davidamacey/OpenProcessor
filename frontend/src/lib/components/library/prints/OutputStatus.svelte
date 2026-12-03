<script lang="ts">
  /**
   * One export as the server reports it: running with its progress, done with the file's size and
   * pages and the download link, or failed with the served sentences. A file made from an earlier
   * layout (the output's `layout_revision` behind the document's) is marked out of date and has no
   * link: the server refuses to serve it.
   */
  import Icon from '$components/ui/Icon.svelte';
  import { resolveApiUrl } from '$lib/api';
  import { formatBytes } from '$lib/format/bytes';
  import { plural } from '$lib/format/plural';
  import type { StampedOutput } from './printExport.svelte';
  import { OUTPUT_MARKS } from './printWords';

  interface Props {
    output: StampedOutput;
    /** The document's revision on screen. */
    revision: number;
  }
  let { output, revision }: Props = $props();

  const mark = $derived(OUTPUT_MARKS[output.status]);
  const stale = $derived(
    output.status === 'done' &&
      output.layout_revision !== undefined &&
      output.layout_revision < revision,
  );
</script>

<div
  class="rounded-card border border-line bg-surface-1 p-3"
  aria-live="polite"
  data-testid="export-status"
>
  <p class="text-body font-medium text-fg-1">{mark?.text ?? output.status}</p>
  {#if output.status === 'queued' || output.status === 'running'}
    <progress
      class="mt-2 block h-2 w-full"
      max="1"
      value={output.progress}
      aria-label="How much of the file is written"
      data-testid="export-progress"
    ></progress>
  {:else if output.status === 'failed'}
    {#each output.warnings as warning (warning.code + (warning.page_id ?? '') + (warning.slot_id ?? ''))}
      <p class="text-meta text-fg-2">{warning.sentence}</p>
    {/each}
  {:else if output.status === 'done'}
    <p class="text-meta tabular-nums text-fg-2">
      {formatBytes(output.size_bytes)}{output.page_count === null
        ? ''
        : `, ${plural(output.page_count, 'page')}`}
    </p>
    {#each output.warnings as warning (warning.code + (warning.page_id ?? '') + (warning.slot_id ?? ''))}
      <p class="text-meta text-fg-2">{warning.sentence}</p>
    {/each}
    {#if output.warnings_note}
      <p class="text-meta text-fg-2" data-testid="export-warnings-note">
        {output.warnings_note}
      </p>
    {/if}
    {#if stale}
      <p class="mt-2 text-body text-warn-text" data-testid="export-stale">
        This file was made before your last change. Export again to get the latest pages.
      </p>
    {:else if output.file_url}
      <!-- eslint-disable svelte/no-navigation-without-resolve -- the file is served by the API, not a SvelteKit route -->
      <a
        class="btn btn-primary mt-3 touch:min-h-11"
        href={resolveApiUrl(output.file_url)}
        download
        data-testid="export-download"
      >
        <Icon name="download" size={16} />
        Download the file
      </a>
      <!-- eslint-enable svelte/no-navigation-without-resolve -->
    {/if}
  {/if}
</div>
