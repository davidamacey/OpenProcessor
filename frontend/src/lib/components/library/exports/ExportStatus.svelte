<script lang="ts">
  /**
   * One zip as the server reports it: its state, how far the writing has got, the served
   * sentence, and once it is written its size, when it expires and the download link. The read
   * repeats while the zip is being made and stops when it is not. A zip the server no longer
   * holds is reported to `ongone`.
   */
  import { onMount } from 'svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { ZipExport } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { ApiError, apiErrorText } from '$lib/api_errors';
  import { getZipExport } from '$lib/api_libraryTidy';
  import { formatInstant } from '$lib/format/date';
  import { pollWhile } from '$lib/jobs/followJob';
  import { JOB_ACTIVE_STATUSES } from '$lib/types_jobs';

  interface Props {
    exportId: string;
    ongone?: () => void;
  }
  let { exportId, ongone }: Props = $props();

  let zip = $state.raw<ZipExport | null>(null);
  let failed = $state<string | null>(null);

  onMount(() => {
    const ctrl = new AbortController();
    pollWhile(
      (signal) => getZipExport(exportId, signal),
      (z) => (JOB_ACTIVE_STATUSES as readonly string[]).includes(z.state),
      {
        signal: ctrl.signal,
        onUpdate: (z) => (zip = z),
      },
    ).catch((e) => {
      if (ctrl.signal.aborted) return;
      if (ongone && e instanceof ApiError && e.status === 404) ongone();
      else failed = apiErrorText(e);
    });
    return () => ctrl.abort();
  });
</script>

<div
  class="rounded-card border border-line bg-surface-1 p-3"
  aria-live="polite"
  data-testid="zip-status"
>
  {#if failed}
    <p class="text-body text-danger-text" role="alert">{failed}</p>
  {:else if !zip}
    <p class="text-body text-fg-2">Starting the zip</p>
  {:else}
    <p class="text-body font-medium text-fg-1">{zip.state_label}</p>
    <p class="text-meta text-fg-2">{zip.sentence}</p>
    {#if zip.file_url === null && zip.n_photos > 0}
      <progress
        class="mt-2 block h-2 w-full"
        max={zip.n_photos}
        value={zip.progress_photos}
        aria-label="Photos written to the zip"
      ></progress>
    {/if}
    {#if zip.expires_at}
      <p class="mt-1 text-meta tabular-nums text-fg-2">
        Kept until {formatInstant(zip.expires_at)}
      </p>
    {/if}
    {#if zip.file_url}
      <!-- eslint-disable svelte/no-navigation-without-resolve -- the file is served by the API, not a SvelteKit route -->
      <a
        class="btn btn-primary mt-3 touch:min-h-11"
        href={resolveApiUrl(zip.file_url)}
        download
        data-testid="zip-download"
      >
        <Icon name="download" size={16} />
        Download the zip
      </a>
      <!-- eslint-enable svelte/no-navigation-without-resolve -->
    {/if}
  {/if}
</div>
