<script lang="ts">
  /**
   * "Download all": starts the link's zip and follows it. The state, its word, the progress and
   * the sentence are the server's (`ShareZip`); the file is a served address. A refusal (a zip
   * already running, the day's limit, too big) is the server's sentence.
   */
  import { onDestroy } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { ShareZip } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { apiErrorText } from '$lib/api_errors';
  import { getLinkZip, startLinkZip } from '$lib/api_sharing';
  import { formatBytes } from '$lib/format/bytes';
  import { formatInstant } from '$lib/format/date';
  import { pollWhile } from '$lib/jobs/followJob';
  import { JOB_ACTIVE_STATUSES } from '$lib/types_jobs';

  interface Props {
    linkId: string;
  }
  let { linkId }: Props = $props();

  let starting = $state(false);
  let zip = $state.raw<ShareZip | null>(null);
  let failed = $state<string | null>(null);
  let controller: AbortController | null = null;

  const running = $derived(
    starting ||
      (zip !== null && (JOB_ACTIVE_STATUSES as readonly string[]).includes(zip.state)),
  );

  async function start(): Promise<void> {
    controller?.abort();
    controller = new AbortController();
    const signal = controller.signal;
    starting = true;
    failed = null;
    zip = null;
    try {
      const job = await startLinkZip(linkId);
      starting = false;
      await pollWhile(
        (s) => getLinkZip(linkId, job.id, s),
        (z) => (JOB_ACTIVE_STATUSES as readonly string[]).includes(z.state),
        { signal, onUpdate: (z) => (zip = z) },
      );
    } catch (e) {
      if (!signal.aborted) failed = apiErrorText(e);
    } finally {
      starting = false;
    }
  }

  onDestroy(() => controller?.abort());
</script>

<div class="flex flex-col gap-2" data-testid="zip-button">
  <div>
    <Button
      icon="download"
      loading={running}
      onclick={() => void start()}
      data-testid="zip-start"
    >
      Download all
    </Button>
  </div>
  <div aria-live="polite" data-testid="zip-status-region">
    {#if failed}
      <p class="text-body text-danger-text" role="alert" data-testid="zip-failed">
        {failed}
      </p>
    {:else if zip}
      <div
        class="rounded-card border border-line bg-surface-1 p-3"
        data-testid="zip-status"
      >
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
        {#if zip.file_url}
          <p class="mt-1 text-meta tabular-nums text-fg-2">
            {formatBytes(zip.size_bytes)}{zip.expires_at
              ? `, kept until ${formatInstant(zip.expires_at)}`
              : ''}
          </p>
          <!-- eslint-disable svelte/no-navigation-without-resolve -- the file is served by the API, not a SvelteKit route -->
          <a
            class="btn btn-primary mt-3"
            href={resolveApiUrl(zip.file_url)}
            download
            data-testid="zip-download"
          >
            <Icon name="download" size={16} />
            Download the zip
          </a>
          <!-- eslint-enable svelte/no-navigation-without-resolve -->
        {/if}
      </div>
    {/if}
  </div>
</div>
