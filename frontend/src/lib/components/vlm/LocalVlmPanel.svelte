<script lang="ts">
  /**
   * The local-model catalog (`GET /vlm/catalog`) and what the server is
   * serving (`local`). When no local model is configured, only the served
   * `reason` shows. Otherwise: a table of the served entries, a Switch
   * button on every entry that is not being served (confirm; a served
   * `vlm_catalog_does_not_fit` refusal offers "Select anyway", which
   * resends with `force`), and, while a restart is required, a banner
   * with the served reason, the copyable command and "Cancel the request".
   *
   * Nothing here says the model switched: a Switch only records the wish,
   * and an entry reads "serving" when the server says so.
   */
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import type { VlmCatalogEntry, VlmCatalogResponse } from '$lib/types_vlm';
  import { externalHref } from '$lib/mlflowLink';

  interface Props {
    catalog: VlmCatalogResponse;
    busy: boolean;
    /** The last refused select/cancel, as served, and its code. */
    error: string | null;
    errorCode: string | null;
    onselect: (catalogId: string, force: boolean) => Promise<boolean>;
    onclear: () => Promise<boolean>;
  }

  let { catalog, busy, error, errorCode, onselect, onclear }: Props = $props();

  const local = $derived(catalog.local);
  let switching = $state<VlmCatalogEntry | null>(null);
  let force = $state(false);
  let cancelling = $state(false);
  let copied = $state(false);

  const yn = (v: boolean | null): string => (v == null ? '—' : v ? 'Yes' : 'No');
  const num = (v: number | null): string => (v == null ? '—' : String(v));

  const columns: Column<VlmCatalogEntry>[] = [
    { id: 'model', label: 'Model', value: (e) => e.choice.label },
    { id: 'repo', label: 'Source', value: (e) => e.hf_repo, full: (e) => e.hf_repo },
    { id: 'license', label: 'Licence', value: (e) => e.license },
    { id: 'size', label: 'Size', value: (e) => e.params_b ?? 0, numeric: true },
    { id: 'memory', label: 'Memory (GB)', value: (e) => e.vram_gb, numeric: true },
    { id: 'disk', label: 'Disk (GB)', value: (e) => e.disk_gb ?? 0, numeric: true },
    {
      id: 'context',
      label: 'Longest context',
      value: (e) => e.context_max,
      numeric: true,
    },
    {
      id: 'running',
      label: 'Context used',
      value: (e) => e.max_model_len,
      numeric: true,
    },
    { id: 'images', label: 'Max images', value: (e) => e.max_images, numeric: true },
    { id: 'status', label: 'Status' },
    { id: 'fits', label: 'Fits this GPU' },
    { id: 'multi', label: 'Several boxes' },
    { id: 'text', label: 'Reads text' },
    { id: 'actions', label: 'Actions', acts: true },
  ];

  function openSwitch(e: VlmCatalogEntry): void {
    force = false;
    switching = e;
  }

  async function confirmSwitch(): Promise<void> {
    const e = switching;
    if (!e) return;
    if (await onselect(e.id, force)) switching = null;
  }

  async function confirmCancel(): Promise<void> {
    if (await onclear()) cancelling = false;
  }

  async function copyCommand(command: string): Promise<void> {
    try {
      await navigator.clipboard.writeText(command);
      copied = true;
      setTimeout(() => (copied = false), 2000);
    } catch {
      copied = false;
    }
  }
</script>

<div class="flex flex-col gap-3" data-testid="local-vlm">
  {#if !local.configured}
    <p class="text-body text-fg-2" data-testid="local-vlm-reason">{local.reason}</p>
  {:else}
    <p class="text-meta text-fg-2" data-testid="local-vlm-served">
      Serving:
      <code class="text-fg-1">{local.served?.model ?? '—'}</code>
      {#if local.served?.catalog_id}
        (catalog <code>{local.served.catalog_id}</code>)
      {/if}
      {#if local.gpu_total_gb != null}
        · GPU memory {local.gpu_total_gb} GB
      {/if}
    </p>

    {#if local.restart_required}
      <div
        class="flex flex-col gap-2 rounded border border-warn/40 bg-warn/10 p-3 text-body text-warn-text"
        data-testid="local-vlm-restart"
      >
        <p>{local.reason}</p>
        {#if local.desired}
          <p class="text-meta">
            Requested: <code>{local.desired.catalog_id}</code>
          </p>
          <div class="flex flex-wrap items-center gap-2">
            <code
              class="break-all rounded bg-surface-0 px-2 py-1 text-meta text-fg-1"
              data-testid="local-vlm-command"
            >
              {local.desired.command}
            </code>
            <button
              type="button"
              class="btn btn-sm"
              data-testid="local-vlm-copy"
              onclick={() => void copyCommand(local.desired!.command)}
            >
              {copied ? 'Copied' : 'Copy'}
            </button>
          </div>
        {/if}
        <div>
          <button
            type="button"
            class="btn btn-sm"
            disabled={busy}
            data-testid="local-vlm-cancel"
            onclick={() => (cancelling = true)}
          >
            Cancel the request
          </button>
        </div>
      </div>
    {/if}

    {#if error && !switching && !cancelling}
      <p class="text-body text-danger-text" data-testid="local-vlm-error">{error}</p>
    {/if}

    <div data-testid="local-vlm-table">
      <DataTable
        {columns}
        rows={catalog.entries}
        rowKey={(e) => e.id}
        label="Local models"
        maxHeightClass="max-h-none"
      >
        {#snippet cell(e, col)}
          {#if col.id === 'model'}
            <span data-testid="local-vlm-row" data-id={e.id}>
              <span class="text-fg-1">{e.choice.label}</span>
              {#if e.serving}<span
                  class="ml-1 rounded border border-success/40 bg-success/10 px-1 text-caption text-success-text"
                  data-testid="local-vlm-serving"
                >
                  serving
                </span>{/if}
              {#if e.desired}<span
                  class="ml-1 rounded border border-warn/40 bg-warn/10 px-1 text-caption text-warn-text"
                  data-testid="local-vlm-desired"
                >
                  requested
                </span>{/if}
            </span>
          {:else if col.id === 'repo'}
            <code class="text-meta" title={e.hf_repo}>{e.hf_repo}</code>
          {:else if col.id === 'license'}
            <span class="text-meta">
              {#if externalHref(e.license_url)}
                <!-- eslint-disable svelte/no-navigation-without-resolve -- external license page, not a SvelteKit route -->
                <a
                  class="inline-flex min-h-6 touch:min-h-11 items-center text-accent-text hover:underline"
                  href={externalHref(e.license_url)}
                  target="_blank"
                  rel="noreferrer noopener"
                >
                  {e.license}
                </a>
                <!-- eslint-enable svelte/no-navigation-without-resolve -->
              {:else}
                {e.license}
              {/if}{#if e.gated}<span class="ml-1 text-warn-text">gated</span>{/if}
            </span>
          {:else if col.id === 'size'}
            <span class="text-meta">
              {e.params_b == null ? '—' : `${e.params_b}B`}{e.quantization
                ? ` ${e.quantization}`
                : ''}
            </span>
          {:else if col.id === 'memory'}
            <span class="text-meta">{e.vram_gb}</span>
          {:else if col.id === 'disk'}
            <span class="text-meta">{num(e.disk_gb)}</span>
          {:else if col.id === 'context'}
            <span class="text-meta">{e.context_max}</span>
          {:else if col.id === 'running'}
            <span class="text-meta">{e.max_model_len}</span>
          {:else if col.id === 'images'}
            <span class="text-meta">{e.max_images}</span>
          {:else if col.id === 'status'}
            <span class="text-meta">{catalog.labels.status[e.status] ?? e.status}</span>
          {:else if col.id === 'fits'}
            <span class="text-meta">{yn(e.fits)}</span>
          {:else if col.id === 'multi'}
            <span class="text-meta">{yn(e.multi_box_verified)}</span>
          {:else if col.id === 'text'}
            <span class="text-meta">{yn(e.text_reading_verified)}</span>
          {:else if col.id === 'actions'}
            {#if !e.serving}
              <button
                type="button"
                class="btn btn-sm"
                disabled={busy}
                data-testid="local-vlm-switch"
                aria-label="Switch to {e.choice.label}"
                onclick={() => openSwitch(e)}
              >
                Switch
              </button>
            {/if}
          {/if}
        {/snippet}
      </DataTable>
    </div>
  {/if}
</div>

{#if switching}
  <ConfirmDialog
    title="Switch the local model to {switching.choice.label}"
    confirmLabel={force ? 'Select anyway' : 'Switch'}
    danger={force}
    {busy}
    onconfirm={() => void confirmSwitch()}
    oncancel={() => (switching = null)}
  >
    <p class="text-meta text-fg-2">
      This records a request. The server keeps serving the current model until it is
      restarted.
    </p>
    {#if error}<p class="text-danger-text" data-testid="local-vlm-switch-error">
        {error}
      </p>{/if}
    {#if errorCode === 'vlm_catalog_does_not_fit'}
      <label class="flex items-center gap-2 text-meta text-warn-text">
        <input type="checkbox" bind:checked={force} data-testid="local-vlm-force" />
        Select anyway (the server says this does not fit the GPU)
      </label>
    {/if}
  </ConfirmDialog>
{/if}

{#if cancelling}
  <ConfirmDialog
    title="Cancel the local-model request"
    confirmLabel="Cancel the request"
    danger
    {busy}
    onconfirm={() => void confirmCancel()}
    oncancel={() => (cancelling = false)}
  >
    <p class="text-meta text-fg-2">
      The server keeps serving its current model; the pending request is dropped.
    </p>
    {#if error}<p class="text-danger-text" data-testid="local-vlm-cancel-error">
        {error}
      </p>{/if}
  </ConfirmDialog>
{/if}
