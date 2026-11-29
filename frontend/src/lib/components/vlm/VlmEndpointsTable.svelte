<script lang="ts">
  /**
   * The registry's endpoints, as served (`GET /vlm/endpoints`), in served
   * order: name (link to the editor), source / status / locality through
   * the served labels, model, URL, catalog id, key reference (and whether
   * the host has it; never a key), a red chip with the served warning for
   * an endpoint that sends crops outside the deployment, last test,
   * revision, the projects running it (this one marked), and the row
   * actions. Delete is offered for stored rows only; an env row is
   * read-only. The registry is shared by every project; activation is per
   * project.
   */
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import Disclosure from '$components/ui/Disclosure.svelte';
  import { resolve } from '$app/paths';
  import { formatInstant } from '$lib/format/date';
  import { projectHref } from '$lib/projectPaths';
  import type {
    VlmEndpointList,
    VlmEndpointSummary,
    VlmProbeResult,
  } from '$lib/types_vlm';
  import VlmProbePanel from './VlmProbePanel.svelte';

  interface Props {
    list: VlmEndpointList;
    /** This project's slug, marked in `active_in`. */
    currentSlug: string | null;
    probes: Record<string, VlmProbeResult>;
    probeErrors: Record<string, string>;
    /** The endpoint a probe is running for. */
    probing: string | null;
    busy: boolean;
    onactivate: (row: VlmEndpointSummary) => void;
    onprobe: (row: VlmEndpointSummary) => void;
    onclone: (row: VlmEndpointSummary) => void;
    ondelete: (row: VlmEndpointSummary) => void;
  }

  let {
    list,
    currentSlug,
    probes,
    probeErrors,
    probing,
    busy,
    onactivate,
    onprobe,
    onclone,
    ondelete,
  }: Props = $props();

  const label = (map: Record<string, string>, id: string | null): string =>
    id == null ? '—' : (map[id] ?? id);

  const columns: Column<VlmEndpointSummary>[] = [
    { id: 'name', label: 'Name', value: (e) => e.display_name },
    { id: 'status', label: 'Status', value: (e) => label(list.labels.status, e.status) },
    {
      id: 'where',
      label: 'Where',
      value: (e) => label(list.labels.locality, e.locality),
    },
    { id: 'model', label: 'Model', value: (e) => e.model_label, full: (e) => e.model },
    { id: 'connection', label: 'Connection' },
    {
      id: 'tested',
      label: 'Last test',
      value: (e) => e.last_probe_at ?? '',
      full: (e) => e.last_probe_at ?? '',
    },
    { id: 'used', label: 'Used by' },
    { id: 'actions', label: 'Actions', acts: true },
  ];

  const probed = $derived(
    list.endpoints.filter((e) => probes[e.name] || probeErrors[e.name]),
  );
</script>

<div class="flex flex-col gap-2" data-testid="vlm-endpoints">
  <p class="text-meta text-fg-2">
    The registry is shared by every project; activation is per project.
  </p>
  <div data-testid="vlm-endpoints-table">
    <DataTable
      {columns}
      rows={list.endpoints}
      rowKey={(e) => e.name}
      label="VLM endpoints"
      maxHeightClass="max-h-none"
    >
      {#snippet cell(e, col)}
        {#if col.id === 'name'}
          <a
            class="inline-flex min-h-6 touch:min-h-11 items-center text-accent-text hover:underline"
            data-testid="vlm-endpoint-row"
            data-name={e.name}
            href={resolve(
              projectHref(`/settings/models/vlm/${encodeURIComponent(e.name)}`),
            )}
          >
            {e.display_name}
          </a>
          <span class="block text-meta text-fg-3">
            {label(list.labels.source, e.source)}{e.revision != null
              ? ` · revision ${e.revision}`
              : ''}
          </span>
          {#if e.read_only}
            <span
              class="rounded border border-line-strong px-1 text-caption text-fg-2"
              data-testid="vlm-read-only"
            >
              read-only
            </span>
          {/if}
        {:else if col.id === 'status'}
          <span class="text-meta" data-testid="vlm-endpoint-status">
            {label(list.labels.status, e.status)}
          </span>
        {:else if col.id === 'where'}
          <span class="text-meta">{label(list.labels.locality, e.locality)}</span>
          {#if e.sends_images_externally}
            <span
              class="mt-1 block max-w-64 whitespace-normal rounded border border-danger/40 bg-danger/10 px-1.5 py-0.5 text-caption text-danger-text"
              data-testid="vlm-external-warning"
            >
              {e.warning ?? 'Sends crops outside this deployment.'}
            </span>
          {/if}
        {:else if col.id === 'model'}
          <span class="text-meta" title={e.model}>{e.model_label}</span>
        {:else if col.id === 'connection'}
          <code class="block max-w-64 break-all text-meta text-fg-2">{e.base_url}</code>
          {#if e.api_key_ref}
            <span class="block text-meta text-fg-3" data-testid="vlm-key-ref">
              Key: {e.api_key_label}
              {e.api_key_present ? '' : '(not found on the server)'}
            </span>
          {/if}
        {:else if col.id === 'tested'}
          <span class="text-meta text-fg-2" title={e.last_probe_at ?? ''}>
            {formatInstant(e.last_probe_at)}
          </span>
        {:else if col.id === 'used'}
          <span class="text-meta" data-testid="vlm-active-in">
            {#each e.active_in ?? [] as slug (slug)}
              <span
                class="mr-1 inline-block rounded border px-1 {slug === currentSlug
                  ? 'border-success/40 bg-success/10 text-success-text'
                  : 'border-line-strong text-fg-2'}"
              >
                {slug}{slug === currentSlug ? ' (this project)' : ''}
              </span>
            {:else}
              <span class="text-fg-3">none</span>
            {/each}
          </span>
        {:else if col.id === 'actions'}
          <div class="flex flex-nowrap justify-end gap-1">
            <button
              type="button"
              class="btn btn-sm whitespace-nowrap"
              disabled={busy}
              data-testid="vlm-activate"
              aria-label="Activate here: {e.display_name}"
              onclick={() => onactivate(e)}
            >
              Activate here
            </button>
            <button
              type="button"
              class="btn btn-sm whitespace-nowrap"
              disabled={busy || probing != null}
              data-testid="vlm-probe-btn"
              aria-label="{probing === e.name
                ? 'Testing…'
                : 'Test connection'}: {e.display_name}"
              onclick={() => onprobe(e)}
            >
              {probing === e.name ? 'Testing…' : 'Test connection'}
            </button>
            <button
              type="button"
              class="btn btn-sm"
              disabled={busy}
              data-testid="vlm-clone"
              aria-label="Clone {e.display_name}"
              onclick={() => onclone(e)}
            >
              Clone
            </button>
            {#if e.source === 'stored'}
              <button
                type="button"
                class="btn btn-sm"
                disabled={busy}
                data-testid="vlm-delete"
                aria-label="Delete {e.display_name}"
                onclick={() => ondelete(e)}
              >
                Delete
              </button>
            {/if}
          </div>
        {/if}
      {/snippet}
    </DataTable>
  </div>
  {#each probed as e (e.name)}
    <div data-testid="vlm-probe-row" data-name={e.name}>
      <Disclosure
        open
        class="rounded border border-line p-2"
        summaryClass="text-meta text-fg-2"
      >
        {#snippet summary()}Connection test for {e.display_name}{/snippet}
        {#if probeErrors[e.name]}
          <p class="mt-1 text-meta text-danger-text" data-testid="vlm-probe-error">
            {probeErrors[e.name]}
          </p>
        {:else if probes[e.name]}
          <div class="mt-1"><VlmProbePanel probe={probes[e.name]!} /></div>
        {/if}
      </Disclosure>
    </div>
  {/each}
</div>
