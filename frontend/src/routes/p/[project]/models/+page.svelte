<script lang="ts">
  import CopyId from '$components/ui/CopyId.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { onMount, onDestroy } from 'svelte';
  import { getModelsStatus, unloadModel } from '$lib/api_models';
  import {
    showsProtectedChip,
    unloadButtonState,
    unloadConfirmMessage,
    unloadFailureMessage,
    unloadForceConfirmMessage,
    unloadRefusal,
    unloadRefusalConfirmMessage,
  } from '$lib/modelUnload';
  import Button from '$components/ui/Button.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import { isInstalled, modelStatusPill } from '$lib/modelStatus';
  import { resolve } from '$app/paths';
  import { projectHref, type ProjectSubPath } from '$lib/projectPaths';
  import { vlmAvailability } from '$lib/vlm/vlmAvailability.svelte';
  import type { StatusPill } from '$lib/modelStatus';
  import type { ModelInfo } from '$lib/types_models';
  import ModelAccuracyBadge from '$components/models/ModelAccuracyBadge.svelte';
  import ModelSharingInfo from '$components/models/ModelSharingInfo.svelte';
  import ShareModelDialog from '$components/models/ShareModelDialog.svelte';
  import { createModelSharing } from '$lib/models/modelSharingController.svelte';
  import { projectsStore } from '$stores/projects.svelte';

  const REFRESH_MS = 15_000;

  let models = $state<ModelInfo[]>([]);
  let loading = $state<boolean>(true);
  let error = $state<string | null>(null);
  let lastUpdated = $state<Date | null>(null);
  let timer: ReturnType<typeof setInterval> | null = null;
  let abortCtrl: AbortController | null = null;
  /** Model name currently mid-unload, or null. Gates the button so a
   *  double-click can't fire two DELETEs for the same model. */
  let unloadingName = $state<string | null>(null);

  const sharing = createModelSharing({ reload: refresh });
  /** The model whose sharing dialog is open, by name, so the dialog
   *  always reads the CURRENT served entry (fresh revision after a
   *  reload). */
  let sharingName = $state<string | null>(null);
  const sharingModel = $derived(
    sharingName ? (models.find((m) => m.name === sharingName) ?? null) : null,
  );

  // A model promoted elsewhere names its project by slug; the store's list is one page, so read
  // the ones it lacks.
  $effect(() => {
    for (const slug of new Set(models.map((m) => m.project).filter(Boolean)))
      void projectsStore.ensure(slug!);
  });

  function projectName(slug: string): string {
    return projectsStore.list.find((p) => p.slug === slug)?.display_name ?? slug;
  }

  async function refresh(): Promise<void> {
    abortCtrl?.abort();
    abortCtrl = new AbortController();
    try {
      const res = await getModelsStatus(abortCtrl.signal);
      models = res.models ?? [];
      lastUpdated = new Date();
      error = null;
    } catch (e) {
      if ((e as Error).name === 'AbortError') return;
      error = apiErrorText(e);
    } finally {
      loading = false;
    }
  }

  const pill = (m: ModelInfo): StatusPill => modelStatusPill(m);

  onMount(() => {
    void vlmAvailability.init();
    refresh();
    timer = setInterval(refresh, REFRESH_MS);
  });

  onDestroy(() => {
    abortCtrl?.abort();
    if (timer) clearInterval(timer);
  });

  function fmtCount(n: number | null): string {
    if (n === null || n === undefined) return '—';
    if (n < 1000) return n.toString();
    if (n < 1_000_000) return `${(n / 1000).toFixed(1)}k`;
    return `${(n / 1_000_000).toFixed(2)}M`;
  }

  function fmtMs(ms: number | null): string {
    if (ms === null || ms === undefined) return '—';
    if (ms < 1) return `${(ms * 1000).toFixed(0)}µs`;
    if (ms < 1000) return `${ms.toFixed(2)}ms`;
    return `${(ms / 1000).toFixed(2)}s`;
  }

  function relTime(d: Date | null): string {
    if (!d) return '';
    const sec = Math.floor((Date.now() - d.getTime()) / 1000);
    if (sec < 5) return 'just now';
    if (sec < 60) return `${sec}s ago`;
    return `${Math.floor(sec / 60)}m ago`;
  }

  /**
   * Unload + delete a model (follow-up gap 2,
   * audit remediation plan Appendix D item 3,
   * 2026-09-11). `unloadButtonState` decides what's shown at all — this
   * only handles the click. Force-required models (the active production
   * model / other core pipeline models) get a second, stronger confirmation on
   * top of the normal one before ever sending `force=true`; the server
   * is the real guard (region-protected models 403 unconditionally) but the double
   * confirm here matches CLAUDE.md's "bulk ops show a confirmation
   * dialog" pattern for a destructive single-model action.
   */
  async function handleUnload(m: ModelInfo): Promise<void> {
    const state = unloadButtonState(m);
    if (state === 'hidden') return;
    const forced = state === 'force-required';
    if (!window.confirm(unloadConfirmMessage(m))) return;
    if (forced && !window.confirm(unloadForceConfirmMessage(m))) return;

    unloadingName = m.name;
    try {
      let res;
      try {
        res = await unloadModel(m.name, forced);
      } catch (e) {
        // #75/#121: the ingest-detector guard (409 detector_in_use) and an
        // unreadable ingest policy (503 config_store_unavailable) are
        // refused without force; show the served reason and let the
        // operator confirm a force retry instead of a bare error toast.
        const refusal = forced ? null : unloadRefusal(e);
        if (!refusal || !window.confirm(unloadRefusalConfirmMessage(m, refusal))) {
          throw e;
        }
        res = await unloadModel(m.name, true);
      }
      toastStore.success(
        `Unloaded ${res.triton_name}` + (res.warning ? ` — ${res.warning}` : ''),
      );
      await refresh();
    } catch (e) {
      toastStore.error(unloadFailureMessage(e));
    } finally {
      unloadingName = null;
    }
  }
</script>

<PageShell>
  <PageHeader
    title="Models"
    description="The models that drive labeling. Each labeling-model (VLM) endpoint has its own row; a project's choice is made on Models and VLM in Settings. Models shared by other projects are listed with how their classes map onto this project's. This page refreshes every 15 seconds."
  >
    {#snippet actions()}
      <div
        class="flex items-center gap-3 text-meta text-fg-3"
        data-testid="models-status"
      >
        {#if lastUpdated}
          <span class="whitespace-nowrap">Updated {relTime(lastUpdated)}</span>
        {/if}
        <Button icon="refresh-cw" onclick={refresh} disabled={loading}>Refresh</Button>
      </div>
    {/snippet}
  </PageHeader>

  {#if error}
    <div
      class="mb-4 rounded border border-danger/40 bg-danger/10 px-3 py-2 text-body text-danger-text"
    >
      Failed to load models: {error}
    </div>
  {/if}

  {#if loading && models.length === 0}
    <p class="text-body text-fg-3">Loading…</p>
  {:else if models.length === 0}
    <p class="text-body text-fg-3">No models reported.</p>
  {:else}
    <ul class="grid grid-cols-1 gap-4 md:grid-cols-2">
      {#each models as m, i (`${i}:${m.name}`)}
        <li class="rounded-md border border-line bg-surface-1 p-4">
          <div class="mb-2 flex items-start justify-between gap-3">
            <div class="min-w-0">
              <div class="flex items-start gap-1">
                <h2
                  class="min-w-0 break-words text-title font-semibold text-white"
                  title={m.friendly_name}
                >
                  {m.friendly_name}
                </h2>
                <CopyId
                  what="Model id"
                  value="{m.name}{m.version ? ` (v${m.version})` : ''}"
                />
              </div>
            </div>
            <div class="flex shrink-0 flex-wrap items-center justify-end gap-1.5">
              <span
                class="shrink-0 whitespace-nowrap rounded-sm border px-1.5 py-0.5 text-caption font-medium {pill(
                  m,
                ).className}"
                title={pill(m).title}
                data-testid="model-status-pill"
              >
                {pill(m).label}
              </span>
              <span
                class="rounded border border-line-strong bg-surface-0 px-2 py-0.5 text-caption text-fg-2"
                title="What kind of service this is"
                data-testid="model-kind"
              >
                {m.kind_label}
              </span>
              {#if m.kind === 'vlm' && m.active}
                <!-- Served: this registered endpoint is the project's active one. -->
                <span
                  class="rounded border border-success-line bg-success-soft px-2 py-0.5 text-caption text-success-text"
                  data-testid="model-vlm-active"
                  title={m.active_in?.length
                    ? `Active in ${m.active_in.join(', ')}`
                    : 'Active'}
                >
                  active
                </span>
              {/if}
            </div>
          </div>

          <p class="mb-3 text-body text-fg-2">{m.role}</p>

          <dl
            class="grid grid-cols-2 gap-x-4 gap-y-2 border-t border-line pt-3 text-body"
          >
            <div>
              <dt class="text-meta text-fg-3">Type</dt>
              <dd class="flex items-center gap-1 text-fg-1">
                {m.model_type}
                {#if m.endpoint}<CopyId what="Endpoint address" value={m.endpoint} />{/if}
              </dd>
            </div>
            <div>
              <dt class="text-meta text-fg-3">Requests served</dt>
              <dd class="text-fg-1 tabular-nums">{fmtCount(m.inference_count)}</dd>
            </div>
            <div>
              <dt class="text-meta text-fg-3">Avg latency</dt>
              <dd class="text-fg-1 tabular-nums">{fmtMs(m.avg_latency_ms)}</dd>
            </div>
            {#if m.kind === 'vlm'}
              <div class="col-span-2">
                <dt class="text-meta text-fg-3">Model</dt>
                <dd
                  class="truncate text-meta text-fg-2"
                  title={m.model ?? ''}
                  data-testid="model-vlm-model"
                >
                  <code>{m.model ?? '—'}</code>
                </dd>
              </div>
            {/if}
            {#if m.kind === 'triton'}
              <div>
                <dt class="text-meta text-fg-3">Batches run</dt>
                <dd class="text-fg-1 tabular-nums">{fmtCount(m.exec_count)}</dd>
              </div>
              <div>
                <dt class="text-meta text-fg-3">Failures</dt>
                <dd
                  class="{m.inference_failed && m.inference_failed > 0
                    ? 'text-danger-text'
                    : 'text-fg-1'} tabular-nums"
                >
                  {fmtCount(m.inference_failed)}
                </dd>
              </div>
            {/if}
          </dl>

          {#if m.last_error}
            <p
              class="mt-3 truncate rounded border border-danger/30 bg-danger/10 px-2 py-1 text-caption text-danger-text"
              title={m.last_error}
            >
              {m.last_error}
            </p>
          {/if}

          <ModelAccuracyBadge model={m} />

          {#if m.next_step}
            <p class="mt-3 text-meta text-fg-2" data-testid="model-next-step">
              {m.next_step}
              {#if m.next_step_path}
                <a
                  class="inline-flex min-h-6 items-center text-accent-text hover:underline touch:min-h-11"
                  href={resolve(projectHref(m.next_step_path as ProjectSubPath))}
                  data-testid="model-next-step-link"
                >
                  Open Models and VLM
                </a>
              {/if}
            </p>
          {/if}

          {#if m.job_id}
            <p class="mt-3 truncate text-caption text-fg-3" title={m.job_id}>
              promoted from job <code>{m.job_id}</code>
            </p>
          {/if}

          {#if m.kind === 'vlm' && vlmAvailability.available === true}
            <p class="mt-3 text-meta">
              <a
                class="inline-flex min-h-6 items-center text-accent-text hover:underline touch:min-h-11"
                href={resolve(projectHref('/settings/models'))}
                data-testid="model-vlm-manage"
              >
                Manage in Models and VLM settings
              </a>
            </p>
          {/if}

          <ModelSharingInfo
            model={m}
            {projectName}
            {sharing}
            onshare={(target) => (sharingName = target.name)}
          />

          {#if unloadButtonState(m) !== 'hidden'}
            <div class="mt-3 flex justify-end border-t border-line pt-3">
              <button
                type="button"
                class="rounded border px-2 py-1 text-meta transition touch:min-h-11 touch:min-w-11 {unloadButtonState(
                  m,
                ) === 'force-required'
                  ? 'border-danger-line bg-danger-soft text-danger-text hover:bg-danger-soft'
                  : 'border-line-strong bg-surface-0 text-fg-2 hover:border-danger hover:text-danger-text'}"
                onclick={() => handleUnload(m)}
                disabled={unloadingName === m.name}
                title={unloadButtonState(m) === 'force-required'
                  ? 'Currently serving live traffic — requires a second confirmation'
                  : 'Unload from Triton and delete its model repo directory'}
              >
                {unloadingName === m.name
                  ? 'Unloading…'
                  : unloadButtonState(m) === 'force-required'
                    ? 'Force unload'
                    : 'Unload'}
              </button>
            </div>
          {:else if showsProtectedChip(m) && isInstalled(m)}
            <!-- 2026-09-25 follow-up to #36 item 5: is_region_protected now
                 also covers the ingest primary/secondary and OCR det/rec
                 models, not just the region detector — every one of them
                 hard-blocks DELETE server-side (403, no force flow), so no
                 button at all, just this explanatory chip. -->
            <div class="mt-3 flex justify-end border-t border-line pt-3">
              <span
                class="rounded border border-line-strong bg-surface-0 px-2 py-1 text-caption text-fg-3"
                title="This model is used by the pipeline and cannot be removed."
              >
                protected: in use by the pipeline
              </span>
            </div>
          {/if}
        </li>
      {/each}
    </ul>
  {/if}
</PageShell>

<ShareModelDialog model={sharingModel} {sharing} onclose={() => (sharingName = null)} />
