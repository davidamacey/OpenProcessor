<!--
  /settings: which crops the automated VLM labels, and its daily budget
  (`GET/PUT /vlm/policy`, #119). The scope is the contract enum; a scope
  shows only the knobs it reads. The panel decides nothing: the server
  validates and a refusal is shown as served.
-->
<script lang="ts">
  import Button from '$components/ui/Button.svelte';
  import { onMount } from 'svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import { VlmPolicyEditor } from '$lib/labelConfirmation/vlmPolicyController.svelte';
  import {
    knobsFor,
    REGION_VERIFY_COPY,
    VLM_POLICY_EFFECT,
    VLM_SCOPE_COPY,
  } from '$lib/labelConfirmation/vlmScopeCopy';
  import {
    REGION_VERIFY_MODES,
    VLM_SCOPES,
    type RegionVerifyMode,
    type VlmScope,
  } from '$lib/types_labelConfirmation';

  interface Props {
    editor?: VlmPolicyEditor;
  }
  let { editor = new VlmPolicyEditor() }: Props = $props();

  onMount(() => {
    const ctl = new AbortController();
    void editor.load(ctl.signal);
    return () => ctl.abort();
  });

  const scope = $derived<VlmScope>(editor.draft.scope ?? 'off');
  const knobs = $derived(knobsFor(scope));

  function pick(next: VlmScope): void {
    editor.draft.scope = next;
    editor.touched();
  }

  const regionVerify = $derived<RegionVerifyMode>(editor.draft.region_verify ?? 'vlm');

  function pickRegionVerify(next: RegionVerifyMode): void {
    editor.draft.region_verify = next;
    editor.touched();
  }

  function setNumber(key: 'conf_max' | 'sample_frac', e: Event): void {
    const v = (e.currentTarget as HTMLInputElement).valueAsNumber;
    if (Number.isNaN(v)) delete editor.draft[key];
    else editor.draft[key] = v;
    editor.touched();
  }

  function setInt(key: 'per_cluster' | 'max_crops_per_day', e: Event): void {
    const v = (e.currentTarget as HTMLInputElement).valueAsNumber;
    if (Number.isNaN(v)) delete editor.draft[key];
    else editor.draft[key] = v;
    editor.touched();
  }
</script>

<section class="surface flex flex-col gap-4 p-5" data-testid="vlm-scope-panel">
  <div class="flex flex-col gap-1">
    <h2 class="text-title font-semibold">VLM scope</h2>
    <p class="text-meta text-fg-2">
      Which crops the always-on VLM worker labels in the background, and how many a day.
      An Auto-label run you start labels the whole project unless you scope it.
    </p>
  </div>

  {#if editor.loading}
    <p class="text-body text-fg-3">Loading…</p>
  {:else if editor.loadError}
    <div data-testid="vlm-scope-load-error">
      <ErrorState
        title="VLM scope unavailable"
        message={editor.loadError}
        error={editor.loadFailure}
        onretry={() => void editor.load()}
      />
    </div>
  {:else}
    <fieldset class="flex flex-col gap-2">
      <legend class="sr-only">VLM scope</legend>
      {#each VLM_SCOPES as s (s)}
        <label
          class="flex cursor-pointer items-start gap-2 rounded border px-3 py-2 text-body {scope ===
          s
            ? 'border-accent/60 bg-accent/10'
            : 'border-line hover:border-line-strong'}"
        >
          <input
            type="radio"
            name="vlm-scope"
            class="mt-1"
            value={s}
            checked={scope === s}
            onchange={() => pick(s)}
            data-testid="vlm-scope-{s}"
          />
          <span class="flex min-w-0 flex-col gap-0.5">
            <span class="font-medium text-fg-1">{VLM_SCOPE_COPY[s].label}</span>
            <span class="text-meta text-fg-2">{VLM_SCOPE_COPY[s].blurb}</span>
          </span>
        </label>
      {/each}
    </fieldset>

    {#if knobs.length > 0}
      <div class="grid grid-cols-1 gap-3 sm:grid-cols-2" data-testid="vlm-scope-knobs">
        {#if knobs.includes('conf_max')}
          <label class="flex flex-col gap-1 text-meta text-fg-2">
            Detector confidence limit
            <input
              class="input"
              type="number"
              min="0"
              max="1"
              step="0.05"
              value={editor.draft.conf_max ?? ''}
              oninput={(e) => setNumber('conf_max', e)}
              data-testid="vlm-knob-conf_max"
            />
            <span class="text-fg-3">
              Crops the detector is at least this sure of are skipped.
            </span>
          </label>
        {/if}
        {#if knobs.includes('per_cluster')}
          <label class="flex flex-col gap-1 text-meta text-fg-2">
            Representatives per cluster
            <input
              class="input"
              type="number"
              min="1"
              max="100"
              step="1"
              value={editor.draft.per_cluster ?? ''}
              oninput={(e) => setInt('per_cluster', e)}
              data-testid="vlm-knob-per_cluster"
            />
          </label>
        {/if}
        {#if knobs.includes('sample_frac')}
          <label class="flex flex-col gap-1 text-meta text-fg-2">
            Random sample fraction
            <input
              class="input"
              type="number"
              min="0.01"
              max="1"
              step="0.05"
              value={editor.draft.sample_frac ?? ''}
              oninput={(e) => setNumber('sample_frac', e)}
              data-testid="vlm-knob-sample_frac"
            />
            <span class="text-fg-3">1 keeps every crop the scope selects.</span>
          </label>
        {/if}
        {#if knobs.includes('max_crops_per_day')}
          <label class="flex flex-col gap-1 text-meta text-fg-2">
            Crops per day
            <input
              class="input"
              type="number"
              min="0"
              step="100"
              value={editor.draft.max_crops_per_day ?? ''}
              oninput={(e) => setInt('max_crops_per_day', e)}
              data-testid="vlm-knob-max_crops_per_day"
            />
            <span class="text-fg-3">0 means no limit.</span>
          </label>
        {/if}
      </div>
    {/if}

    <fieldset class="flex flex-col gap-2" data-testid="region-verify">
      <legend class="mb-1 text-body font-medium text-fg-1">Region verification</legend>
      {#each REGION_VERIFY_MODES as m (m)}
        <label
          class="flex cursor-pointer items-start gap-2 rounded border px-3 py-2 text-body {regionVerify ===
          m
            ? 'border-accent/60 bg-accent/10'
            : 'border-line hover:border-line-strong'}"
        >
          <input
            type="radio"
            name="region-verify"
            class="mt-1"
            value={m}
            checked={regionVerify === m}
            onchange={() => pickRegionVerify(m)}
            data-testid="region-verify-{m}"
          />
          <span class="flex min-w-0 flex-col gap-0.5">
            <span class="font-medium text-fg-1">{REGION_VERIFY_COPY[m].label}</span>
            <span class="text-meta text-fg-2">{REGION_VERIFY_COPY[m].blurb}</span>
          </span>
        </label>
      {/each}
    </fieldset>

    <p class="text-meta text-fg-3">{VLM_POLICY_EFFECT}</p>

    {#if editor.saveLines.length > 0}
      <div
        class="rounded border border-danger/40 bg-danger/10 px-3 py-2 text-meta text-danger-text"
        data-testid="vlm-scope-save-error"
      >
        {#each editor.saveLines as line (line)}
          <p>{line}</p>
        {/each}
        {#if editor.conflict}
          <div class="mt-2 flex gap-2">
            <button type="button" class="btn" onclick={() => void editor.reload()}>
              Reload
            </button>
            <button type="button" class="btn" onclick={() => void editor.keepMyEdits()}>
              Keep my edits
            </button>
          </div>
        {/if}
      </div>
    {/if}

    <div class="flex flex-wrap items-center gap-3">
      <Button
        variant="primary"
        disabled={!editor.dirty || editor.saving || editor.revision == null}
        disabledReason={editor.saving
          ? 'Saving is in progress.'
          : 'There are no changes to save.'}
        onclick={() => void editor.save()}
        data-testid="vlm-scope-save"
      >
        {editor.saving ? 'Saving…' : 'Save scope'}
      </Button>
      {#if editor.saved}
        <span class="text-meta text-success-text" data-testid="vlm-scope-saved">
          Saved.
        </span>
      {/if}
    </div>
  {/if}
</section>
