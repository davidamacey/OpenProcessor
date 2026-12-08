<script lang="ts">
  /**
   * Step 3 — options. Each is omitted from the request until touched, so
   * the server's own default applies; the value ids print humanized (the
   * backend serves no labels for them, plan question P4-3).
   */
  import type { CombineWizard } from '$lib/combine/combineWizardController.svelte';
  import { combineLabel } from '$lib/combine/combineText';
  import type { CombineHoldoutMode } from '$lib/types_combine';

  interface Props {
    wizard: CombineWizard;
  }
  let { wizard }: Props = $props();

  const HOLDOUT: CombineHoldoutMode[] = ['preserve_union', 'recompute', 'none'];
</script>

<section class="space-y-3" data-testid="combine-step-options">
  <h2 class="text-body font-semibold text-fg-1">Options</h2>
  <p class="text-meta text-fg-3">Anything you leave alone uses the standard setting.</p>
  <div class="grid gap-3 sm:grid-cols-2">
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">
        Overlap that counts as a duplicate box
      </span>
      <input
        type="number"
        min="0"
        max="1"
        step="0.01"
        placeholder="Standard setting"
        class="w-full rounded border border-line-strong bg-surface-1 px-2 py-1.5 text-body text-fg-1"
        aria-describedby="combine-opt-iou-help"
        data-testid="combine-opt-iou"
        value={wizard.options.dedup_iou ?? ''}
        oninput={(e) => {
          const raw = (e.currentTarget as HTMLInputElement).value;
          wizard.setOption('dedup_iou', raw === '' ? undefined : Number(raw));
        }}
      />
      <span id="combine-opt-iou-help" class="mt-0.5 block text-caption text-fg-3">
        From 0 to 1. Two boxes on the same object that overlap by more than this count as
        one.
      </span>
    </label>
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Test set</span>
      <select
        class="w-full rounded border border-line-strong bg-surface-1 px-2 py-1.5 text-body text-fg-1"
        data-testid="combine-opt-holdout"
        value={wizard.options.holdout ?? ''}
        onchange={(e) => {
          const v = (e.currentTarget as HTMLSelectElement).value;
          wizard.setOption('holdout', v === '' ? undefined : (v as CombineHoldoutMode));
        }}
      >
        <option value="">Standard setting</option>
        {#each HOLDOUT as v (v)}<option value={v}>{combineLabel(v)}</option>{/each}
      </select>
      <span class="mt-0.5 block text-caption text-fg-3">
        The crops kept back for testing in the new project.
      </span>
    </label>
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Copy settings from</span>
      <select
        class="w-full rounded border border-line-strong bg-surface-1 px-2 py-1.5 text-body text-fg-1"
        data-testid="combine-opt-settings-from"
        value={wizard.options.settings_from ?? ''}
        onchange={(e) => {
          const v = (e.currentTarget as HTMLSelectElement).value;
          wizard.setOption('settings_from', v === '' ? undefined : v);
        }}
      >
        <option value="">None</option>
        {#each wizard.sources as s (s.project)}
          <option value={s.project}>{s.project}</option>
        {/each}
      </select>
      <span class="mt-0.5 block text-caption text-fg-3">
        The new project starts with this project's settings.
      </span>
    </label>
  </div>
</section>
