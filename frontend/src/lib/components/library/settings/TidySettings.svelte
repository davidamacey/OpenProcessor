<script lang="ts">
  /**
   * The Quarantine and Readable folder tree sections of the library settings. Quarantine: whether
   * emptying the trash moves a folder original aside instead of leaving it, and after how many
   * days a moved file is listed as ready for the person to delete (the product never deletes
   * it). Readable folder tree: whether uploaded originals are also linked into a tree of
   * readable folders, its layout, how far it is built, and a button to build it now. A switch
   * applies at once with a message and Undo; the settings and the writer come from the page
   * (`SettingsSectionProps`), so a write carries the page's revision and a refusal shows
   * beside the control. The served sentences and counts are read again after each write.
   */
  import FollowedJob from '$lib/components/library/running/FollowedJob.svelte';
  import { untrack } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { JobRefWire, Quarantine, StorageTree } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import {
    getQuarantine,
    getStorageTree,
    postStorageTreeBuild,
  } from '$lib/api_libraryTidy';
  import { formatInstant } from '$lib/format/date';
  import { plural } from '$lib/format/plural';
  import { toastStore } from '$stores/toast.svelte';
  import SettingSwitch from '../calendar/SettingSwitch.svelte';
  import SettingRefusal from './SettingRefusal.svelte';
  import type { SettingsSectionProps } from './sectionProps';

  let { settings, apply, busy }: SettingsSectionProps = $props();

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let quarantine = $state.raw<Quarantine | null>(null);
  let tree = $state.raw<StorageTree | null>(null);
  let building = $state(false);
  let buildJob = $state.raw<JobRefWire | null>(null);
  let buildError = $state<string | null>(null);
  let attempt = $state(0);
  let days = $state(untrack(() => String(settings.quarantine_days)));
  let template = $state(untrack(() => settings.storage_tree_template));

  // The served sentences and counts are read again whenever a write moves the settings revision.
  $effect(() => {
    void settings.revision;
    void attempt;
    const ctrl = new AbortController();
    untrack(() => {
      days = String(settings.quarantine_days);
      template = settings.storage_tree_template;
    });
    Promise.all([getQuarantine(null, ctrl.signal), getStorageTree(ctrl.signal)]).then(
      ([q, t]) => {
        quarantine = q;
        tree = t;
        status = 'ready';
      },
      () => {
        if (!ctrl.signal.aborted) status = 'failed';
      },
    );
    return () => ctrl.abort();
  });

  function saveDays(e: SubmitEvent): void {
    e.preventDefault();
    const n = Number(days);
    if (!Number.isInteger(n) || n < 0) return;
    void apply({ quarantine_days: n }, `Files are held for ${plural(n, 'day')}`, {
      quarantine_days: settings.quarantine_days,
    });
  }

  function saveTemplate(e: SubmitEvent): void {
    e.preventDefault();
    void apply({ storage_tree_template: template }, 'Folder layout saved', {
      storage_tree_template: settings.storage_tree_template,
    });
  }

  async function build(): Promise<void> {
    if (building) return;
    building = true;
    buildError = null;
    try {
      buildJob = await postStorageTreeBuild();
      toastStore.success('Building the readable folder tree');
    } catch (e) {
      building = false;
      buildError = apiErrorText(e);
    }
  }
</script>

{#if status === 'loading'}
  <div class="mb-6" data-testid="tidy-settings-loading"><Skeleton lines={4} /></div>
{:else if status === 'failed' || !quarantine || !tree}
  <p
    class="mb-6 flex flex-wrap items-center gap-3 text-body text-fg-2"
    data-testid="tidy-settings-failed"
  >
    <span>The settings for folders could not be read.</span>
    <Button
      size="sm"
      icon="refresh-cw"
      data-testid="tidy-settings-retry"
      onclick={() => attempt++}
    >
      Try again
    </Button>
  </p>
{:else}
  <Section
    title="Quarantine"
    description="What happens to a photo in one of your folders when you empty the trash."
  >
    <SettingSwitch
      label="Move files aside instead of leaving them"
      help="Emptying the trash moves the original into a hidden folder of its source."
      checked={settings.quarantine}
      disabled={busy}
      testid="setting-quarantine"
      field="quarantine"
      onchange={(on) =>
        apply({ quarantine: on }, `Moving files aside ${on ? 'is on' : 'is off'}`, {
          quarantine: !on,
        })}
    />
    <p class="mb-2 text-meta text-fg-2" data-testid="quarantine-help">
      {quarantine.sentence}
    </p>
    <form class="flex flex-wrap items-end gap-2" onsubmit={saveDays}>
      <label class="text-body">
        <span class="mb-1 block text-meta text-fg-2">
          Days before a moved file is ready for you to delete
        </span>
        <input
          class="input w-32"
          type="number"
          min="0"
          step="1"
          bind:value={days}
          disabled={busy}
          data-testid="setting-quarantine-days"
        />
      </label>
      <Button
        type="submit"
        class="touch:min-h-11"
        disabled={busy}
        data-testid="quarantine-days-save"
      >
        Save changes
      </Button>
    </form>
    <SettingRefusal fields={['quarantine_days']} />
  </Section>

  <Section
    title="Readable folder tree"
    description="Uploaded originals are stored under unreadable names. The tree links them into readable folders."
  >
    <SettingSwitch
      label="Keep a readable folder tree"
      help="Each uploaded original is also linked into a folder named by the layout below."
      checked={settings.storage_tree}
      disabled={busy || tree.refusal !== null}
      testid="setting-storage-tree"
      field="storage_tree"
      onchange={(on) =>
        apply(
          { storage_tree: on },
          `The readable folder tree ${on ? 'is on' : 'is off'}`,
          { storage_tree: !on },
        )}
    />
    <p class="mb-2 text-meta text-fg-2" data-testid="storage-tree-help">
      {tree.sentence}
    </p>
    {#if tree.refusal}
      <p class="mb-2 text-body text-warn-text" data-testid="storage-tree-refusal">
        {tree.refusal}
      </p>
    {/if}
    <form class="mb-3 flex flex-wrap items-end gap-2" onsubmit={saveTemplate}>
      <label class="min-w-0 grow basis-72 text-body">
        <span class="mb-1 block text-meta text-fg-2">Folder layout</span>
        <input
          class="input w-full"
          type="text"
          bind:value={template}
          disabled={busy}
          data-testid="setting-storage-tree-template"
        />
      </label>
      <Button
        type="submit"
        class="touch:min-h-11"
        disabled={busy}
        data-testid="storage-tree-template-save"
      >
        Save changes
      </Button>
    </form>
    <SettingRefusal fields={['storage_tree_template']} />
    {#if buildError}
      <p
        class="mb-2 text-body text-danger-text"
        role="alert"
        data-testid="storage-tree-build-error"
      >
        {buildError}
      </p>
    {/if}
    {#if settings.storage_tree}
      <div class="flex flex-wrap items-center gap-3">
        <p class="text-meta tabular-nums text-fg-2" data-testid="storage-tree-status">
          {plural(tree.n_links, 'link')}, {tree.n_pending.toLocaleString()} waiting{tree.last_built_at
            ? `, last built ${formatInstant(tree.last_built_at)}`
            : ''}
        </p>
        <Button
          class="touch:min-h-11"
          loading={building}
          data-testid="storage-tree-build"
          onclick={() => void build()}
        >
          Build the tree now
        </Button>
      </div>
    {/if}
    {#if buildJob}
      {#key buildJob}
        <FollowedJob
          jobId={buildJob.id}
          label={buildJob.kind_label}
          bind:busy={building}
          onended={() => attempt++}
        />
      {/key}
    {/if}
  </Section>
{/if}
