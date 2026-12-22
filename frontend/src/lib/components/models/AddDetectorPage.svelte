<script lang="ts">
  /**
   * Add a detector: pick a `.pt` or `.onnx` file, name it, say what it is for, and follow the server's check, export
   * and load until it ends. A finished model is listed with its classes and then offered where a
   * box detector is chosen (the ingest policy and the video processing choice). Every sentence
   * (stage, refusal, load message, capability) is the server's; a refusal's `error_code` only
   * marks the box for layout and tests, it never picks the words.
   */
  import { onMount } from 'svelte';
  import { resolve } from '$app/paths';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import FilePicker from '$components/ui/FilePicker.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import UploadedModelList from '$components/models/UploadedModelList.svelte';
  import {
    deleteServedModel,
    listExportTasks,
    listServedModels,
    loadServedModel,
    unloadServedModel,
  } from '$lib/api_models';
  import { apiErrorText } from '$lib/api_errors';
  import { projectHref } from '$lib/projectPaths';
  import { DetectorUploadController } from '$lib/models/detectorUploadController.svelte';
  import { SETTINGS_SECTIONS } from '$lib/settings/settingsNav';
  import { hubProject } from '$lib/settings/hubProject';
  import type { ModelListEntry } from '$lib/types_models';
  import { capabilitiesStore } from '$stores/capabilities.svelte';

  const uid = $props.id();
  const nameId = `${uid}-name`;
  const purposeId = `${uid}-purpose`;
  const abort = new AbortController();
  const upload = new DetectorUploadController({ onfinished: () => void refresh() });

  let models = $state<ModelListEntry[]>([]);
  let classNames = $state<Record<string, string[]>>({});
  let listError = $state<string | null>(null);
  let busy = $state<string | null>(null);
  let actionNote = $state<string | null>(null);
  let toDelete = $state<string | null>(null);

  const off = $derived(capabilitiesStore.whyOff('model_upload'));
  const task = $derived(upload.task);
  const failedWords = $derived(task?.error ?? upload.error);
  const slug = $derived(hubProject()?.slug ?? null);
  /** Where a ready detector is chosen: the section's own served label. */
  const uses = $derived(
    slug
      ? (['ingest-policy', 'processing'] as const).flatMap((id) => {
          const s = SETTINGS_SECTIONS.find((x) => x.id === id);
          return s ? [{ id, label: s.label, href: projectHref(s.path, slug) }] : [];
        })
      : [],
  );

  async function refresh(): Promise<void> {
    try {
      const [list, tasks] = await Promise.all([
        listServedModels(abort.signal),
        listExportTasks(abort.signal),
      ]);
      models = list.models;
      const names: Record<string, string[]> = {};
      for (const t of tasks) {
        if (t.status === 'completed' && t.class_names?.length)
          names[t.triton_name] = t.class_names;
      }
      classNames = names;
      listError = null;
    } catch (e) {
      listError = apiErrorText(e);
    }
  }

  async function act(
    name: string,
    run: () => Promise<{ message: string }>,
  ): Promise<void> {
    busy = name;
    actionNote = null;
    try {
      actionNote = (await run()).message;
    } catch (e) {
      actionNote = apiErrorText(e);
    } finally {
      busy = null;
      await refresh();
    }
  }

  async function confirmDelete(): Promise<void> {
    const name = toDelete;
    toDelete = null;
    if (name) await act(name, () => deleteServedModel(name, abort.signal));
  }

  onMount(() => {
    void capabilitiesStore.ensure();
    void refresh();
    return () => {
      abort.abort();
      upload.dispose();
    };
  });
</script>

<div class="flex flex-col gap-6" data-testid="add-detector">
  <PageHeader
    title="Add a detector"
    description="Add your own box detector (a .pt or .onnx file). Once it is ready you can choose it for a project or your library."
  />

  {#if off}
    <p
      class="flex items-start gap-2 rounded-card border border-warn/40 bg-warn/10 p-3 text-body text-warn-text"
      role="note"
      data-testid="detector-off"
    >
      <Icon name="triangle-alert" size={16} class="mt-0.5" />
      <span>{off}</span>
    </p>
  {:else}
    <form
      class="flex max-w-xl flex-col gap-3"
      onsubmit={(e) => {
        e.preventDefault();
        void upload.submit();
      }}
      data-testid="detector-form"
    >
      <FilePicker
        label="Model file"
        accept=".pt,.onnx"
        icon="upload"
        disabled={upload.busy}
        testid="detector-file"
        onchange={(files) => (upload.file = files[0] ?? null)}
      />
      <div class="flex flex-col gap-1">
        <label class="text-meta text-fg-2" for={nameId}>Name</label>
        <input
          id={nameId}
          class="input w-full"
          type="text"
          autocomplete="off"
          bind:value={upload.name}
          disabled={upload.busy}
          data-testid="detector-name"
        />
      </div>
      <div class="flex flex-col gap-1">
        <label class="text-meta text-fg-2" for={purposeId}>What it is for</label>
        <input
          id={purposeId}
          class="input w-full"
          type="text"
          autocomplete="off"
          required
          maxlength="256"
          bind:value={upload.purpose}
          disabled={upload.busy}
          data-testid="detector-purpose"
        />
      </div>
      <div>
        <Button
          type="submit"
          variant="primary"
          icon="upload"
          loading={upload.busy}
          disabled={!upload.ready}
          data-testid="detector-submit"
        >
          Add detector
        </Button>
      </div>
    </form>

    {#if upload.busy}
      <div
        class="flex max-w-xl flex-col gap-1"
        data-testid="detector-progress"
        aria-live="polite"
      >
        {#if task}
          <progress class="w-full" max="100" value={task.progress}></progress>
          <p class="text-body text-fg-1">{task.message}</p>
          <p class="text-meta text-fg-2">{task.current_step}</p>
        {:else}
          <p class="text-body text-fg-1">Sending the file</p>
        {/if}
      </div>
    {/if}

    {#if upload.phase === 'failed'}
      <p
        class="flex max-w-xl items-start gap-2 rounded-card border border-danger/40 bg-danger/10 p-3 text-body text-danger-text"
        role="alert"
        data-testid="detector-error"
        data-code={task?.error_code ?? undefined}
      >
        <Icon name="circle-x" size={16} class="mt-0.5" />
        <span>{failedWords}</span>
      </p>
    {/if}

    {#if upload.phase === 'done' && task}
      <div
        class="flex max-w-xl flex-col gap-2 rounded-card border border-line p-3"
        data-testid="detector-done"
      >
        <p class="text-body text-fg-1">{task.message}</p>
        {#if task.load_message}
          <p
            class="text-body text-warn-text"
            role="note"
            data-testid="detector-load-message"
          >
            {task.load_message}
          </p>
        {/if}
        {#if uses.length > 0}
          <ul class="flex flex-wrap gap-3 text-body">
            {#each uses as u (u.id)}
              <li><a class="link" href={resolve(u.href as '/')}>{u.label}</a></li>
            {/each}
          </ul>
        {/if}
      </div>
    {/if}
  {/if}

  <section class="flex flex-col gap-3" aria-labelledby="models-title">
    <h2 id="models-title" class="text-title font-semibold text-fg-1">Models</h2>
    {#if listError}
      <ErrorState
        title="Could not load the models"
        message={listError}
        onretry={() => void refresh()}
      />
    {:else}
      {#if actionNote}
        <p class="text-body text-fg-2" role="status" data-testid="model-action-note">
          {actionNote}
        </p>
      {/if}
      <UploadedModelList
        {models}
        {classNames}
        {busy}
        onload={(n) => void act(n, () => loadServedModel(n, abort.signal))}
        onunload={(n) => void act(n, () => unloadServedModel(n, abort.signal))}
        ondelete={(n) => (toDelete = n)}
      />
    {/if}
  </section>

  {#if toDelete}
    <ConfirmDialog
      title="Delete {toDelete}"
      confirmLabel="Delete model"
      danger
      onconfirm={() => void confirmDelete()}
      oncancel={() => (toDelete = null)}
    >
      <p>{toDelete} is unloaded and its files are removed from this installation.</p>
    </ConfirmDialog>
  {/if}
</div>
