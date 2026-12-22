<script lang="ts">
  /**
   * The upload form of the Models screen: pick a `.pt` or `.onnx` file, name it, say what it is
   * for, and follow the server's check, export and load until it ends. The backend reads the task
   * from the file. Every sentence (stage, refusal, load message, capability) is the server's; a
   * refusal's `error_code` only marks the box for layout and tests, it never picks the words.
   */
  import { onMount } from 'svelte';
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import FilePicker from '$components/ui/FilePicker.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import { projectHref } from '$lib/projectPaths';
  import { DetectorUploadController } from '$lib/models/detectorUploadController.svelte';
  import { SETTINGS_SECTIONS } from '$lib/settings/settingsNav';
  import { hubProject } from '$lib/settings/hubProject';
  import { capabilitiesStore } from '$stores/capabilities.svelte';

  /** `onfinished` runs once a conversion has ended, so the model list is read again. */
  let { onfinished }: { onfinished: () => void } = $props();

  const uid = $props.id();
  const nameId = `${uid}-name`;
  const purposeId = `${uid}-purpose`;
  const upload = new DetectorUploadController({ onfinished: () => onfinished() });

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

  onMount(() => {
    void capabilitiesStore.ensure();
    return () => upload.dispose();
  });
</script>

<div class="flex flex-col gap-4" data-testid="add-detector">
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
        {#if task.task}
          <p class="text-body text-fg-2">Task: {task.task}</p>
        {/if}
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
</div>
