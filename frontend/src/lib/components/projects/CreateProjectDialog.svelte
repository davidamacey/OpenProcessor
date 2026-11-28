<script lang="ts">
  /**
   * Create a project: its kind (a photo library or a labelling workspace), slug, display name,
   * description. The kind's one-line help is the dialog's own copy: a library reads photos
   * in place, and training happens in a workspace. The slug rules
   * shown are the served `limits` (pattern, length, reserved and retired
   * slugs) as hints only — the server decides, and its refusal
   * (`slug_invalid`, `slug_taken`, `slug_retired`, a pydantic 422) renders
   * verbatim. The answer's served `warnings` toast.
   */
  import type { ProjectsAdmin } from '$lib/projects/projectsAdminController.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import Modal from '$components/Modal.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import type { ProjectKind } from '$lib/types';

  const KINDS: Record<ProjectKind, { label: string; help: string }> = {
    library: {
      label: 'Photo library',
      help: 'Browse and organise your photos. They are read where they are and never copied or changed. To train a model, send photos to a labelling workspace.',
    },
    workspace: {
      label: 'Labelling workspace',
      help: 'Find objects in photos, label them by cluster, review them and train a model.',
    },
  };

  interface Props {
    open: boolean;
    admin: ProjectsAdmin;
    onclose: () => void;
    /** The kind the dialog opens on (the space switch's create flow); a workspace by default. */
    initialKind?: ProjectKind;
  }
  let { open, admin, onclose, initialKind = 'workspace' }: Props = $props();

  let kind = $state<ProjectKind>('workspace');
  let slug = $state('');
  let displayName = $state('');
  let description = $state('');
  let busy = $state(false);
  let errorText = $state<string | null>(null);

  $effect(() => {
    if (!open) return;
    kind = initialKind;
    slug = '';
    displayName = '';
    description = '';
    errorText = null;
  });

  const limits = $derived(admin.limits);

  /** Served-rule hints for the typed slug; never blocks the submit. */
  const slugHint = $derived.by(() => {
    const s = slug.trim();
    if (!s || !limits) return null;
    if (limits.reserved_slugs.includes(s)) return `"${s}" is reserved.`;
    if (limits.retired_slugs?.includes(s))
      return `"${s}" belonged to a deleted project and is retired.`;
    let re: RegExp | null;
    try {
      re = new RegExp(limits.slug_pattern);
    } catch {
      re = null;
    }
    if (s.length < limits.slug_min || s.length > limits.slug_max || (re && !re.test(s))) {
      return `Doesn't match the served rule (${limits.slug_min}–${limits.slug_max} characters, ${limits.slug_pattern}).`;
    }
    return null;
  });

  async function submit(): Promise<void> {
    busy = true;
    errorText = null;
    const res = await admin.create({
      kind,
      slug: slug.trim(),
      display_name: displayName.trim(),
      description: description.trim(),
    });
    busy = false;
    if (res.ok) {
      toastStore.success(
        `Creating ${kind === 'library' ? 'library' : 'project'} "${res.project.display_name}"...`,
      );
      onclose();
    } else {
      errorText = res.message;
    }
  }
</script>

{#if open}
  <Modal label="Create project" {onclose} data-testid="create-project-dialog">
    <h2 class="mb-3 text-title font-semibold">Create project</h2>
    <form
      onsubmit={async (e) => {
        e.preventDefault();
        await submit();
      }}
    >
      <div class="mb-3 text-body" data-testid="create-project-kind">
        <span class="mb-1 block text-meta text-fg-2">What do you want to create</span>
        <Segmented
          label="What do you want to create"
          value={kind}
          options={[
            { value: 'library', label: KINDS.library.label, icon: 'library' },
            { value: 'workspace', label: KINDS.workspace.label, icon: 'workspace' },
          ]}
          onchange={(v) => (kind = v as ProjectKind)}
        />
        <span
          class="mt-1 block text-caption text-fg-3"
          data-testid="create-project-kind-help"
        >
          {KINDS[kind].help}
        </span>
      </div>
      <label class="mb-3 block text-body">
        <span class="mb-1 block text-meta text-fg-2">
          Slug (used in the URL, can't change)
        </span>
        <input
          type="text"
          bind:value={slug}
          required
          autocomplete="off"
          data-testid="create-project-slug"
          class="w-full rounded-md border border-line-strong bg-surface-1 px-2 py-1.5 font-mono text-body text-fg-1 focus:border-accent focus:outline-none"
        />
        {#if slugHint}
          <span
            class="mt-1 block text-caption text-warn-text"
            data-testid="create-project-slug-hint"
          >
            {slugHint}
          </span>
        {:else if limits}
          <span class="mt-1 block text-caption text-fg-3">
            {limits.slug_min}–{limits.slug_max} characters, {limits.slug_pattern}
          </span>
        {/if}
      </label>
      <label class="mb-3 block text-body">
        <span class="mb-1 block text-meta text-fg-2">Display name</span>
        <input
          type="text"
          bind:value={displayName}
          required
          data-testid="create-project-name"
          class="w-full rounded-md border border-line-strong bg-surface-1 px-2 py-1.5 text-body text-fg-1 focus:border-accent focus:outline-none"
        />
      </label>
      <label class="mb-3 block text-body">
        <span class="mb-1 block text-meta text-fg-2">Description (optional)</span>
        <textarea
          bind:value={description}
          rows="2"
          data-testid="create-project-description"
          class="w-full rounded-md border border-line-strong bg-surface-1 px-2 py-1.5 text-body text-fg-1 focus:border-accent focus:outline-none"
        ></textarea>
      </label>

      {#if errorText}
        <p class="mb-3 text-meta text-danger-text" data-testid="create-project-error">
          {errorText}
        </p>
      {/if}

      <div class="flex items-center justify-end gap-2">
        <button type="button" class="btn" onclick={onclose} disabled={busy}>
          Cancel
        </button>
        <button
          type="submit"
          class="btn btn-primary"
          data-testid="create-project-submit"
          disabled={busy || slug.trim() === '' || displayName.trim() === ''}
        >
          {busy ? 'Creating…' : 'Create'}
        </button>
      </div>
    </form>
  </Modal>
{/if}
