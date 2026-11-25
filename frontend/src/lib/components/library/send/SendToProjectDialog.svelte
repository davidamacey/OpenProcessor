<script lang="ts">
  /**
   * Send the selected photos to a labelling project, so they can be labelled and used to train
   * a model. The target is a project that exists or a new one; the server's dry run says how
   * many photos, objects and classes would be copied (and how many photos your rules leave out)
   * before anything is copied. The copy is a job: the dialog follows it and shows what was
   * copied, with a way into the project. The library itself is not changed.
   */
  import { untrack } from 'svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type {
    LibrarySelection,
    SendToProjectJobResult,
  } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { plural } from '$lib/format/plural';
  import {
    checkParts,
    sendParts,
    type SendCounts,
    type SendTarget,
  } from '$lib/library/sendToProject';
  import { projectHref } from '$lib/projectPaths';
  import { projectsStore } from '$stores/projects.svelte';

  interface Props {
    /** The selection, as the grid holds it: single photos and chosen months. */
    parts: LibrarySelection[];
    onclose: () => void;
  }
  let { parts, onclose }: Props = $props();

  type Target = 'existing' | 'new';
  let target = $state<Target>('existing');
  // The project list says which are labelling workspaces; only the active write targets.
  const workspaces = $derived(
    projectsStore.list.filter(
      (p) => (p as { kind?: unknown }).kind !== 'library' && p.writable && p.selectable,
    ),
  );
  let slug = $state('');
  let newName = $state('');
  let newSlug = $state('');
  let slugEdited = $state(false);
  let includeItems = $state(true);

  $effect(() => {
    if (slug === '' && workspaces[0]) slug = untrack(() => workspaces[0]!.slug);
  });
  // A new project's folder name follows its title until it is edited by hand.
  $effect(() => {
    if (!slugEdited)
      newSlug = newName
        .trim()
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-+|-+$/g, '');
  });

  const limits = $derived(projectsStore.limits);
  const slugHint = $derived.by(() => {
    const s = newSlug.trim();
    if (target !== 'new' || !s || !limits) return null;
    if (limits.reserved_slugs.includes(s))
      return `"${s}" is reserved. Choose another name.`;
    let re: RegExp | null;
    try {
      re = new RegExp(limits.slug_pattern);
    } catch {
      re = null;
    }
    return s.length < limits.slug_min || s.length > limits.slug_max || (re && !re.test(s))
      ? `The project name must be ${limits.slug_min} to ${limits.slug_max} characters, matching ${limits.slug_pattern}.`
      : null;
  });

  const targetWire = $derived.by((): SendTarget | null => {
    if (target === 'existing') return slug ? { slug } : null;
    return newName.trim() && newSlug.trim() && !slugHint
      ? { new: { slug: newSlug.trim(), display_name: newName.trim() } }
      : null;
  });
  const targetName = $derived(
    target === 'existing'
      ? (workspaces.find((p) => p.slug === slug)?.display_name ?? slug)
      : newName.trim(),
  );

  // --- the dry run: one per part of the selection, summed ----------------------------------
  let check = $state<'idle' | 'checking' | 'ready' | 'failed'>('idle');
  let counts = $state.raw<SendCounts | null>(null);
  let checkError = $state<string | null>(null);
  let timer: ReturnType<typeof setTimeout> | undefined;
  let seq = 0;

  $effect(() => {
    const t = targetWire;
    const items = includeItems;
    untrack(() => {
      clearTimeout(timer);
      const mine = ++seq;
      if (!t) {
        check = 'idle';
        counts = null;
        return;
      }
      check = 'checking';
      checkError = null;
      timer = setTimeout(() => {
        checkParts(parts, t, items).then(
          (answer) => {
            if (mine !== seq) return;
            counts = answer;
            check = 'ready';
          },
          (e) => {
            if (mine !== seq) return;
            counts = null;
            checkError = apiErrorText(e);
            check = 'failed';
          },
        );
      }, 300);
    });
    return () => clearTimeout(timer);
  });

  // --- the copy: a job per part, followed to its end ---------------------------------------
  type Phase =
    | { name: 'form' }
    | { name: 'sending'; status: string }
    | { name: 'done'; result: SendToProjectJobResult; slug: string }
    | { name: 'failed'; message: string };
  let phase = $state<Phase>({ name: 'form' });

  const JOB_WORDS: Record<string, string> = {
    queued: 'Waiting to start',
    running: 'Copying photos',
    cancelling: 'Stopping',
  };

  async function send(): Promise<void> {
    const t = targetWire;
    if (!t || !counts) return;
    phase = { name: 'sending', status: 'Starting' };
    const sent = await sendParts(parts, t, includeItems, (status) => {
      phase = { name: 'sending', status: JOB_WORDS[status] ?? 'Copying photos' };
    });
    phase = sent.ok
      ? { name: 'done', result: sent.total, slug: sent.slug }
      : { name: 'failed', message: sent.message };
  }

  const sending = $derived(phase.name === 'sending');
  const canSend = $derived(check === 'ready' && counts !== null && counts.photos > 0);
  const reason = $derived(
    targetWire === null
      ? target === 'existing'
        ? workspaces.length === 0
          ? 'You have no labelling project yet: choose "A new project"'
          : 'Choose a project first'
        : 'Name the new project first'
      : check === 'checking'
        ? 'Counting what would be copied'
        : counts?.photos === 0
          ? 'None of these photos can be sent'
          : check === 'failed'
            ? 'Fix what the message above says'
            : undefined,
  );

  function openProject(slugOf: string): void {
    onclose();
    void goto(resolve(projectHref('/workspace', slugOf) as '/'));
  }
</script>

<Modal
  label="Send to project"
  onclose={sending ? undefined : onclose}
  panelClass="max-h-[90vh] w-full max-w-lg overflow-y-auto rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
  data-dialog="send"
  data-testid="send-dialog"
>
  <h2 class="text-title font-semibold text-fg-1">Send to project</h2>
  <p class="mt-1 mb-4 text-meta text-fg-2">
    Copy the selected photos into a labelling project, so you can label them and train a
    model. Your library is not changed.
  </p>

  {#if phase.name === 'form'}
    <div class="flex flex-col gap-3">
      <Segmented
        label="Send to"
        showLabel
        size="sm"
        value={target}
        options={[
          { value: 'existing', label: 'A project I have' },
          { value: 'new', label: 'A new project' },
        ]}
        onchange={(v) => (target = v as Target)}
      />

      {#if target === 'existing'}
        {#if workspaces.length === 0}
          <div
            class="flex flex-col items-start gap-2 rounded-card border border-dashed border-line-strong p-3 text-meta text-fg-2"
            data-testid="send-no-projects"
          >
            <p>You have no labelling project yet.</p>
            <Button
              size="sm"
              variant="primary"
              icon="plus"
              data-testid="send-create-project"
              onclick={() => (target = 'new')}>Create a new project</Button
            >
          </div>
        {:else}
          <label class="text-meta text-fg-2"
            >Project
            <select
              class="select mt-1 w-full"
              data-testid="send-project"
              bind:value={slug}
            >
              {#each workspaces as p (p.slug)}
                <option value={p.slug}>{p.display_name}</option>
              {/each}
            </select>
          </label>
        {/if}
      {:else}
        <label class="text-meta text-fg-2"
          >Project name
          <input
            class="input mt-1 w-full"
            type="text"
            autocomplete="off"
            data-testid="send-new-name"
            bind:value={newName}
          />
        </label>
        <label class="text-meta text-fg-2"
          >Short name
          <input
            class="input mt-1 w-full"
            type="text"
            autocomplete="off"
            aria-describedby="send-slug-help"
            data-testid="send-new-slug"
            bind:value={newSlug}
            oninput={() => (slugEdited = true)}
          />
          <span
            id="send-slug-help"
            class="mt-1 block {slugHint ? 'text-danger-text' : 'text-fg-3'}"
            >{slugHint ??
              'Used in addresses and folders. It follows the project name until you change it.'}</span
          >
        </label>
      {/if}

      <label class="flex items-start gap-2 text-body text-fg-1">
        <input
          type="checkbox"
          class="mt-0.5 size-6 shrink-0"
          data-testid="send-items"
          bind:checked={includeItems}
        />
        <span
          >Also copy the objects found in these photos
          <span class="block text-meta text-fg-3"
            >The detector's boxes come with the photos, so you start with something to
            label.</span
          ></span
        >
      </label>
    </div>

    <div
      class="mt-4 rounded-card border border-line bg-surface-1 p-3"
      aria-live="polite"
      data-testid="send-preview"
    >
      <h3 class="mb-1 text-body font-semibold text-fg-1">What will be copied</h3>
      {#if check === 'idle'}
        <p class="text-meta text-fg-3" data-testid="send-preview-idle">
          Choose where to send the photos to see what will be copied.
        </p>
      {:else if check === 'checking'}
        <div data-testid="send-preview-loading"><Skeleton lines={2} /></div>
      {:else if check === 'failed'}
        <p class="text-meta text-danger-text" role="alert" data-testid="send-error">
          {checkError}
        </p>
      {:else if counts}
        <p class="text-body text-fg-1 tabular-nums" data-testid="send-counts">
          {plural(counts.photos, 'photo')}{includeItems
            ? ` and ${plural(counts.items, 'object')}`
            : ''}
        </p>
        {#if includeItems && counts.classes.length > 0}
          <ul class="mt-2 flex flex-wrap gap-1.5" data-testid="send-classes">
            {#each counts.classes as c (c.class_name)}
              <li>
                <Chip tone="accent">{c.class_name} {c.count.toLocaleString()}</Chip>
              </li>
            {/each}
          </ul>
        {/if}
        {#if counts.left > 0}
          <p class="mt-2 text-meta text-warn-text" data-testid="send-left-out">
            {plural(counts.left, 'photo')} left out by your rules.
          </p>
        {/if}
        {#if counts.trashed > 0}
          <p class="mt-2 text-meta text-warn-text" data-testid="send-left-out-trashed">
            {plural(counts.trashed, 'photo')} left out because
            {counts.trashed === 1 ? 'it is' : 'they are'} in the trash.
          </p>
        {/if}
        {#if counts.photos === 0}
          <p class="mt-2 text-meta text-warn-text">None of these photos can be sent.</p>
        {/if}
      {/if}
    </div>

    <div class="mt-4 flex justify-end gap-2">
      <Button class="max-md:min-h-11" onclick={onclose}>Cancel</Button>
      <Button
        class="max-md:min-h-11"
        variant="primary"
        icon="send"
        disabled={!canSend}
        title={reason}
        data-testid="send-apply"
        onclick={() => void send()}
        >{counts && canSend
          ? `Send ${plural(counts.photos, 'photo')}`
          : 'Send photos'}</Button
      >
    </div>
  {:else if phase.name === 'sending'}
    <div class="flex items-center gap-3 py-6" role="status" data-testid="send-progress">
      <Skeleton class="size-8 rounded-full" />
      <p class="text-body text-fg-1">
        {phase.status}. This keeps going if you close the page.
      </p>
    </div>
  {:else if phase.name === 'done'}
    <div data-testid="send-done">
      <p class="text-body text-fg-1 tabular-nums" role="status">
        Sent {plural(phase.result.n_photos_copied, 'photo')}{includeItems
          ? ` and ${plural(phase.result.n_items_copied, 'object')}`
          : ''} to {targetName}.
      </p>
      {#if phase.result.n_left_out_by_rules > 0}
        <p class="mt-1 text-meta text-warn-text">
          {plural(phase.result.n_left_out_by_rules, 'photo')} left out by your rules.
        </p>
      {/if}
    </div>
    <div class="mt-4 flex justify-end gap-2">
      <Button class="max-md:min-h-11" onclick={onclose}>Close</Button>
      <Button
        class="max-md:min-h-11"
        variant="primary"
        data-testid="send-open"
        onclick={() => openProject(phase.name === 'done' ? phase.slug : '')}
        >Open {targetName}</Button
      >
    </div>
  {:else}
    <p class="text-meta text-danger-text" role="alert" data-testid="send-failed">
      {phase.message}
    </p>
    <div class="mt-4 flex justify-end gap-2">
      <Button class="max-md:min-h-11" onclick={onclose}>Close</Button>
      <Button
        class="max-md:min-h-11"
        variant="primary"
        onclick={() => (phase = { name: 'form' })}>Back to the choices</Button
      >
    </div>
  {/if}
</Modal>
