<script lang="ts">
  /**
   * One model: what it is, what it holds and whether it is on. Every state word and reason is the
   * served one. An uploaded or promoted detector can also be deleted, or added to the ingest
   * profile of a library or project that the person picks.
   */
  import Badge from '$components/ui/Badge.svelte';
  import Button from '$components/ui/Button.svelte';
  import { formatMib } from '$lib/format/bytes';
  import type { CatalogKind, CatalogModel } from '$lib/models/modelCatalog';
  import type {
    LoadedModel,
    ModelAnswer,
  } from '$lib/models/modelCatalogController.svelte';

  interface Props {
    model: CatalogModel;
    /** What the switch shows (the asked value while it is saved). */
    on: boolean;
    /** A switch on this screen is being saved. */
    saving: boolean;
    /** The model a load, unload or delete is running for. */
    busy: string | null;
    /** The server's answer to the last change; shown on the row it is about. */
    answer: ModelAnswer | null;
    /** A model's name as the screen shows it. */
    nameOf: (name: string) => string;
    projects: readonly { slug: string; display_name: string }[];
    defaultSlug: string | null;
    ontoggle: (name: string, on: boolean) => void;
    onload: (name: string) => void;
    onunload: (name: string) => void;
    ondelete: (name: string) => void;
    onuse: (name: string, slug: string) => void;
  }
  let {
    model,
    on,
    saving,
    busy,
    answer,
    nameOf,
    projects,
    defaultSlug,
    ontoggle,
    onload,
    onunload,
    ondelete,
    onuse,
  }: Props = $props();

  const uid = $props.id();
  const lockedId = `${uid}-locked`;

  const KIND: Record<CatalogKind, string> = {
    built_in: 'Built in',
    add_on: 'Add-on',
    uploaded: 'Uploaded',
    promoted: 'Trained here',
  };

  const yours = $derived(model.kind === 'uploaded' || model.kind === 'promoted');
  const usable = $derived(yours && model.built && model.task === 'detect');
  /** The project that trained it, else the one this tab stands on. */
  let slug = $derived(model.project ?? defaultSlug ?? projects[0]?.slug ?? '');
  const mine = $derived(answer?.name === model.name ? answer : null);
  const converting = $derived(
    model.conversion && model.conversion.state !== 'completed' ? model.conversion : null,
  );

  const HELD_WORDS = {
    in_callers_list: 'needed by this call',
    in_use: 'in use',
  } as const;

  function loadedWords(held: LoadedModel): string {
    const facts = [
      held.mib === null ? null : formatMib(held.mib),
      held.heldBy === null ? null : HELD_WORDS[held.heldBy],
    ].filter((f) => f !== null);
    const name = nameOf(held.name);
    return facts.length > 0 ? `${name} (${facts.join(', ')})` : name;
  }
</script>

<li class="surface flex min-w-0 flex-col gap-2 p-3" data-testid="model-row-{model.name}">
  <div class="flex items-start justify-between gap-3">
    <div class="min-w-0">
      <div class="flex flex-wrap items-center gap-2">
        <h3 class="min-w-0 text-body font-semibold break-words text-fg-1">
          {model.display_name}
        </h3>
        <Badge>{KIND[model.kind]}</Badge>
      </div>
      <p class="text-body text-pretty text-fg-2">{model.purpose}</p>
    </div>
    <label class="flex shrink-0 items-center gap-2 text-meta text-fg-2 touch:min-h-11">
      <input
        type="checkbox"
        role="switch"
        checked={on}
        disabled={!model.can_turn_off || saving}
        aria-label={model.display_name}
        aria-describedby={model.locked_reason ? lockedId : undefined}
        data-testid="model-switch-{model.name}"
        onchange={(e) => ontoggle(model.name, e.currentTarget.checked)}
      />
      <span aria-hidden="true">{on ? 'On' : 'Off'}</span>
    </label>
  </div>

  {#if model.locked_reason}
    <p id={lockedId} class="text-meta text-fg-3">{model.locked_reason}</p>
  {/if}

  <dl class="grid grid-cols-1 gap-x-4 gap-y-1 text-meta sm:grid-cols-3">
    <div class="min-w-0">
      <dt class="text-fg-3">State</dt>
      <dd class="text-fg-1">{model.state_words}</dd>
      {#if model.state_reason}
        <dd class="break-words text-danger-text">{model.state_reason}</dd>
      {/if}
    </div>
    <div class="min-w-0">
      <dt class="text-fg-3">Card memory</dt>
      <dd class="text-fg-1 tabular-nums">{model.vram_words}</dd>
    </div>
    <div class="min-w-0">
      <dt class="text-fg-3">Used in processing for</dt>
      <dd class="text-fg-1">
        {model.stages.map((s) => s.label).join(', ') || 'No stage'}
      </dd>
    </div>
  </dl>

  {#if yours && model.task}
    <p class="text-meta text-fg-2">Task: {model.task}</p>
  {/if}
  {#if model.class_names.length > 0}
    <ul class="flex flex-wrap gap-1" aria-label="Classes of {model.display_name}">
      {#each model.class_names as c (c)}
        <li class="rounded-full border border-line px-2 text-caption text-fg-2">{c}</li>
      {/each}
    </ul>
  {/if}

  {#if model.used_by.length > 0}
    <div class="text-meta">
      <p class="text-fg-3">Used by</p>
      <ul class="text-fg-2">
        {#each model.used_by as u, i (i)}
          <li class="break-words">{u.words}</li>
        {/each}
      </ul>
      {#if model.used_by_more > 0}
        <p class="text-fg-3">and {model.used_by_more} more</p>
      {/if}
    </div>
  {/if}

  {#if converting}
    <div class="flex flex-col gap-1 text-meta" data-code={converting.code ?? undefined}>
      {#if converting.state !== 'failed' && converting.state !== 'cancelled'}
        <progress
          class="w-full"
          max="100"
          value={converting.progress}
          aria-label="Conversion of {model.display_name}"
        ></progress>
        <p class="text-fg-1">{converting.words}</p>
        <p class="text-fg-3">{converting.step}</p>
      {:else}
        <p class="break-words text-danger-text">{converting.words}</p>
      {/if}
    </div>
  {/if}

  <div class="flex flex-wrap items-end gap-2">
    {#if model.state === 'READY'}
      <Button
        size="sm"
        class="max-sm:min-h-11"
        loading={busy === model.name}
        disabled={busy !== null}
        aria-label="Unload {model.display_name}"
        data-testid="model-unload-{model.name}"
        onclick={() => onunload(model.name)}
      >
        Unload
      </Button>
    {:else if model.built}
      <Button
        size="sm"
        class="max-sm:min-h-11"
        loading={busy === model.name}
        disabled={busy !== null}
        aria-label="Load {model.display_name}"
        data-testid="model-load-{model.name}"
        onclick={() => onload(model.name)}
      >
        Load
      </Button>
    {/if}
    {#if yours}
      <Button
        size="sm"
        variant="danger"
        icon="trash"
        class="max-sm:min-h-11"
        disabled={busy !== null}
        aria-label="Delete {model.display_name}"
        data-testid="model-delete-{model.name}"
        onclick={() => ondelete(model.name)}
      >
        Delete
      </Button>
    {/if}
    {#if usable && projects.length > 0}
      <div class="flex min-w-0 flex-wrap items-end gap-2 sm:ml-auto">
        <label class="flex min-w-0 flex-col gap-1 text-meta text-fg-2">
          Library or project
          <select
            class="select-sm max-w-full max-sm:min-h-11"
            bind:value={slug}
            data-testid="model-use-project-{model.name}"
          >
            {#each projects as p (p.slug)}
              <option value={p.slug}>{p.display_name}</option>
            {/each}
          </select>
        </label>
        <Button
          size="sm"
          class="max-sm:min-h-11"
          data-testid="model-use-{model.name}"
          onclick={() => onuse(model.name, slug)}
        >
          Use in processing
        </Button>
      </div>
    {/if}
  </div>

  {#if mine}
    <div
      class="rounded-card border p-2 text-body {mine.refused
        ? 'border-danger/40 bg-danger/10 text-danger-text'
        : 'border-line text-fg-2'}"
      role={mine.refused ? 'alert' : 'status'}
      data-testid="model-answer-{model.name}"
    >
      <p>{mine.words}</p>
      {#if mine.neededMib !== null}
        <p class="text-meta">
          Needs {formatMib(mine.neededMib)}; {formatMib(mine.freeMib)} free.
        </p>
      {/if}
      {#if mine.resident.length > 0}
        <p class="text-meta">Loaded now: {mine.resident.map(loadedWords).join(', ')}</p>
      {/if}
    </div>
  {/if}
</li>
