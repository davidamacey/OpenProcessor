<script lang="ts">
  /**
   * A guest adds photos to the album behind a link. The name comes first, once: it is kept on the
   * visit and shown beside the photos. Then photos by choosing or dropping them; they go one at a
   * time so every photo has its own served answer and the page can show how far it is and stop.
   * The limits (files and bytes left) are the link's served numbers; the refusals are the server's
   * sentences. Nothing else of the app is reachable from here.
   */
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { LinkView } from '$contracts/ts/libraryWire';
  import { ApiError, apiErrorText } from '$lib/api_errors';
  import { putGuestName } from '$lib/api_sharing';
  import { formatBytes } from '$lib/format/bytes';
  import { plural } from '$lib/format/plural';
  import { uploadToLink } from './linkUpload';

  interface Props {
    linkId: string;
    view: LinkView;
    /** Something was added: the page reads the link and its photos again. */
    ondone: () => void;
  }
  let { linkId, view, ondone }: Props = $props();

  type Row = {
    key: number;
    name: string;
    state: 'waiting' | 'sending' | 'accepted' | 'refused' | 'not-sent';
    text: string | null;
  };

  // The name starts from what the visit already holds; the form keeps it from there.
  // svelte-ignore state_referenced_locally
  let name = $state(view.guest_name ?? '');
  // svelte-ignore state_referenced_locally
  let named = $state(view.guest_name !== null);
  let savingName = $state(false);
  let nameError = $state<string | null>(null);
  let rows = $state<Row[]>([]);
  let sending = $state(false);
  let dragOver = $state(false);
  let picker: HTMLInputElement | undefined = $state();
  let controller: AbortController | null = null;

  const limits = $derived(
    [
      view.upload_files_left === null
        ? null
        : plural(view.upload_files_left, 'more photo'),
      view.upload_bytes_left === null
        ? null
        : `${formatBytes(view.upload_bytes_left)} more`,
    ]
      .filter((p): p is string => p !== null)
      .join(' and '),
  );
  const done = $derived(
    rows.filter((r) => r.state === 'accepted' || r.state === 'refused').length,
  );
  const added = $derived(rows.filter((r) => r.state === 'accepted').length);

  async function saveName(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    savingName = true;
    nameError = null;
    try {
      await putGuestName(linkId, { name: name.trim() });
      named = true;
    } catch (err) {
      nameError = apiErrorText(err);
    } finally {
      savingName = false;
    }
  }

  async function send(files: File[]): Promise<void> {
    if (files.length === 0 || sending) return;
    rows = files.map((f, key) => ({ key, name: f.name, state: 'waiting', text: null }));
    controller = new AbortController();
    const signal = controller.signal;
    sending = true;
    try {
      for (const [i, file] of files.entries()) {
        rows[i]!.state = 'sending';
        try {
          const outcome = await uploadToLink(linkId, file, signal);
          rows[i]!.state = outcome.accepted ? 'accepted' : 'refused';
          rows[i]!.text = outcome.text;
        } catch (e) {
          if (signal.aborted) break;
          rows[i]!.state = 'refused';
          rows[i]!.text = apiErrorText(e);
          // A limit or a gone link refuses every photo after this one too.
          if (e instanceof ApiError && (e.status === 413 || e.status === 404)) break;
        }
      }
    } finally {
      for (const r of rows)
        if (r.state === 'waiting' || r.state === 'sending') r.state = 'not-sent';
      sending = false;
      controller = null;
      if (added > 0) ondone();
    }
  }

  function choose(e: Event): void {
    const input = e.currentTarget as HTMLInputElement;
    void send(Array.from(input.files ?? []));
    input.value = '';
  }

  function drop(e: DragEvent): void {
    e.preventDefault();
    dragOver = false;
    if (named) void send(Array.from(e.dataTransfer?.files ?? []));
  }
</script>

<section
  class="rounded-card border border-line bg-surface-1 p-4"
  aria-labelledby="guest-upload-title"
  data-testid="guest-upload"
>
  <h2 id="guest-upload-title" class="mb-2 text-title font-semibold text-fg-1">
    Add photos
  </h2>

  {#if !named}
    <form class="space-y-3" onsubmit={saveName} data-testid="guest-name-form">
      <div>
        <label class="mb-1 block min-h-6 text-control text-fg-1" for="guest-name">
          Your name
        </label>
        <input
          id="guest-name"
          class="input w-full max-w-sm"
          type="text"
          name="name"
          autocomplete="name"
          required
          maxlength="40"
          bind:value={name}
          aria-describedby="guest-name-help"
          data-testid="guest-name"
        />
        <p id="guest-name-help" class="mt-1 text-meta text-fg-2">
          It is shown next to the photos you add.
        </p>
      </div>
      {#if nameError}
        <p class="text-body text-danger-text" role="alert" data-testid="guest-name-error">
          {nameError}
        </p>
      {/if}
      <Button
        type="submit"
        variant="primary"
        loading={savingName}
        disabled={name.trim() === ''}
        disabledReason="Type your name first."
      >
        Save name
      </Button>
    </form>
  {:else}
    <p class="mb-3 text-meta text-fg-2" data-testid="guest-as">
      Adding as {name.trim() || view.guest_name}.
    </p>
    <div
      role="group"
      aria-label="Photos to add"
      class="flex flex-col items-center gap-2 rounded-card border-2 border-dashed px-4 py-8 text-center {dragOver
        ? 'border-accent-line bg-accent-soft'
        : 'border-line-strong'}"
      ondragover={(e) => {
        e.preventDefault();
        dragOver = true;
      }}
      ondragleave={() => (dragOver = false)}
      ondrop={drop}
      data-testid="guest-drop"
    >
      <Icon name="upload" size={28} class="text-fg-3" />
      <p class="text-body text-fg-1">Drop photos here</p>
      <input
        bind:this={picker}
        class="sr-only"
        type="file"
        multiple
        accept="image/*"
        tabindex="-1"
        aria-label="Choose photos"
        onchange={choose}
        data-testid="guest-files"
      />
      <Button icon="plus" disabled={sending} onclick={() => picker?.click()}>
        Choose photos
      </Button>
      {#if limits}
        <p class="text-meta text-fg-2" data-testid="guest-limits">
          This link takes {limits}.
        </p>
      {/if}
    </div>

    {#if rows.length > 0}
      <div class="mt-3 space-y-2" aria-live="polite" data-testid="guest-progress">
        <progress
          class="block h-2 w-full"
          max={rows.length}
          value={done}
          aria-label="Photos sent"
        ></progress>
        <p class="text-meta tabular-nums text-fg-2">
          {done.toLocaleString()} of {rows.length.toLocaleString()} sent{added !== done
            ? `, ${added.toLocaleString()} added`
            : ''}
        </p>
        <ul class="space-y-1">
          {#each rows as row (row.key)}
            <li
              class="flex items-start gap-2 text-body"
              data-testid="guest-row"
              data-state={row.state}
            >
              {#if row.state === 'accepted'}
                <Icon
                  name="circle-check"
                  size={16}
                  class="mt-0.5 shrink-0 text-success-text"
                />
              {:else if row.state === 'refused' || row.state === 'not-sent'}
                <Icon
                  name="circle-x"
                  size={16}
                  class="mt-0.5 shrink-0 text-danger-text"
                />
              {:else}
                <Icon name="recent" size={16} class="mt-0.5 shrink-0 text-fg-3" />
              {/if}
              <span class="min-w-0 flex-1">
                <span class="block truncate text-fg-1" title={row.name}>{row.name}</span>
                {#if row.text}
                  <span class="block text-meta text-danger-text">{row.text}</span>
                {/if}
              </span>
            </li>
          {/each}
        </ul>
        {#if sending}
          <Button variant="secondary" icon="x" onclick={() => controller?.abort()}>
            Stop
          </Button>
        {/if}
      </div>
    {/if}
  {/if}
</section>
