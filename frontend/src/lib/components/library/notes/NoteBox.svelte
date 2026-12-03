<script lang="ts">
  /**
   * A person's note on an event, a memory or a trip: a labelled text area that saves when the
   * field is left or on Ctrl+Enter. The caller's `onsave` writes it and answers whether it was
   * kept; an empty text clears the note. A saved note offers Undo, which writes the text it
   * replaced. The count shows near the limit, and a refusal is shown as the server worded it.
   */
  import Button from '$components/ui/Button.svelte';
  import { ApiError, apiErrorText } from '$lib/api_errors';
  import { formatCount } from '$lib/format/count';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    /** The note as stored; an empty string when there is none. */
    value: string;
    maxLength?: number;
    label?: string;
    /** What the note is for; the line that says when it saves always follows it. */
    help?: string;
    /** Writes the text (empty clears); false means it was not kept and the caller said why. */
    onsave: (text: string) => Promise<boolean>;
    /** Reads the stored note again; offered beside a refusal that says the note changed. */
    onreload?: () => void;
  }
  let {
    value,
    maxLength = 2000,
    label = 'Note',
    help,
    onsave,
    onreload,
  }: Props = $props();

  const UNDO_TTL_MS = 8000;
  const COUNT_FROM = 0.9;

  let draft = $derived(value);
  let busy = $state(false);
  let error = $state<string | null>(null);
  let stale = $state(false);
  // The note on screen is the stored one: shown beside the help until the next keystroke.
  let kept = $state(false);
  const id = `note-${Math.random().toString(36).slice(2, 9)}`;

  const nearLimit = $derived(draft.length >= maxLength * COUNT_FROM);

  async function write(text: string): Promise<boolean> {
    try {
      const kept = await onsave(text);
      error = null;
      return kept;
    } catch (e) {
      error = apiErrorText(e);
      stale = e instanceof ApiError && e.status === 409;
      return false;
    }
  }

  async function undo(previous: string): Promise<void> {
    if (await write(previous)) toastStore.success('Undone');
  }

  async function save(): Promise<void> {
    const text = draft.trim();
    if (busy || text === value) return;
    busy = true;
    kept = false;
    const previous = value;
    try {
      if (await write(text)) {
        draft = text;
        kept = true;
        toastStore.push({
          kind: 'success',
          text: `${label} ${text === '' ? 'removed' : 'saved'}`,
          ttl_ms: UNDO_TTL_MS,
          action: { label: 'Undo', run: () => void undo(previous) },
        });
      }
    } finally {
      busy = false;
    }
  }

  function onkeydown(e: KeyboardEvent): void {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      void save();
    }
  }
</script>

<div class="flex flex-col gap-1" data-testid="note-box">
  <label class="text-meta text-fg-2" for={id}>{label}</label>
  <textarea
    {id}
    class="input h-auto min-h-24 w-full"
    rows="4"
    maxlength={maxLength}
    bind:value={draft}
    readonly={busy}
    aria-busy={busy}
    aria-describedby="{id}-help"
    aria-invalid={error !== null}
    oninput={() => (kept = false)}
    onblur={() => void save()}
    {onkeydown}
    data-testid="note-text"></textarea>
  <div class="flex flex-wrap items-baseline justify-between gap-x-3">
    <p id="{id}-help" class="text-caption text-fg-3">
      {help ? `${help} ` : ''}Saved when you leave the field. Press Ctrl+Enter to save
      now.
    </p>
    <p class="text-caption text-fg-2" role="status" data-testid="note-state">
      {busy ? 'Saving' : kept ? 'Saved' : ''}
    </p>
    {#if nearLimit}
      <p class="text-caption text-fg-2 tabular-nums" data-testid="note-count">
        {formatCount(draft.length)} of {formatCount(maxLength)}
      </p>
    {/if}
  </div>
  {#if error}
    <div class="flex flex-wrap items-center gap-2">
      <p class="text-body text-danger-text" role="alert" data-testid="note-error">
        {error}
      </p>
      {#if stale && onreload}
        <Button
          size="sm"
          icon="refresh-cw"
          class="touch:min-h-11"
          data-testid="note-reload"
          onclick={onreload}
        >
          Reload
        </Button>
      {/if}
    </div>
  {/if}
</div>
