<script lang="ts">
  /**
   * Puts another layout on a page, or starts a new page from one. The layouts are the served
   * templates of the document's kind; for a page that already has photos only those that hold the
   * same number of photos and play the same part are offered. Each is drawn from its served boxes
   * (fractions of the page inside its margins). The server decides whether the change is allowed
   * and says why when it is not.
   */
  import { onDestroy } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { PrintPage, PrintTemplate } from '$contracts/ts/libraryWire';
  import { getPrintTemplates } from '$lib/api_libraryPrints';

  interface Props {
    kind: string;
    /** The page being changed, or the page a new one will follow. */
    page: PrintPage;
    mode: 'change' | 'add';
    /** Sends the choice; resolves with the server's sentence when it refuses, or null when it took it. */
    choose: (templateId: string) => Promise<string | null>;
    onclose: () => void;
  }
  let { kind, page, mode, choose, onclose }: Props = $props();

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let templates = $state.raw<PrintTemplate[]>([]);
  let chosen = $state<string | null>(null);
  let busy = $state(false);
  let refusal = $state<string | null>(null);
  let ctrl = new AbortController();
  const radioName = $props.id();

  const offered = $derived(
    mode === 'add'
      ? templates
      : templates.filter((t) => t.role === page.role && t.n_photos === page.slots.length),
  );
  const insetX = $derived(page.safe_mm / page.trim_mm[0]!);
  const insetY = $derived(page.safe_mm / page.trim_mm[1]!);

  async function load(): Promise<void> {
    ctrl.abort();
    const mine = (ctrl = new AbortController());
    status = 'loading';
    try {
      const got = await getPrintTemplates(kind, mine.signal);
      if (mine.signal.aborted) return;
      templates = got.templates;
      status = 'ready';
    } catch (e) {
      if (mine.signal.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  async function use(): Promise<void> {
    if (busy || chosen === null) return;
    busy = true;
    refusal = null;
    try {
      const refused = await choose(chosen);
      if (refused === null) onclose();
      else refusal = refused;
    } finally {
      busy = false;
    }
  }

  /** A served box (fractions of the live area) as CSS percentages of the page. */
  function place(box: readonly number[]): string {
    const x0 = (insetX + box[0]! * (1 - 2 * insetX)) * 100;
    const y0 = (insetY + box[1]! * (1 - 2 * insetY)) * 100;
    const x1 = (insetX + box[2]! * (1 - 2 * insetX)) * 100;
    const y1 = (insetY + box[3]! * (1 - 2 * insetY)) * 100;
    return `left:${x0}%;top:${y0}%;width:${x1 - x0}%;height:${y1 - y0}%`;
  }

  void load();
  onDestroy(() => ctrl.abort());
</script>

<Modal
  label={mode === 'add' ? 'Add a page' : 'Change the layout of this page'}
  onclose={busy ? undefined : onclose}
  data-testid="template-dialog"
  panelClass="max-h-full w-full max-w-3xl overflow-y-auto rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
>
  <h2 class="mb-1 text-title font-semibold text-fg-1">
    {mode === 'add' ? 'Add a page' : 'Change the layout'}
  </h2>
  <p class="mb-3 text-meta text-fg-2">
    {mode === 'add'
      ? 'Choose the layout of the new page. It goes after the page you are on.'
      : 'Layouts that hold the same number of photos as this page.'}
  </p>

  {#if status === 'loading'}
    <Skeleton lines={5} />
  {:else if status === 'failed'}
    <ErrorState
      title="The page layouts did not load"
      {error}
      onretry={() => void load()}
    />
  {:else if offered.length === 0}
    <p class="text-body text-fg-2" data-testid="template-none">
      No other layout fits this page.
    </p>
  {:else}
    <ul class="grid grid-cols-2 gap-3 sm:grid-cols-3" data-testid="template-list">
      {#each offered as t (t.template_id)}
        <li>
          <label
            class="flex min-h-11 cursor-pointer flex-col gap-2 rounded-card border p-2 {chosen ===
            t.template_id
              ? 'border-accent-line bg-accent-soft'
              : 'border-line hover:bg-surface-2'}"
          >
            <span
              class="relative block w-full overflow-hidden rounded-control bg-fg-1"
              style="aspect-ratio:{page.trim_mm[0]} / {page.trim_mm[1]}"
              data-testid="template-preview"
              aria-hidden="true"
            >
              {#each t.slots as s, i (i)}
                <span
                  class="absolute bg-surface-3"
                  style={place(s.box)}
                  data-testid="template-slot"
                ></span>
              {/each}
              {#each t.texts as x, i (i)}
                <span
                  class="absolute border border-dashed border-field-line"
                  style={place(x.box)}
                  data-testid="template-text"
                ></span>
              {/each}
            </span>
            <span class="flex items-center gap-2">
              <input
                type="radio"
                name={radioName}
                value={t.template_id}
                checked={chosen === t.template_id}
                onchange={() => (chosen = t.template_id)}
                data-testid="template-choice"
                data-template-id={t.template_id}
              />
              <span class="min-w-0 text-body text-fg-1">{t.title}</span>
              {#if mode === 'change' && t.template_id === page.template_id}
                <span class="chip chip-neutral" data-testid="template-current">
                  Current
                </span>
              {/if}
            </span>
          </label>
        </li>
      {/each}
    </ul>
  {/if}

  {#if refusal}
    <p class="mt-3 text-body text-danger-text" role="alert" data-testid="template-error">
      {refusal}
    </p>
  {/if}
  <div class="mt-4 flex flex-wrap justify-end gap-2">
    <Button class="touch:min-h-11" variant="ghost" disabled={busy} onclick={onclose}>
      Cancel
    </Button>
    <Button
      class="touch:min-h-11"
      variant="primary"
      loading={busy}
      disabled={chosen === null}
      disabledReason="Choose a layout first"
      onclick={() => void use()}
      data-testid="template-use"
    >
      {mode === 'add' ? 'Add page' : 'Use this layout'}
    </Button>
  </div>
</Modal>
