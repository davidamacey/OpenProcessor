<script lang="ts">
  /**
   * Starts a book, a printed calendar, prints, a collage or a contact sheet. The kinds, profiles,
   * page sizes and print sizes are what the server serves for this library; a caller that
   * already has the photos (a memory, an album, a selection) passes `source` and the person
   * only chooses the rest. Starting posts the request, follows the document while the server
   * lays out its pages, then opens it in the editor.
   */
  import { onDestroy } from 'svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { PrintProfiles, PrintSource } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { createPrint, getPrint, getPrintProfiles } from '$lib/api_libraryPrints';
  import { pollWhile } from '$lib/jobs/followJob';
  import { libraryHref } from '$lib/library/libraryUrl';
  import PrintOptionFields from './PrintOptionFields.svelte';
  import PrintSourceFields from './PrintSourceFields.svelte';
  import { PrintCreateForm } from './printCreateForm.svelte';
  import { LAYOUT_BUSY, LAYOUT_FAILED, kindIcon } from './printWords';

  interface Props {
    /** The photos the caller already chose; null lets the person choose a memory, an album or dates. */
    source?: PrintSource | null;
    /** Names the given source for the person: "Lisbon", "These 12 photos". */
    sourceTitle?: string | null;
    /** The kind to start on; the first served kind when left out. */
    kind?: string | null;
    onclose: () => void;
  }
  let { source = null, sourceTitle = null, kind = null, onclose }: Props = $props();

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let loadError = $state<unknown>(null);
  let form = $state.raw<PrintCreateForm | null>(null);
  let phase = $state<'form' | 'starting' | 'laying_out'>('form');
  let startError = $state<string | null>(null);
  let ctrl = new AbortController();

  const busy = $derived(phase !== 'form');
  const chosenKind = $derived(form?.profiles.kinds.find((k) => k.kind === form?.kind));

  async function load(): Promise<void> {
    status = 'loading';
    try {
      const profiles: PrintProfiles = await getPrintProfiles(ctrl.signal);
      form = new PrintCreateForm(profiles, {
        kind,
        source,
        year: new Date().getFullYear() + 1,
      });
      status = 'ready';
    } catch (e) {
      if (ctrl.signal.aborted) return;
      loadError = e;
      status = 'failed';
    }
  }

  async function start(): Promise<void> {
    const body = form?.body;
    if (!body || busy) return;
    ctrl.abort();
    const mine = (ctrl = new AbortController());
    phase = 'starting';
    startError = null;
    try {
      const started = await createPrint(body);
      phase = 'laying_out';
      const doc = await pollWhile(
        (signal) => getPrint(started.print_id, signal),
        (d) => d.state === 'laying_out',
        { signal: mine.signal },
      );
      if (mine.signal.aborted) return;
      if (doc.state === 'failed') {
        startError = doc.warnings[0]?.sentence ?? LAYOUT_FAILED;
        phase = 'form';
        return;
      }
      void goto(resolve(libraryHref(`/library/prints/${doc.print_id}`) as '/'));
      onclose();
    } catch (e) {
      if (mine.signal.aborted) return;
      startError = apiErrorText(e);
      phase = 'form';
    }
  }

  void load();
  onDestroy(() => ctrl.abort());
</script>

<Modal
  label="Make a book or calendar"
  {onclose}
  data-testid="print-create-dialog"
  panelClass="max-h-full w-full max-w-2xl overflow-y-auto rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
>
  <h2 class="mb-1 text-title font-semibold text-fg-1">Make a book or calendar</h2>
  <p class="mb-3 text-meta text-fg-2">
    {#if source}
      From {sourceTitle ?? 'the photos you chose'}.
    {:else}
      Choose what to make and where its photos come from.
    {/if}
  </p>

  {#if status === 'loading' || status === 'failed' || form === null}
    {#if status === 'failed'}
      <ErrorState
        title="The choices did not load"
        error={loadError}
        onretry={() => void load()}
      />
    {:else}
      <Skeleton lines={6} />
    {/if}
    <div class="mt-4 flex justify-end">
      <Button class="touch:min-h-11" variant="ghost" onclick={onclose}>Cancel</Button>
    </div>
  {:else}
    <form
      class="flex flex-col gap-4"
      onsubmit={(e) => {
        e.preventDefault();
        void start();
      }}
    >
      <fieldset class="flex flex-col gap-2" disabled={busy}>
        <legend class="mb-1 text-meta text-fg-2">What to make</legend>
        <div class="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {#each form.profiles.kinds as k (k.kind)}
            <label
              class="flex min-h-11 cursor-pointer items-start gap-2 rounded-card border p-2 {form.kind ===
              k.kind
                ? 'border-accent-line bg-accent-soft'
                : 'border-line hover:bg-surface-2'}"
            >
              <input
                type="radio"
                class="mt-1"
                name="print-kind"
                value={k.kind}
                checked={form.kind === k.kind}
                onchange={() => form?.setKind(k.kind)}
                data-testid="print-kind"
                data-kind={k.kind}
              />
              <Icon name={kindIcon(k.kind)} size={18} class="mt-0.5 shrink-0 text-fg-2" />
              <span class="min-w-0">
                <span class="block text-body font-medium text-fg-1">{k.label}</span>
                <span class="block text-caption text-fg-3">{k.description}</span>
              </span>
            </label>
          {/each}
        </div>
      </fieldset>

      {#if !source}
        <fieldset disabled={busy} class="contents">
          <PrintSourceFields {form} />
        </fieldset>
      {/if}

      <label class="block text-body">
        <span class="mb-1 block text-meta text-fg-2">Title</span>
        <input
          class="input w-full touch:min-h-11"
          type="text"
          maxlength="200"
          bind:value={form.title}
          disabled={busy}
          data-testid="print-title"
        />
        <span class="mt-1 block text-caption text-fg-3">
          Optional. Left empty, the title comes from the photos.
        </span>
      </label>

      <fieldset class="flex flex-col gap-3" disabled={busy}>
        <PrintOptionFields {form} />
      </fieldset>

      <div class="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <label class="block text-body">
          <span class="mb-1 block text-meta text-fg-2">For</span>
          <select
            class="select w-full touch:min-h-11"
            value={form.profileId}
            onchange={(e) => form?.setProfile(e.currentTarget.value)}
            disabled={busy}
            data-testid="print-profile"
          >
            {#each form.profilesForKind as p (p.profile_id)}
              <option value={p.profile_id}>{p.title}</option>
            {/each}
          </select>
          <span
            class="mt-1 block text-caption text-fg-3"
            data-testid="print-profile-help"
          >
            {form.profile?.description ?? ''}
          </span>
        </label>
        <label class="block text-body">
          <span class="mb-1 block text-meta text-fg-2">Page size</span>
          <select
            class="select w-full touch:min-h-11"
            bind:value={form.pageSizeId}
            disabled={busy}
            data-testid="print-page-size"
          >
            {#each form.pageSizesForProfile as s (s.page_size_id)}
              <option value={s.page_size_id}>{s.title}</option>
            {/each}
          </select>
        </label>
      </div>

      {#if phase === 'laying_out'}
        <p class="text-body text-fg-2" role="status" data-testid="print-laying-out">
          {LAYOUT_BUSY}
        </p>
      {/if}
      {#if startError}
        <p
          class="text-body text-danger-text"
          role="alert"
          data-testid="print-start-error"
        >
          {startError}
        </p>
      {/if}

      <div class="flex flex-wrap justify-end gap-2">
        <Button class="touch:min-h-11" variant="ghost" onclick={onclose}>
          {busy ? 'Close and let it finish' : 'Cancel'}
        </Button>
        <Button
          class="touch:min-h-11"
          variant="primary"
          type="submit"
          loading={busy}
          disabled={form.body === null}
          disabledReason={form.problem ?? undefined}
          data-testid="print-start"
        >
          Make {chosenKind?.label.toLowerCase() ?? 'it'}
        </Button>
      </div>
    </form>
  {/if}
</Modal>
