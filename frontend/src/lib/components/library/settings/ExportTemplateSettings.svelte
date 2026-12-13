<script lang="ts">
  /**
   * The Export template section of the library settings: the creator, copyright line, credit line
   * and usage terms that every exported copy and sidecar carries (a zip of photos, the XMP
   * sidecars). Empty fields are not written, and the location choice "Only the picture" writes
   * none of them. It reads and saves its own document (one revision per save), so a save made
   * from another tab is refused with the newer revision shown instead of being overwritten.
   */
  import { untrack } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { ExportTemplate } from '$contracts/ts/libraryWire';
  import { ApiError, apiErrorText } from '$lib/api_errors';
  import { getExportTemplate, putExportTemplate } from '$lib/api_libraryTidy';
  import { toastStore } from '$stores/toast.svelte';

  const FIELDS = [
    {
      key: 'creator',
      label: 'Creator',
      help: 'Who took or made the picture.',
    },
    {
      key: 'rights',
      label: 'Copyright line',
      help: 'For example "(c) 2026 Your Name".',
    },
    {
      key: 'credit',
      label: 'Credit line',
      help: 'How the picture is to be credited.',
    },
    {
      key: 'usage_terms',
      label: 'Usage terms',
      help: 'How the picture may be used.',
    },
  ] as const;
  type Key = (typeof FIELDS)[number]['key'];

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let saved = $state.raw<ExportTemplate | null>(null);
  let texts = $state<Record<Key, string>>({
    creator: '',
    rights: '',
    credit: '',
    usage_terms: '',
  });
  let saving = $state(false);
  let error = $state<string | null>(null);
  let attempt = $state(0);

  function show(template: ExportTemplate): void {
    saved = template;
    for (const { key } of FIELDS) texts[key] = template[key] ?? '';
  }

  $effect(() => {
    void attempt;
    const ctrl = new AbortController();
    untrack(() => {
      status = 'loading';
    });
    getExportTemplate(ctrl.signal).then(
      (template) => {
        untrack(() => show(template));
        status = 'ready';
      },
      () => {
        if (!ctrl.signal.aborted) status = 'failed';
      },
    );
    return () => ctrl.abort();
  });

  const changed = $derived(
    saved !== null && FIELDS.some(({ key }) => texts[key].trim() !== (saved![key] ?? '')),
  );

  async function save(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (saving || saved === null) return;
    saving = true;
    error = null;
    try {
      const next = await putExportTemplate({
        creator: texts.creator.trim() || null,
        rights: texts.rights.trim() || null,
        credit: texts.credit.trim() || null,
        usage_terms: texts.usage_terms.trim() || null,
        expected_revision: saved.revision,
      });
      show(next);
      toastStore.success('Export template saved');
    } catch (err) {
      error = apiErrorText(err);
      if (err instanceof ApiError && err.status === 409) attempt++;
    } finally {
      saving = false;
    }
  }
</script>

<Section
  title="Export template"
  description="Written into every photo you download as a zip, and into the sidecar files. Leave a line empty to write nothing."
>
  {#if status === 'loading'}
    <div data-testid="export-template-loading"><Skeleton lines={4} /></div>
  {:else if status === 'failed'}
    <p
      class="flex flex-wrap items-center gap-3 text-body text-fg-2"
      data-testid="export-template-failed"
    >
      <span>The export template could not be read.</span>
      <Button
        size="sm"
        icon="refresh-cw"
        data-testid="export-template-retry"
        onclick={() => attempt++}
      >
        Try again
      </Button>
    </p>
  {:else}
    <form class="flex flex-col gap-3" onsubmit={save}>
      {#each FIELDS as field (field.key)}
        <label class="text-body">
          <span class="mb-1 block text-meta text-fg-2">{field.label}</span>
          <input
            class="input w-full max-w-xl"
            type="text"
            maxlength="300"
            bind:value={texts[field.key]}
            disabled={saving}
            data-testid="export-template-{field.key}"
          />
          <span class="mt-1 block text-meta text-fg-2">{field.help}</span>
        </label>
      {/each}
      {#if error}
        <p
          class="text-body text-danger-text"
          role="alert"
          data-testid="export-template-error"
        >
          {error}
        </p>
      {/if}
      <div>
        <Button
          type="submit"
          class="touch:min-h-11"
          loading={saving}
          disabled={!changed}
          data-testid="export-template-save"
        >
          Save changes
        </Button>
      </div>
    </form>
  {/if}
</Section>
